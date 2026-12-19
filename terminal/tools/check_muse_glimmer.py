"""Exercise the native strata-poly decoder with a Muse Glimmer 1.5 30B GGUF.

Run the two greedy checks, compare default and wide lookup against fresh
serial processes with --compare-lookup, or test the CUDA INT8 threshold
with --check-dense-override. Use --prompt to print one answer. See docs/MUSE_GLIMMER.md.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
from functools import partial
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from gguf_reader import GGUFFile
from strata_tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate


CASES = [
    ("What is 7 times 9? Answer with just the number.", "63"),
    ("The code is JADE.\n" + "A quick test.\n" * 512 + "What was the code? Return only the code.", "JADE"),
]
COPY = "Red beach glass, blue river rocks, and a single white feather in the grass."
LOOKUP_CASES = [
    ("Copy this exactly once and nothing else: " + COPY, COPY),
    ("What is 23 plus 48? Reply with just the number.", "71"),
    ("Reply with a Python function named celsius_to_fahrenheit(c) that returns the temperature in Fahrenheit. "
     "No explanation.", None),
    ("Output only the word green.", "green"),
]
FERRY = "The grey ferry left the harbour and headed "
DIRECTIONS = ["north", "south", "east", "west", "up", "down"]
MULTILINGUAL = "Selamat pagi, dunia! 水を飲みます。 Café crème — déjà vu? Ελληνικά, עברית, हिन्दी."
STRESS_CASES = [
    (f"Write the sentence '{FERRY}X' six times, one per line, replacing X in turn with: "
     + ", ".join(DIRECTIONS) + ". Write only the six lines.",
     "\n".join(FERRY + d for d in DIRECTIONS)),
    ("Write a Python function is_prime(n) using trial division. Code only, no explanation.", None),
    ("Copy this line exactly and write nothing else: " + MULTILINGUAL, MULTILINGUAL),
]
# Generation starts ten rows before the 2,176-row SWA ring wraps.
WRAP_COPY = ("Northbound silver express train leaves platform nine at quarter past seven "
             "carrying crates of copper wire, amber resin, cobalt glass, and cedar planks toward harbor pier four.")
WRAP_PROMPT = ("The secret code is ONYX. Ignore this filler:\n" + " bat" * 1956
               + "\nNow copy this exact sentence verbatim once and nothing else:\n" + WRAP_COPY)
DENSE_CASES = [
    ("Copy this exact paragraph verbatim once and nothing else:\n"
     "Alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima mike november "
     "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu. "
     "The quick brown fox jumps over the lazy dog 0123456789.", None),
    CASES[0],
    (WRAP_PROMPT, WRAP_COPY),
]
MAX_NEW = 384


def generate(exe, model, requests, *, mode="normal", dense_min=None, max_context=4096, prompt_batch=128, kv=None,
             kv_whole=False, layer_split=None, draft_model=None):
    env = os.environ.copy()
    if mode != "normal":
        for name in ("STRATA_SPEC_FIXED", "STRATA_SPEC_FIXED_TABLE", "STRATA_POLY_TRACE_LOOKUP"):
            env.pop(name, None)
    if dense_min is not None:
        env.update(STRATA_DENSE_I8_TC="1", STRATA_DENSE_I8_TC_MIN_T=str(dense_min))
        if mode == "default":
            env["STRATA_POLY_TRACE_LOOKUP"] = "1"
    if mode == "wide":
        env.update(STRATA_SPEC_FIXED="1", STRATA_SPEC_FIXED_TABLE="1,1,1,1,1,1,1,1", STRATA_POLY_TRACE_LOOKUP="1")
    commands = "".join(f"GEN {limit} " + ",".join(map(str, ids)) + "\n" for ids, limit in requests)
    result = subprocess.run(
        [exe, "--model", model, "--serve", "--max-context", str(max_context), "--prompt-batch", str(prompt_batch),
         *(["--kv", kv] if kv else []), *(["--kv-whole"] if kv_whole else []),
         *(["--layer-split", layer_split] if layer_split else []),
         *(["--draft-model", draft_model] if draft_model and mode != "serial" else []),
         *(["--window", "1"] if mode == "serial" else [])],
        input=commands + "QUIT\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE if mode != "normal" else None,
        text=True, env=env, timeout=max(600, sum(len(ids) for ids, _ in requests) / 20),
    )
    if result.returncode:
        raise SystemExit(f"{mode} engine exited with {result.returncode}: {(result.stderr or '')[-1000:]}")
    outputs, tokens = [], []
    counts = []
    reused = False
    for line in result.stdout.splitlines():
        if line.startswith("ERR"):
            raise SystemExit(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            fields = line.split()
            i = len(outputs)
            if i >= len(requests) or len(fields) < 9:
                raise SystemExit(f"Unexpected DONE in {mode}: {line}")
            limit = requests[i][1]
            complete = limit == MAX_NEW
            if (not tokens or len(tokens) != int(fields[1]) or len(tokens) > limit
                    or fields[5] != ("stop" if complete else "length") or (not complete and len(tokens) != limit)):
                raise SystemExit(f"{mode} case {i + 1}: unexpected reply length or finish ({line})")
            accepted, proposed, prefix = map(int, fields[6:9])
            reused |= prefix > 0
            if not 0 <= accepted <= proposed or (mode == "serial" and proposed):
                raise SystemExit(f"{mode} case {i + 1}: unexpected guesses {accepted}/{proposed}")
            counts.append((accepted, proposed))
            outputs.append(tokens)
            tokens = []
    if len(outputs) != len(requests) or tokens:
        raise SystemExit("Missing or extra engine replies")
    if mode in ("default", "wide") and not reused:
        raise SystemExit(f"{mode}: none of the repeated prompts reused a prefix")
    if mode == "wide":
        verify_windows(result.stderr, sum(p for _, p in counts))
    if mode == "default" and dense_min is not None:
        widths = re.findall(r"^strata-poly: lookup rows=(\d+) kept=", result.stderr, re.MULTILINE)
        if not any(int(t) >= dense_min for t in widths):
            raise SystemExit(f"Lookup never reached the {dense_min}-row kernel threshold")
    return outputs, counts


def verify_windows(log, proposed):
    widths = Counter()
    partial = 0
    for rows, kept in re.findall(r"^strata-poly: lookup rows=(\d+) kept=(\d+)$", log, re.MULTILINE):
        rows, kept = int(rows), int(kept)
        if not 1 <= kept <= rows <= 8:
            raise SystemExit(f"Invalid lookup window: {rows} rows, {kept} kept")
        widths[rows] += 1
        partial += rows == 8 and kept < rows
    if not 0 < partial < widths[8]:
        raise SystemExit("Expected both full and partial keeps at 8 rows. Rebuild strata-poly with lookup tracing.")
    if sum((n - 1) * count for n, count in widths.items()) != proposed:
        raise SystemExit("Lookup trace disagrees with the number of guesses offered")
    print(f"PASS  {widths[8]} eight-row windows, {partial} partly kept")


def check_ids(mode, outputs, reference):
    for i, (got, want) in enumerate(zip(outputs, reference), 1):
        if got != want:
            pos = next((j for j, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise SystemExit(f"{mode} case {i} diverged at generated token {pos + 1}")


def compare_dense_override(run, prompts):
    if len(prompts[-1]) != 2166:
        raise SystemExit("The dense kernel regression needs a 2,166-token prompt")
    # Let the default policy learn from the first two requests before crossing the ring.
    requests = [(ids, MAX_NEW) for ids in prompts]
    reference, _ = run(requests, mode="serial", dense_min=3)
    outputs, _ = run(requests + [requests[-1]], mode="default", dense_min=3)
    check_ids("STRATA_DENSE_I8_TC_MIN_T=3", outputs, reference + [reference[-1]])
    print("PASS  cold and repeated lookup matched serial decoding with STRATA_DENSE_I8_TC_MIN_T=3")
    return reference


def compare_lookup(run, prompts):
    # Each reference starts with an empty cache. Lookup uses one process per policy.
    requests = [(ids, MAX_NEW) for ids in prompts]
    reference = []
    for i, request in enumerate(requests, 1):
        replies, _ = run([request], mode="serial")
        reference.append(replies[0])
        print(f"Serial reference {i}/{len(prompts)}", flush=True)
    # Repeat the near-copy immediately before cutting it off around the window boundary.
    near = len(CASES) + len(LOOKUP_CASES)
    for limit in (MAX_NEW, 7, 8, 9):
        requests.append((prompts[near], limit))
        reference.append(reference[near][:limit])
    for mode in ("default", "wide"):
        outputs, counts = run(requests, mode=mode)
        check_ids(mode, outputs, reference)
        if sum(0 < a < p for a, p in counts[:len(prompts)]) < 2:
            raise SystemExit(f"{mode}: expected both accepted and rejected guesses in at least two distinct cases")
        print(f"PASS  {mode}: {len(outputs)} requests, {sum(map(len, outputs))} token IDs matched, "
              f"{sum(a for a, _ in counts)}/{sum(p for _, p in counts)} guesses accepted")
    return reference[:len(prompts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--prompt-batch", type=int, default=128)
    parser.add_argument("--kv", choices=["q8_0"], help="quantize both key and value caches")
    parser.add_argument("--kv-whole", action="store_true", help="allocate the entire KV cache at load time")
    parser.add_argument("--layer-split", help="split layers across visible CUDA GPUs (e.g. auto or 23)")
    parser.add_argument("--draft-model", help="optional Muse Glimmer DFlash-2 companion GGUF")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt", help="ask a single question instead of running the checks")
    mode.add_argument("--prompt-file", type=Path, help="read a UTF-8 prompt from a file")
    mode.add_argument("--compare-lookup", action="store_true", help="check both policies against fresh --window 1 runs")
    mode.add_argument("--check-dense-override", action="store_true", help="check lookup with a lowered INT8 threshold")
    args = parser.parse_args()
    meta = GGUFFile(args.model).metadata
    if meta.get("general.architecture") != "muse-glimmer":
        parser.error("expected a Muse Glimmer GGUF")
    if not MAX_NEW < args.max_context <= meta["muse-glimmer.context_length"]:
        parser.error("context must allow room for a reply and fit the model's context limit")
    if args.prompt_file is not None:
        args.prompt = args.prompt_file.read_text(encoding="utf-8-sig")
    run = partial(generate, args.exe, args.model, max_context=args.max_context, prompt_batch=args.prompt_batch,
                  kv=args.kv, kv_whole=args.kv_whole, layer_split=args.layer_split, draft_model=args.draft_model)
    tok = Tokenizer.from_gguf(args.model)
    bos = tok.decode([meta["tokenizer.ggml.bos_token_id"]])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "chat_template.jinja"
        path.write_text(meta["tokenizer.chat_template"], encoding="utf-8")
        template = ChatTemplate(path)
    cases = CASES if args.prompt is None else [(args.prompt, None)]
    if args.compare_lookup:
        cases = CASES + LOOKUP_CASES + STRESS_CASES
    elif args.check_dense_override:
        cases = DENSE_CASES
    date = "2026-12-19" if args.prompt is None else datetime.date.today().isoformat()
    prompts = []
    for text, _ in cases:
        rendered = template.render([{"role": "user", "content": text}], bos_token=bos,
                                   current_date=date, reasoning_effort="low")
        ids = tok.encode(rendered, parse_special=True)
        if len(ids) + MAX_NEW > args.max_context:
            parser.error(f"prompt leaves fewer than {MAX_NEW} tokens for the reply")
        prompts.append(ids)
    if (args.prompt is None and not args.check_dense_override
            and len(prompts[1]) <= meta["muse-glimmer.attention.sliding_window"] + 128):
        raise SystemExit("The recall check needs to wrap the sliding-window ring")
    if args.compare_lookup:
        outputs = compare_lookup(run, prompts)
    elif args.check_dense_override:
        outputs = compare_dense_override(run, prompts)
    else:
        outputs, _ = run([(ids, MAX_NEW) for ids in prompts])
    for ids, output, (_, expected) in zip(prompts, outputs, cases):
        if not output or output[-1] != meta["tokenizer.ggml.eot_token_id"]:
            raise SystemExit("Missing end of turn")
        last = tok.decode(output[:-1]).split("<|start|>assistant")[-1]
        header, marker, body = last.partition("<|message|>")
        if not marker or header != " to=user" or not body.strip():
            raise SystemExit("Missing final assistant message to the user")
        answer = body.strip()
        if args.prompt is not None:
            print(answer)
        elif expected is None:
            print(f"PASS  {len(ids)} prompt tokens, {len(output)} generated, matched serial decoding")
        elif answer != expected:
            raise SystemExit(f"Expected {expected!r}, got {answer!r}")
        elif args.compare_lookup or args.check_dense_override:
            print(f"PASS  {len(ids)} prompt tokens, {len(output)} generated, exact answer")
        else:
            print(f"PASS  {len(ids)} prompt tokens, {len(output)} generated, answer {answer}")


if __name__ == "__main__":
    main()
