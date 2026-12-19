"""Exercise the native strata-poly decoder with Meta's Muse Glimmer 1.5 30B INT4 GGUF.

Run the two greedy checks, compare lookup against serial decoding with
--compare-lookup, or supply --prompt to print one answer. Only the
assistant's message to the user is displayed. See docs/MUSE_GLIMMER.md.
"""
from __future__ import annotations

import argparse
import datetime
from pathlib import Path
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


def generate(exe, model, prompts, *, serial=False):
    # A single engine load also tests switching requests between short and long contexts.
    commands = "".join("GEN 384 " + ",".join(map(str, ids)) + "\n" for ids in prompts)
    result = subprocess.run(
        [exe, "--model", model, "--serve", "--max-context", "4096", "--prompt-batch", "128",
         *(["--window", "1"] if serial else [])],
        input=commands + "QUIT\n", stdout=subprocess.PIPE, text=True, check=True, timeout=600,
    )
    outputs, tokens = [], []
    accepted = proposed = 0
    for line in result.stdout.splitlines():
        if line.startswith("ERR"):
            raise SystemExit(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            fields = line.split()
            if len(fields) < 8 or fields[5] != "stop" or int(fields[1]) != len(tokens):
                raise SystemExit(f"Incomplete reply from strata-poly ({line})")
            accepted += int(fields[6])
            proposed += int(fields[7])
            outputs.append(tokens)
            tokens = []
    if len(outputs) != len(prompts) or tokens:
        raise SystemExit("Missing or extra engine replies")
    return outputs, accepted, proposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt", help="ask a single question instead of running the checks")
    mode.add_argument("--compare-lookup", action="store_true", help="check every generated ID against --window 1")
    args = parser.parse_args()
    meta = GGUFFile(args.model).metadata
    if meta.get("general.architecture") != "muse-glimmer":
        parser.error("expected a Muse Glimmer GGUF")
    tok = Tokenizer.from_gguf(args.model)
    bos = tok.decode([meta["tokenizer.ggml.bos_token_id"]])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "chat_template.jinja"
        path.write_text(meta["tokenizer.chat_template"], encoding="utf-8")
        template = ChatTemplate(path)
    cases = CASES if args.prompt is None else [(args.prompt, None)]
    if args.compare_lookup:
        cases = CASES + LOOKUP_CASES
    date = "2026-12-19" if args.prompt is None else datetime.date.today().isoformat()
    prompts = []
    for text, _ in cases:
        rendered = template.render([{"role": "user", "content": text}], bos_token=bos,
                                   current_date=date, reasoning_effort="low")
        ids = tok.encode(rendered, parse_special=True)
        if len(ids) + 384 > 4096:
            parser.error("prompt leaves fewer than 384 tokens for the reply")
        prompts.append(ids)
    if args.prompt is None and len(prompts[1]) <= meta["muse-glimmer.attention.sliding_window"] + 128:
        raise SystemExit("The recall check needs to wrap the sliding-window ring")
    outputs, accepted, proposed = generate(args.exe, args.model, prompts)
    if args.compare_lookup:
        baseline, _, serial_guesses = generate(args.exe, args.model, prompts, serial=True)
        if serial_guesses or not 0 < accepted < proposed:
            raise SystemExit(f"Expected both accepts and rejects with lookup ({accepted}/{proposed}), "
                             f"zero guesses with --window 1 ({serial_guesses})")
        for i, (got, want) in enumerate(zip(outputs, baseline), 1):
            if got != want:
                pos = next((j for j, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                raise SystemExit(f"Case {i} diverged at generated token {pos + 1}")
        print(f"PASS  {sum(map(len, outputs))} token IDs matched, {accepted}/{proposed} guesses accepted")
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
        else:
            print(f"PASS  {len(ids)} prompt tokens, {len(output)} generated, answer {answer}")


if __name__ == "__main__":
    main()
