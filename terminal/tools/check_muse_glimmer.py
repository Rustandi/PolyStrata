"""Exercise the native strata-poly decoder with Meta's Muse Glimmer 1.5 30B INT4 GGUF.

Run the two greedy checks, or supply --prompt to print one answer. Only the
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


def generate(exe, model, prompts):
    # A single engine load also tests switching requests between short and long contexts.
    commands = "".join("GEN 384 " + ",".join(map(str, ids)) + "\n" for ids in prompts)
    result = subprocess.run(
        [exe, "--model", model, "--serve", "--max-context", "4096", "--prompt-batch", "128"],
        input=commands + "QUIT\n", stdout=subprocess.PIPE, text=True, check=True, timeout=600,
    )
    outputs, tokens = [], []
    for line in result.stdout.splitlines():
        if line.startswith("ERR"):
            raise SystemExit(line)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            fields = line.split()
            if fields[5] != "stop" or int(fields[1]) != len(tokens):
                raise SystemExit(f"Incomplete reply from strata-poly ({line})")
            outputs.append(tokens)
            tokens = []
    if len(outputs) != len(prompts) or tokens:
        raise SystemExit("Missing or extra engine replies")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", help="ask a single question instead of running the checks")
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
    outputs = generate(args.exe, args.model, prompts)
    for ids, output, (_, expected) in zip(prompts, outputs, cases):
        if not output or output[-1] != meta["tokenizer.ggml.eot_token_id"]:
            raise SystemExit("Missing end of turn")
        last = tok.decode(output[:-1]).split("<|start|>assistant")[-1]
        header, marker, body = last.partition("<|message|>")
        if not marker or header != " to=user" or not body.strip():
            raise SystemExit("Missing final assistant message to the user")
        answer = body.strip()
        if expected is None:
            print(answer)
        elif answer != expected:
            raise SystemExit(f"Expected {expected!r}, got {answer!r}")
        else:
            print(f"PASS  {len(ids)} prompt tokens, {len(output)} generated, answer {answer}")


if __name__ == "__main__":
    main()
