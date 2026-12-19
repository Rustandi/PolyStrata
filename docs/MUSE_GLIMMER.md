# Muse Glimmer 1.5 30B on strata-poly

The CUDA build can run the text decoder in Meta's
[INT4 Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa).
Download `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` only. It includes the tokenizer and chat template.
The packed INT4 safetensors are a [separate distribution](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md).

Build the `strata-poly` target with CUDA enabled. From the repository root, use the Terminal's Python
environment and substitute your executable and model paths.

```sh
python terminal/tools/check_muse_glimmer.py --exe build/strata-poly --model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

The check starts one `strata-poly --serve` process over stdin and stdout. It uses greedy decoding,
a 4,096-token context, 128-token prompt batches and low reasoning effort. The first answer should be
`63`. The second prompt puts the code `JADE` more than 2,048 tokens before the question, past the
local attention window. Both replies must reach the end of turn. Add `--prompt "Your question"`
to try a single message with the same settings.

## Prompt lookup

The default `--window 8` checks one known token and up to seven guesses from previous text
in a single pass. It needs no extra model. Use `--window 1` for serial decoding. The window
controls verification during generation and leaves the model's 2,048-token local attention
window unchanged. Larger lookup bursts are disabled for Glimmer because they produced
repeated text in testing.

Add `--compare-lookup` to the check command to compare the default with `--window 1`.
It runs six greedy requests per process, including an exact copy and a Python function.
The check requires both accepted and rejected guesses, identical generated token IDs
including intermediate messages, and an end of turn for each reply.

For direct engine use, pass token IDs with `--tokens` or the native `--serve` protocol. Render the
GGUF template with its BOS token and parse the assistant message addressed to `user`. The end of
a message to `self` is an intermediate boundary. Stopping there discards the answer.

## Limits

This path runs one text sequence on one CUDA GPU with FP16 KV. The dense projections must fit on
the GPU alongside the cache and scratch buffers. The check ran on a 16 GiB RTX 4080.
Vision, draft models, setup discovery and the HTTP chat API are outside this path.
