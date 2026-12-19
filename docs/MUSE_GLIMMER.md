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

## 8-bit key and value caches

On CUDA, add `--kv q8_0` to store keys and values in Q8_0. Each 256-value row uses
272 bytes including scales. This applies to both the 13 full attention layers and
the 39 sliding-window layers. It can change the answer compared with FP16.
The cache format is independent of the GGUF weight quantization.

For the Unsloth UD-Q3_K_XL GGUF, try the following after substituting your paths.

```sh
python terminal/tools/check_muse_glimmer.py --exe build/strata-poly --model /models/Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf --max-context 262144 --kv q8_0 --kv-whole
```

This reserves the full cache at startup. The two built-in prompts are short checks.
Use `--prompt-file example.txt` for longer UTF-8 inputs. Allow 384 tokens for the
reply, plus the chat template. Check for `q8_0 KV cache: 272 bytes a row` in the log.

## Prompt lookup

Prompt lookup guesses what comes next from text the model has already seen. It needs no
extra model. The default `--window 8` sets a ceiling of eight rows per verification call.
One row holds the known token. The policy can choose fewer than seven guesses or skip
lookup altogether. Use `--window 1` for serial decoding. Neither setting changes the
model's 2,048-token local attention window.

Glimmer uses the bounded verification path. It refuses the separate burst path even for
short calls. When only part of a burst was accepted, rollback erased earlier keys and
values in the sliding-window cache. Burst verification and replay could also change a
greedy choice by using a different reduction order.

### Checking lookup against serial decoding

Rebuild `strata-poly` and add `--compare-lookup` to the check command. Each of nine prompts
runs in a fresh `--window 1` process, so this check takes several model loads. The prompts
include multilingual copying, two Python functions and repeated lines with changing endings.
The check then runs two passes of 13 requests each. Each pass repeats one prompt and tests
output limits of 7, 8 and 9 tokens against the corresponding serial prefixes.

The first pass uses the default policy. The second sets a flat cost table for that process
only to exercise wider windows. It uses `STRATA_POLY_TRACE_LOOKUP=1` to count the rows
verified and kept by each bounded lookup call. It must see both full and partial keeps
at eight rows. Both passes check every generated token ID, including intermediate messages,
and the finish reason. At least two distinct prompts must each have accepted and rejected
guesses. The exact counts can vary with timing.

For a separate CUDA regression check, add `--check-dense-override` to the original check
command. It enables the INT8 kernel with `STRATA_DENSE_I8_TC_MIN_T=3` in both child
processes. A copy and a short arithmetic request precede a 2,166-token prompt. That
prompt starts generation ten rows before the sliding-window cache wraps. The default
policy must reach at least three rows in a verification call. All three replies and
a repeat of the last prompt must match serial decoding, token for token. The policy
uses timings, so the sequence of window sizes can vary.

The CUDA INT8 tensor core kernel normally starts at nine rows. Lowering its threshold
can change the order in which values are added. During bounded verification Glimmer
splits a projection into smaller calls to keep the same arithmetic as serial decoding.
At a threshold of one it uses one row per call. The lookup window can still hold eight
rows. The default threshold needs no extra calls.

For direct engine use, pass token IDs with `--tokens` or the native `--serve` protocol. Render the
GGUF template with its BOS token and parse the assistant message addressed to `user`. The end of
a message to `self` is an intermediate boundary. Stopping there discards the answer.

## Limits

This path runs one text sequence on one CUDA GPU with FP16 KV by default. The dense projections must fit on
the GPU alongside the cache and scratch buffers. On a 16 GiB GPU use `--prompt-batch 128`
as in the check. The default batch of 1,024 left no free memory reported by CUDA on the
16 GiB RTX 4080 at `--max-context 8192`.
Vision, draft models, setup discovery and the HTTP chat API are outside this path.
