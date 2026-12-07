# Why a stable prefix matters for KV caching

A small local experiment for Chapter 2, Experiment 2-3 (`kv-cache`).

## Question

If one line in a long prompt changes on every request (for example `CURRENT TIME: ...`), does it matter *where* that line sits?

## Setup

- Model: `qwen3:0.6b` on local Ollama, `temperature=0`, thinking off, `num_predict=4`.
- Prompt: a system prompt of 150 filler "rule" sentences, about 3,570 tokens, plus the user message "Say OK."
- For each condition, a warm-up request is sent first. Then a test request goes out whose `CURRENT TIME: <nonce>` line has a different nonce.
- The line is inserted at the start, 25%, 50%, 75% or the end of the system prompt. A control re-sends the identical prompt.
- Everything before the changed line is identical across the two requests. Everything after it is the same text but cannot be reused.
- Measured: time to first token (TTFT) and Ollama's `prompt_eval_duration`.
- 6 interleaved repeats per condition, run twice (12 samples per condition).

## Results (mean of 12 samples)

| Condition | TTFT (s) | Prefill (ms) | TTFT range (s) | vs. control |
|---|---|---|---|---|
| Identical prompt (control) | 0.019 | 8.8 | 0.017-0.032 | 1x |
| Change at END | 0.051 | 38.9 | 0.046-0.075 | 2.7x |
| Change at 75% | 0.340 | 329.0 | 0.290-0.439 | 18x |
| Change at 50% | 0.621 | 565.3 | 0.535-0.699 | 33x |
| Change at 25% | 0.847 | 765.9 | 0.730-1.062 | 45x |
| Change at START | 0.965 | 889.5 | 0.820-1.156 | 51x |

The two runs agree within about 4% and give the same ordering. The ranges of neighbouring conditions do not overlap, except between 25% and START, where they do overlap a little.

## What it shows

1. **The cache is a prefix cache.** Reuse stops at the first token that differs. Everything after that point is recomputed, even if it is identical text.
2. **Cost grows with how early the change is.** Prefill time falls roughly in line with the share of the prompt that comes *after* the change. A change at the very start forfeits the whole prompt, about 0.95 s here. A change at the end forfeits almost nothing.
3. **The reported token count hides it.** `prompt_eval_count` stayed at about 3,570 in every condition, so on this Ollama version only the timing shows the cache working.
4. **The effect scales.** This is a 0.6B model on a laptop with a 3.5k-token prompt. Agent prompts are often 10k+ tokens with larger models, so the absolute cost, and the API price difference for cached tokens, is bigger.

## Practical rules for agent prompts

- Keep the system prompt and tool definitions byte-identical between requests.
- Do not put timestamps, user names, credit balances or per-request IDs in the system prompt.
- Put anything that changes in a new message at the end of the conversation.
- Keep the tool list in a fixed order, because a reordered list changes the prefix. This is the `shuffled_tools` mode in the book.
- Append to the history. Do not edit or truncate earlier messages (the `sliding_window` mode).

## Caveats

- One model, one machine, one prompt length. The trend is clear but the exact numbers will differ elsewhere.
- Ollama may also keep the cache for only the most recent request. A server with many concurrent users behaves differently.
- This tested only the local mechanism. It did not run the book's real `--compare` benchmark against a paid API.

## Files

- `prefix_position_test.py`: the experiment script. Run it with `uv run python prefix_position_test.py out.json`, with Ollama serving `qwen3:0.6b`.
- `prefix_position_results.json`, `prefix_position_results_run2.json`: raw samples (`ttft`, `prompt_eval_count`, `prompt_eval_ms`) per condition.
