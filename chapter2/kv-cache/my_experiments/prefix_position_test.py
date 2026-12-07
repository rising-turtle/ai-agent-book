"""Does the POSITION of a changing line inside a long system prompt change prefix-cache reuse?

For each condition we send two requests back to back:
  1. warm   : system prompt with marker nonce A inserted at position p
  2. test   : same prompt, marker nonce B (different) at the same position p
Everything before p is identical across the two requests, everything from p on differs.
We time the test request (time to first streamed chunk) and read Ollama's own
prompt_eval_count / prompt_eval_duration. A 'same' control re-sends the warm prompt unchanged.
"""
import json
import random
import statistics
import sys
import time

import httpx

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:0.6b"
N_SENTENCES = 150   # ~2,000 prompt tokens, stays under Ollama's default 4096 context
REPEATS = 6

rng = random.Random(7)
words = ["archive", "ledger", "harbor", "signal", "ticket", "orchard", "vector", "window",
         "bridge", "pattern", "market", "lantern", "garden", "engine", "compass", "island"]
SENTENCES = [
    f"Rule {i}: the {rng.choice(words)} keeps record {rng.randint(1000, 9999)} "
    f"beside the {rng.choice(words)} and reports to the {rng.choice(words)}."
    for i in range(N_SENTENCES)
]


def build_system(marker_pos, nonce):
    """Insert 'CURRENT TIME: <nonce>' after marker_pos sentences (None = no marker)."""
    parts = list(SENTENCES)
    if marker_pos is not None:
        parts.insert(marker_pos, f"CURRENT TIME: {nonce}")
    return "You are a careful assistant.\n" + "\n".join(parts)


def request(system):
    body = {
        "model": MODEL,
        "stream": True,
        "think": False,
        "options": {"temperature": 0, "num_predict": 4},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Say OK."},
        ],
    }
    start = time.perf_counter()
    ttft = None
    final = {}
    with httpx.stream("POST", URL, json=body, timeout=120) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            msg = chunk.get("message", {})
            if ttft is None and (msg.get("content") or msg.get("thinking")):
                ttft = time.perf_counter() - start
            if chunk.get("done"):
                final = chunk
    total = time.perf_counter() - start
    return {
        "ttft": ttft if ttft is not None else total,
        "prompt_eval_count": final.get("prompt_eval_count"),
        "prompt_eval_ms": (final.get("prompt_eval_duration") or 0) / 1e6,
    }


# marker position = number of sentences before the changing line
CONDITIONS = [
    ("same (control)", "same"),
    ("change at START", 0),
    ("change at 25%", N_SENTENCES // 4),
    ("change at 50%", N_SENTENCES // 2),
    ("change at 75%", (3 * N_SENTENCES) // 4),
    ("change at END", N_SENTENCES),
]

request(build_system(None, ""))  # load the model once, not measured
results = {name: [] for name, _ in CONDITIONS}
for rep in range(REPEATS):
    for name, pos in CONDITIONS:  # interleave conditions to spread out drift
        nonce_a = f"{rep}-{name}-A-{rng.random()}"
        nonce_b = f"{rep}-{name}-B-{rng.random()}"
        if pos == "same":
            system = build_system(N_SENTENCES, nonce_a)
            request(system)           # warm
            results[name].append(request(system))   # identical -> expect full reuse
        else:
            request(build_system(pos, nonce_a))     # warm
            results[name].append(request(build_system(pos, nonce_b)))

print(f"model={MODEL}  sentences={N_SENTENCES}  repeats={REPEATS}\n")
print(f"{'condition':<18}{'TTFT mean (s)':>14}{'TTFT median':>13}{'prompt_eval_count':>19}{'prompt_eval_ms':>16}")
for name, _ in CONDITIONS:
    rs = results[name]
    counts = [r["prompt_eval_count"] for r in rs if r["prompt_eval_count"] is not None]
    print(f"{name:<18}{statistics.fmean(r['ttft'] for r in rs):>14.3f}"
          f"{statistics.median(r['ttft'] for r in rs):>13.3f}"
          f"{(statistics.fmean(counts) if counts else float('nan')):>19.0f}"
          f"{statistics.fmean(r['prompt_eval_ms'] for r in rs):>16.1f}")
json.dump(results, open(sys.argv[1], "w"), indent=2) if len(sys.argv) > 1 else None
