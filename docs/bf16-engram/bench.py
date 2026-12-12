"""Reproducible local OpenAI chat sweep using the server's final timings."""
import argparse
import csv
import json
import random
import sys
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["bf16", "nf4", "nf4-host"])
parser.add_argument("--port", type=int, default=8095)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--words", type=int, nargs="+",
                    default=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 122880])
args = parser.parse_args()
model = "qwen4-35b-a3b-volta" + ("-bf16" if args.mode == "bf16" else "")
words = ("system memory processing data network computer file state code time "
         "table input output key name value test process number result").split()


def request(seed, count, limit):
    rng = random.Random(seed)
    text = f"{seed} " + " ".join(rng.choices(words, k=count))
    text += "\nWrite a detailed technical tutorial of at least 2000 words using these terms."
    body = {"model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": limit, "temperature": 0, "seed": 42, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)["timings"]


request(9999999, 128, 32)
out = csv.writer(sys.stdout)
out.writerow(["mode", "round", "words", "computed_tokens", "cached_tokens", "output_tokens",
              "prefill_s", "prefill_tok_s", "decode_tok_s", "accepted_pct"])
for repeat in range(args.rounds):
    for i, count in enumerate(args.words):
        t = request(10000 + 100 * repeat + i, count, 1024)
        rate = 100 * t["draft_n_accepted"] / t["draft_n"] if t.get("draft_n") else ""
        out.writerow([args.mode, repeat + 1, count, t["prompt_n"], t["cache_n"], t["predicted_n"],
                      t["prompt_ms"] / 1000, t["prompt_per_second"], t["predicted_per_second"], rate])
        sys.stdout.flush()
