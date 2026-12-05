#!/usr/bin/env python3
"""MTP draft depth: does a deeper draft pay, on real text, at equal output?

`--spec N` only changes how many tokens the MTP head drafts per cycle. At temperature 0 the verify step
accepts a draft only when it matches the target's own argmax, so the output is meant to be identical for
every depth. This script checks both halves of that claim:

  quality  the returned text is byte-identical across depths (temp 0, same prompt)
  speed    decode tok/s from the server's own log line

usage: ./spec-ab.py [--specs 1,2,3,4] [--out-tokens 400] [--port 8011]
"""
import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "kapitsa")
MODEL = os.path.expanduser("~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit")
LOG = "/tmp/spec-ab-serve.log"

PROMPT = (
    "Explain, for an engineer who knows transformers but not this model, how a mixture-of-experts layer "
    "routes tokens and why load balancing across experts is hard. Cover the router, top-k selection, "
    "capacity and dropping, and the auxiliary losses people use. Be concrete and use short paragraphs. "
    "Finish with two failure modes you would look for when a MoE model underperforms its dense equivalent."
)

CHAT_RE = re.compile(r"chat: prompt (\d+).*?, (\d+) tokens in (\d+) ms \(([\d.]+) tok/s\)")


def wait_ready(port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def ask(port, out_tokens):
    body = json.dumps({
        "model": "Qwen4-35B-A3B-MLX-4bit",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": out_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    wall = time.time() - t0
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return text, d.get("usage", {}), wall


def run(spec, out_tokens, port):
    if os.path.exists(LOG):
        os.remove(LOG)
    args = [BIN, "serve", "--model", MODEL, "--model-id", "Qwen4-35B-A3B-MLX-4bit",
            "--host", "127.0.0.1", "--port", str(port), "--context", "32k", "--slots", "1",
            "--idle-unload", "0", "--local"]
    if spec:
        args += ["--spec", str(spec)]
    with open(LOG, "w") as fh:
        proc = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT,
                                preexec_fn=os.setsid)
    try:
        if not wait_ready(port):
            raise SystemExit(f"spec={spec}: server did not come up")
        ask(port, 16)
        text, usage, wall = ask(port, out_tokens)
        time.sleep(0.5)
    finally:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    log = open(LOG, encoding="utf-8", errors="ignore").read()
    m = CHAT_RE.findall(log)
    ctx, ntok, ms, tps = (int(m[-1][0]), int(m[-1][1]), int(m[-1][2]), float(m[-1][3])) if m else (0, 0, 0, 0.0)
    return {"spec": spec, "text": text, "usage": usage, "wall": wall,
            "ctx": ctx, "tokens": ntok, "ms": ms, "tps": tps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default="1,2,3,4")
    ap.add_argument("--out-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=8011)
    a = ap.parse_args()
    specs = [int(s) for s in a.specs.split(",")]

    rows = []
    for s in specs:
        print(f"spec={s} ...", flush=True)
        rows.append(run(s, a.out_tokens, a.port))
        r = rows[-1]
        print(f"  ctx {r['ctx']}  out {r['tokens']}  {r['tps']:.1f} tok/s  "
              f"chars {len(r['text'])}", flush=True)

    ref = rows[0]
    print("\n=== 输出是否逐字相同（以第一个为基准）===")
    for r in rows:
        same = r["text"] == ref["text"]
        print(f"  spec={r['spec']}: {'identical' if same else 'DIFFERENT'}  ({r['tps']:.1f} tok/s)")
    print("\n=== 速度 ===")
    base = ref["tps"] or 1
    for r in rows:
        print(f"  spec={r['spec']}: {r['tps']:6.1f} tok/s  {100*(r['tps']-base)/base:+6.1f}%")
    json.dump([{k: v for k, v in r.items() if k != 'text'} | {"chars": len(r["text"])} for r in rows],
              open("/tmp/spec-ab.json", "w"), indent=1)


if __name__ == "__main__":
    main()
