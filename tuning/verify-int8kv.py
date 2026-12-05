#!/usr/bin/env python3
"""int8 KV: correctness and what the smaller rows buy.

1) One prompt, temperature 0, run once per layout and compare the text (shared prefix, similarity).
2) Long-context room: the fp16 plan's room against the int8 one at the same --context.

usage: verify-int8kv.py [--ctx-chars N] [--out-tokens N]
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request, difflib

MODEL = os.path.expanduser("~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit")
BIN = os.path.expanduser("~/coding/Kapitsa/build/kapitsa")
PORT = 8002
LOG = "/tmp/verify-int8.log"
PROMPT = ("Kapitsa is a native C++20 inference engine for Apple silicon. It runs mixture-of-experts "
          "models with hand-written Metal kernels and keeps a compressed attention cache. ")

def wait_ready(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False

def serve(env_extra, context="150k"):
    env = dict(os.environ); env.update(env_extra)
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":/opt/homebrew/bin:" + env.get("PATH", "")
    f = open(LOG, "w")
    p = subprocess.Popen([BIN, "serve", "--model", MODEL, "--model-id", "Qwen4-35B-A3B-MLX-4bit",
                          "--host", "127.0.0.1", "--port", str(PORT), "--context", context,
                          "--slots", "1", "--idle-unload", "0", "--local"],
                         stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    if not wait_ready():
        print("  server did not come up:"); print("".join(open(LOG, errors="ignore").readlines()[-8:]))
        raise SystemExit(1)
    return p

def stop(p):
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: pass
    try: p.wait(timeout=40)
    except Exception:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception: pass
    time.sleep(3)

def ask(prompt, out_tokens):
    body = {"model": "Qwen4-35B-A3B-MLX-4bit", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": out_tokens, "temperature": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    m = d["choices"][0]["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or ""), d.get("usage", {}), time.time() - t0

def kv_line():
    for l in open(LOG, errors="ignore"):
        if "memory:" in l and "KV room" in l:
            return l.strip()
    return "(not found)"

ap = argparse.ArgumentParser()
ap.add_argument("--ctx-chars", type=int, default=60000)
ap.add_argument("--out-tokens", type=int, default=300)
a = ap.parse_args()

base = PROMPT * max(1, a.ctx_chars // len(PROMPT))
prompt = base + "\n\nIn two or three sentences, summarise what the passage above is about."

results = {}
for label, env in (("fp16", {}), ("int8", {"NI_KV_I8": "1"})):
    print(f"\n===== {label} =====", flush=True)
    p = serve(env)
    try:
        print("  " + kv_line())
        ask("say OK", 8)  # warm-up
        t0 = time.time()
        content, reasoning, usage, wall = ask(prompt, a.out_tokens)
        u = usage.get("kapitsa", {})
        print("  prompt %s tok, %s tok out, prefill %s ms, decode %.1f tok/s, wall %.1fs"
              % (usage.get("prompt_tokens"), usage.get("completion_tokens"), u.get("prefill_ms"),
                 u.get("decode_tps", 0), wall))
        print("  reply: " + (content or "").strip()[:160].replace("\n", " "))
        results[label] = (content or "").strip() or (reasoning or "").strip()[-400:]
    finally:
        stop(p)

if len(results) == 2:
    x, y = results["fp16"], results["int8"]
    r = difflib.SequenceMatcher(None, x, y).ratio()
    same_prefix = 0
    for cx, cy in zip(x, y):
        if cx != cy: break
        same_prefix += 1
    print("\n===== agreement =====")
    print("  length fp16 %d / int8 %d" % (len(x), len(y)))
    print("  character similarity: %.1f%%" % (100 * r))
    print("  shared prefix: %d characters" % same_prefix)
    print("  fp16 opens: " + x[:100].replace("\n", " "))
    print("  int8 opens: " + y[:100].replace("\n", " "))
