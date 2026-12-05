#!/usr/bin/env python3
"""A/B measurements for Qwen4-35B-A3B: one fresh server per case, one salted prompt, one line of numbers.

usage: bench.py --label NAME [--ctx-chars N] [--out-tokens N] [--env K=V ...] [--serve-arg ARG ...]

Each case starts its own server and kills it afterwards, so no case inherits another's prefix cache, thermal
history or memory plan. The prompt carries a random salt for the same reason.
"""
import argparse, json, os, re, signal, subprocess, sys, time, urllib.request

MODEL = os.path.expanduser("~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit")
BIN = os.path.expanduser("~/coding/Kapitsa/build/kapitsa")
PORT = 8000
LOG = "/tmp/tune-serve.log"

def wait_ready(timeout=180):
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

def post(payload, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, time.time() - t0

def build_prompt(ctx_chars, needle=None, salt=None):
    base = ("The Kapitsa engine runs a mixture-of-experts model on Apple silicon. "
            "Experts are selected per token, and attention reads a compressed cache. ")
    n = max(1, ctx_chars // len(base))
    body = base * n
    if salt:
        body = f"[session {salt}] " + body
    if needle:
        pos = len(body) // 2
        body = body[:pos] + needle + body[pos:]
    return body + ("\n\nQuestion: explain in detail how mixture-of-experts routing and attention "
                   "caching interact on Apple silicon. Write at least 400 words of plain prose, no lists.")

def last_chat_line(logpath):
    try:
        txt = open(logpath, errors="ignore").read()
    except FileNotFoundError:
        return None
    lines = [l for l in txt.splitlines() if "[kapitsa] chat:" in l]
    return lines[-1] if lines else None

def parse(line):
    if not line:
        return {}
    m = re.search(r"prompt (\d+) \(cached (\d+)\) in (\d+) ms.*?(\d+) tokens in (\d+) ms \(([\d.]+) tok/s\)", line)
    if not m:
        return {}
    p, c, pt, out, dt, dts = m.groups()
    return dict(prompt=int(p), cached=int(c), prefill_ms=int(pt), out=int(out),
                decode_ms=int(dt), decode_tps=float(dts))

def run_case(label, env_extra, ctx_chars, out_tokens, needle=None, keep=False, repeat=1, pause=0, serve_args=None):
    print(f"\n===== {label} =====", flush=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    env = dict(os.environ)
    env.update(env_extra)
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":/opt/homebrew/bin:" + env.get("PATH", "")
    f = open(LOG, "w")
    proc = subprocess.Popen(
        [BIN, "serve", "--model", MODEL, "--model-id", "Qwen4-35B-A3B-MLX-4bit",
         "--host", "127.0.0.1", "--port", str(PORT), "--context", "150k",
         "--slots", "1", "--idle-unload", "0", "--local"] + (serve_args or []),
        stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        if not wait_ready():
            print("server did not come up; tail of the log:")
            print("".join(open(LOG, errors="ignore").readlines()[-12:]))
            return {"label": label, "error": "not ready"}
        # one warm-up request: pipeline creation and the first page faults are not part of the measurement
        post({"model": "Qwen4-35B-A3B-MLX-4bit",
              "messages": [{"role": "user", "content": "say OK"}],
              "max_tokens": 8, "temperature": 0})
        prompt = build_prompt(ctx_chars, needle, salt=os.urandom(6).hex())
        runs = []
        for i in range(repeat):
            payload = {"model": "Qwen4-35B-A3B-MLX-4bit",
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": out_tokens, "temperature": 0}
            body, wall = post(payload)
            stats = parse(last_chat_line(LOG))
            runs.append(stats.get("decode_tps"))
            print(f"  run {i+1}: {stats.get('decode_tps')} tok/s ({stats.get('out')} tok, wall {wall:.1f}s)",
                  flush=True)
            if pause and i + 1 < repeat:
                time.sleep(pause)
        msg = body["choices"][0]["message"]
        text = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        usage = body.get("usage", {})
        res = dict(label=label, env=env_extra, runs=runs,
                   wall_s=round(wall, 1),
                   prompt_tokens=stats.get("prompt", usage.get("prompt_tokens")),
                   out_tokens=stats.get("out", usage.get("completion_tokens")),
                   prefill_ms=stats.get("prefill_ms"), decode_ms=stats.get("decode_ms"),
                   decode_tps=stats.get("decode_tps"),
                   answer=text[:120], reasoning_tail=(reasoning[-160:] if reasoning else ""))
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return res
    finally:
        if not keep:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            try:
                proc.wait(timeout=30)
            except Exception:
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception: pass
            time.sleep(2)
        f.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx-chars", type=int, default=200000)
    ap.add_argument("--out-tokens", type=int, default=512)
    ap.add_argument("--needle", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--pause", type=int, default=0)
    ap.add_argument("--cooldown", type=int, default=0)
    ap.add_argument("--serve-arg", action="append", default=[], help="extra serve argument, e.g. --serve-arg --prefill-chunk --serve-arg 2048")
    a = ap.parse_args()
    env_extra = dict(e.split("=", 1) for e in a.env)
    if a.cooldown:
        print(f"cooling down for {a.cooldown}s ...", flush=True)
        time.sleep(a.cooldown)
    r = run_case(a.label, env_extra, a.ctx_chars, a.out_tokens, a.needle, repeat=a.repeat, pause=a.pause,
                 serve_args=a.serve_arg)
    if a.json_out:
        old = []
        if os.path.exists(a.json_out):
            try: old = json.load(open(a.json_out))
            except Exception: old = []
        old.append(r)
        json.dump(old, open(a.json_out, "w"), ensure_ascii=False, indent=2)
