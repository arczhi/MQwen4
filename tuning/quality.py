#!/usr/bin/env python3
"""The inference quality gate.

Every "optimisation" -- fused dispatches, a different kernel, a different tile -- passes this before it is timed.
The criterion is provable equivalence, not "it still reads fine":

  1. the argmax (the next token) is the same
  2. the top-10 set is the same
  3. max|dlogit| <= 1e-3 (the fp32 reassociation noise; two runs of one configuration measure 0 here)
  4. the 64 greedy token ids are identical

usage:
  ./quality.py --baseline                # store (or overwrite) the baseline, on a known-good build
  ./quality.py                           # compare against it; exit code 1 on a regression
  ./quality.py --env NI_HC_PRECOMB=1     # measure a configuration
  ./quality.py --speed                   # also print each case's decode tok/s

Three cases cover three paths:
  short  300 tokens   -- one prefill chunk, short-context decode
  seam   3000 tokens  -- across a prefill chunk seam (2048 + 952)
  long   9000 tokens  -- several chunks, long-context decode
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "ni_run")
MODEL = os.path.expanduser("~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit")
STORE = os.path.join(ROOT, "tuning", "quality")
MANIFEST = os.path.join(STORE, "manifest.json")
GEN = 64

# fixed ids (a fixed seed, no tokenizer: a chat-template edit cannot move the baseline)
CASES = {"short": (1, 300), "seam": (2, 3000), "long": (3, 9000)}


def ids_for(seed, n):
    rng = np.random.default_rng(seed)
    return rng.integers(100, 120000, size=n, dtype=np.int64)


def run_case(name, seed, n, env_extra, out_bin):
    path = os.path.join(STORE, f"ids-{name}.txt")
    if not os.path.exists(path):
        np.savetxt(path, ids_for(seed, n), fmt="%d", delimiter=",")
    env = dict(os.environ)
    env.update(env_extra)
    logits = out_bin or os.path.join(STORE, f"logits-{name}.bin")
    p = subprocess.run([BIN, MODEL, "@" + path, str(GEN), "0", "--dump-logits", logits],
                       capture_output=True, text=True, env=env, timeout=1800)
    if p.returncode != 0:
        print(p.stderr[-800:], file=sys.stderr)
        raise SystemExit(f"{name}: ni_run failed")
    out = p.stderr + p.stdout
    ids = []
    for line in out.splitlines():
        if line.startswith("ids:"):
            ids = [int(t) for t in line[4:].split()]
    tps = None
    for line in out.splitlines():
        if "decode" in line and "tok/s" in line:
            tps = float(line.split("(")[1].split(" tok/s")[0])
    if len(ids) < GEN:
        raise SystemExit(f"{name}: only {len(ids)} ids came back")
    return np.fromfile(logits, dtype=np.float32), ids[:GEN], tps


def compare(base_lg, cur_lg, base_ids, cur_ids, tol):
    d = np.abs(base_lg - cur_lg)
    top_a = set(np.argsort(-base_lg)[:10].tolist())
    top_b = set(np.argsort(-cur_lg)[:10].tolist())
    same_ids = base_ids == cur_ids
    first_bad = next((i for i, (a, b) in enumerate(zip(base_ids, cur_ids)) if a != b), None)
    ok = (int(base_lg.argmax()) == int(cur_lg.argmax()) and top_a == top_b
          and float(d.max()) <= tol and same_ids)
    return ok, dict(max_diff=float(d.max()), mean_diff=float(d.mean()),
                    argmax=[int(base_lg.argmax()), int(cur_lg.argmax())],
                    top10_equal=top_a == top_b, ids_equal=same_ids, first_id_diff=first_bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="store (or overwrite) the baseline")
    ap.add_argument("--env", action="append", default=[], help="K=V, repeatable")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--speed", action="store_true")
    a = ap.parse_args()

    env_extra = {}
    for kv in a.env:
        k, _, v = kv.partition("=")
        env_extra[k] = v
    os.makedirs(STORE, exist_ok=True)

    if a.baseline:
        man = {"gen": GEN, "cases": {}}
        for name, (seed, n) in CASES.items():
            lg, ids, tps = run_case(name, seed, n, env_extra, None)
            man["cases"][name] = {"seed": seed, "tokens": n, "ids": ids,
                                  "top10": np.argsort(-lg)[:10].tolist(),
                                  "max_logit": float(np.abs(lg).max())}
            print(f"  baseline {name}: {n} tokens, {tps} tok/s, max|logit| {np.abs(lg).max():.3f}")
        man["env"] = env_extra
        json.dump(man, open(MANIFEST, "w"), indent=1)
        print(f"baseline written to {MANIFEST}")
        return 0

    if not os.path.exists(MANIFEST):
        raise SystemExit("no baseline: run --baseline first")
    man = json.load(open(MANIFEST))
    label = " ".join(f"{k}={v}" for k, v in env_extra.items()) or "default"
    print(f"===== quality: {label} =====")
    bad = 0
    for name, (seed, n) in CASES.items():
        ref = man["cases"][name]
        lg, ids, tps = run_case(name, seed, n, env_extra, f"/tmp/qg-{name}.bin")
        base_lg = np.fromfile(os.path.join(STORE, f"logits-{name}.bin"), dtype=np.float32)
        ok, st = compare(base_lg, lg, ref["ids"], ids, a.tol)
        bad += 0 if ok else 1
        sp = f"  {tps:5.1f} tok/s" if a.speed else ""
        print(f"  {'ok  ' if ok else 'FAIL'}  {name:5s} ({n} tok){sp}  "
              f"max|dlogit| {st['max_diff']:.2e}  top10 {'same' if st['top10_equal'] else 'differs'}  "
              f"ids {'same' if st['ids_equal'] else 'diverge at step %s' % st['first_id_diff']}")
    print("===== %s =====" % ("equivalent" if bad == 0 else f"{bad} case(s) regressed"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
