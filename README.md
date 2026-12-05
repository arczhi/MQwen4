<p align="center">
  <img src="docs/assets/mqwen4-logo.png" width="112" alt="MQwen4: a small bear, drawn in one line">
</p>

<h1 align="center">MQwen4</h1>

<p align="center"><b>Qwen4-35B-A3B on a MacBook Air M5, 32 GB.</b><br>
One model, one machine, measured on that machine.</p>

<p align="center">
  <img src="docs/assets/mqwen4-hero.webp" width="760" alt="A bear at a desk, typing on a laptop">
</p>

MQwen4 is a single-purpose build of [Kapitsa](https://github.com/nace-ai/kapitsa): **one model, one machine, measured on that machine.**

This is not a general inference engine. The only configuration built, run and measured here is
**Qwen4-35B-A3B (MLX 4-bit) on a MacBook Air M5, 32 GB, macOS 26.6**. Other models, other quantisations and other
Macs are untested in this tree; if you need them, use upstream.

Upstream commit: `7a233cfb` (v0.2.43). This tree adds three things on top: a correctness fix for the int8 KV
layout, a default speculative depth that suits this model, and the measurement harness every number below came
from. Nothing else in the engine was changed.

## The machine and the model

| | |
|---|---|
| Mac | MacBook Air, Apple M5, 10-core GPU, 32 GB unified memory, fanless |
| Bandwidth | 153 GB/s (Apple's figure for this chip) |
| Model | Qwen4-35B-A3B, MLX 4-bit: 35B parameters, 3B active per token, 40 layers, 256 routed experts, top-8 |
| Weights | 20.5 GB resident (wired) + a 12.8 GB Engram table mapped from the SSD, read row by row |
| KV cache | 26 KB/token fp16, so 150k context takes 3.9 GB |
| Total | about 24.4 GB of the 32 GB, which is why 150k is the configured context |

One decode step reads **1.974 GB**: 0.580 GB of routed experts (8 of 256 per layer) and 1.394 GB of dense weights
(attention, GDN, hyper-connections, shared expert, LM head). At 66.6 tok/s that is 131 GB/s, or **86% of this
Mac's bandwidth** — the step is bandwidth-bound, not compute-bound.

## Measured

All numbers from `ni_run` or a local `serve`, cold chassis, temperature 0, this 4-bit pack. The scripts that
produced them are in [`tuning/`](tuning/), and [`tuning/RESULTS.md`](tuning/RESULTS.md) has the full record,
including the runs that went nowhere.

### Decode

| Context | Output | Decode |
|---:|---:|---:|
| 289 | 600 | **66.6 tok/s** |
| 51K | 600 | **51.4 tok/s** |
| 96K | 600 | **35.1 tok/s** |

Two conditions matter more than the context length:

- **Outputs longer than about 1,500 tokens settle at 36–40 tok/s** whatever the context, because a fanless M5
  loses roughly 30% of its sustained clock after about 55 seconds at full load. This is thermal, not software.
- **If the weights stop being wired, decode falls to 22–28 tok/s.** macOS unpins the 20.5 GB under memory
  pressure and every token then re-reads weight pages from the SSD. The server logs
  `memory pressure warning: the weights are no longer kept wired while idle` when this happens. Restarting the
  server re-wires them in about 3.6 s and is faster than waiting.

### Prefill

78,227-token prompt, 150k context, fp16 KV: **108.9 s** (718 tok/s) with the planner's own 1024-row chunks.
Forcing 2048 rows on fp16 is slower (119.5 s); 2048 only wins with int8 KV (105.9 s).

### Speculative decoding

The engine's MTP head drafts tokens ahead. Depth 2 (upstream's default for this backend) verifies 3 rows per
cycle; depth 1 verifies 2. Each verified row routes to its own 8 experts, and a cycle reads the union of their
weights — so on a bandwidth-bound MoE the extra row costs more than the extra accepted token returns.

| Context | Depth 2 | Depth 1 | Output |
|---|---:|---:|---|
| ~3K | 65.0 tok/s | **72.7 tok/s** (+11.8%) | byte-identical |
| 51K | 47.6 tok/s | **49.4 tok/s** | byte-identical |

Depth 3 and 4 are slower still (53.3 and 34.4 tok/s) and stop reproducing the same text, so they are not offered.
This tree defaults to depth 1; `--spec 2` restores upstream's behaviour.

## What changed from upstream

| Change | File | Effect |
|---|---|---|
| `NI_KV_I8=1` no longer crashes on a multi-chunk prompt: the Qwen4 sparse-attention kernels read rows through `kv_int8.h` instead of assuming 256 halves | `src/kernels/qwen4.metal` | correctness only; int8 KV is **not** faster (decode −4.9%) and stays opt-in. Sent upstream as [PR #1504](https://github.com/nace-ai/kapitsa/pull/1504) |
| Default MTP draft depth 2 → 1 | `src/model/qwen4_exp.h` | +11.8% decode at short context, byte-identical output |
| `tuning/`: harness, quality gate, results | `tuning/` | not part of the binary |

### What was tried and rejected

Every one of these was measured, not assumed:

- **ANE for the projections** — Qwen4's dense projections run on the Neural Engine at 1.20% error and answer
  correctly, but the ANE finishes all 40 layers in 117–121 ms, 10% of a 37.6 s prefill, and the M5's GPU matrix
  units do the same GEMMs at the same speed. No end-to-end gain.
- **Dispatch fusion** — three candidates (fold `moe_combine` into the next gated residual, split `hc_pre` back
  out, retile the `o_proj` GEMV). All bitwise identical, all zero gain. The reverse experiment is the proof:
  **81 extra dispatches per token cost nothing**.
- **int8 KV as the default** — correct after the fix, but 4.9% slower to decode, and the memory it frees is spent
  by the planner on larger prefill chunks.
- **Pinning the prefill chunk** — 2048 rows is right for int8 KV, wrong for fp16; the planner's choice is already
  the fast one for this configuration.
- **Lower-bit quantisation of the 8-bit layers** — the one remaining lever worth about 10% (hyper-connections and
  the shared expert are 8-bit and account for 207 MB of the 1.974 GB per token), and it was **not** done: it trades
  quality, and the hyper-connections are the residual path. Speed is not worth it here.

## Build

Requires macOS 14 or newer, the Xcode command line tools, and CMake. Metal kernels are compiled at runtime, so the
build is short.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The result is `build/kapitsa` (about 14 MB) and `build/ni_run`, the headless runner the measurements use.

## Run

The model is expected at `~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit`. Fetch it once:

```bash
huggingface-cli download nace-ai/Qwen4-35B-A3B-MLX-4bit \
  --local-dir ~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit
```

Then:

```bash
./run-m5air.sh
```

That is the whole supported path: 150k context, one slot, no idle unload, draft depth 1, loopback only. It prints
its timings to the terminal and stops on Ctrl-C. Under the hood it is:

```bash
./build/kapitsa serve \
  --model ~/.cache/kapitsa/models/Qwen4-35B-A3B-MLX-4bit \
  --model-id Qwen4-35B-A3B-MLX-4bit \
  --host 127.0.0.1 --port 8000 \
  --context 150k --slots 1 \
  --idle-unload 0 --spec 1 --local
```

`--idle-unload 0` is there because the alternative is a 3.6 s reload after ten idle minutes, not because it makes
decode faster.

The server speaks the OpenAI API on `127.0.0.1:8000`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-MLX-4bit","messages":[{"role":"user","content":"17*23"}],"max_tokens":32}'
```

Any OpenAI-compatible client works; point it at `http://127.0.0.1:8000/v1`.

## Verify a change

`tuning/quality.py` is the gate every change in this tree passed. The engine is deterministic — two runs of the
same configuration produce bitwise-identical logits — so the gate can ask for exact equality rather than a
subjective look:

1. the same argmax (next token),
2. the same top-10 set,
3. `max|Δlogits| ≤ 1e-3`,
4. the same 64 greedy token ids.

Three cases cover one chunk (300 tokens), the 2048-row chunk seam (3,000) and long context (9,000).

```bash
./tuning/quality.py --baseline   # record a baseline on a known-good build (not committed: 1 MB per case)
./tuning/quality.py              # check; exit code 1 means a regression
./tuning/quality.py --env NI_KV_I8=1
```

`tuning/bench.py` is the timing harness: one server per case, a salted prompt so the prefix cache cannot fake a
fast prefill, and a cooldown between runs so a warm chassis cannot fake a slow one.

## Limits

- **One model, one Mac.** The numbers above do not transfer; a 24 GB Mac cannot hold the weights, and a fanless
  chassis throttles differently from a MacBook Pro.
- **Fanless ceiling.** Sustained long outputs sit near 36–40 tok/s. No flag changes that.
- **Memory pressure is the main failure mode.** Keep 25 GB or so free before starting; the server logs when the
  weights lose their wired status.
- **Upstream is the general engine.** For other models, quantisations, multi-Mac serving, the coding-agent
  launchers and the packaged install, use [nace-ai/kapitsa](https://github.com/nace-ai/kapitsa) and its
  [docs](https://github.com/nace-ai/kapitsa/tree/main/docs).

## Licence

Apache 2.0, inherited from upstream. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
Kapitsa is by [nace-ai](https://github.com/nace-ai); this tree is a measurement-driven fork of it.
