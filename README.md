<p align="center">
  <img src="docs/assets/mqwen4-logo.png" width="140" alt="MQwen4: a small bear sitting behind a laptop">
</p>

<h1 align="center">MQwen4</h1>

<p align="center"><b>Qwen4-35B-A3B on a MacBook Air M5, 32 GB.</b><br>
One model, one machine, measured on that machine.</p>

Machine-readable summary for language models: [`llms.txt`](llms.txt).

MQwen4 is a single-purpose build of [Kapitsa](https://github.com/nace-ai/kapitsa): **one model, one machine, measured on that machine.**

This is not a general inference engine. The only configuration built, run and measured here is
**Qwen4-35B-A3B (MLX 4-bit) on a MacBook Air M5, 32 GB, macOS 26.6**. Other models, other quantisations and other
Macs are untested in this tree; if you need them, use upstream.

## Where this comes from

MQwen4 is an independent project that started from [Kapitsa](https://github.com/nace-ai/kapitsa) at commit
`7a233cfb` (v0.2.43), Apache-2.0, and it keeps that licence. Kapitsa is the engine; what is here is that engine
configured, measured and trimmed for one model on one machine.

This tree adds three things on top of that commit: a default speculative depth that suits this model, a fused
gate/up kernel in the decode path, and the measurement harness every number below came from. The int8 KV layout fix
this project started with was merged upstream as
[nace-ai/kapitsa#1504](https://github.com/nace-ai/kapitsa/pull/1504). Nothing else in the engine was changed, and
every change that was kept is bitwise identical to what upstream produces — `tuning/quality.py` is the gate.

If you want the engine for other models, other quantisations or other Macs, use upstream. This repository is not a
fork of it in the sense of tracking it: it is a derivative that will not merge upstream changes wholesale.

## The machine and the model

| | |
|---|---|
| Mac | MacBook Air, Apple M5, 10-core GPU, 32 GB unified memory, fanless |
| Bandwidth | 153 GB/s (Apple's figure for this chip) |
| Model | Qwen4-35B-A3B, MLX 4-bit: 35B parameters, 3B active per token, 40 layers, 256 routed experts, top-8 |
| Weights | 20.5 GB resident (wired) + a 12.8 GB Engram table mapped from the SSD, read row by row |
| KV cache | 26 KB/token fp16, so 150k context takes 3.9 GB |
| Total | about 24.4 GB of the 32 GB, which is why 150k is the configured context |

One decode step reads **1.974 GB** of weights: 0.580 GB of routed experts (8 of 256 per layer) and 1.394 GB of
dense (attention, GDN, hyper-connections, shared expert, LM head). With speculative depth 1 a step is a *cycle*
that verifies two rows and yields 1.5–1.9 tokens, and it reads about **2.5 GB** — the dense weights once, the
union of both rows' experts. At 23.5 ms per cycle that is **107 GB/s, or 70% of this Mac's bandwidth**.

An earlier version of this file said 86% and concluded the step was bandwidth-bound with nothing left. That was
arithmetic, not measurement: it divided the per-token weight total by the token rate, counting the dense weights
once per token when a cycle reads them once for two. The step is **not** saturated. Attributing the cycle needs a measurement that does not disturb it: `NI_DUP` runs
one kernel twice inside the normal pipeline, and the difference against a plain run is its cost in context
(`NI_PROFILE` cannot do this — it gives every dispatch its own command buffer, and the numbers it produces imply
bandwidth this chip does not have).

| Kernel | ms/cycle | Share |
|---|---:|---:|
| `qmvs_multi` (attention and GDN projections) | 7.9 | 35% |
| `moe_gate_up_rows_g64` (gate and up in one pass) | 4.5 | 20% |
| `hc_down_sk3` + `hc_up_mix4` (hyper-connections) | 3.6 | 16% |
| `moe_down_rows_g64` | 1.9 | 8% |
| `gdn_step_verify_sg` | 0.7 | 3% |
| everything else (attention, router, top-k, LM head, sampling) | ~4.1 | 18% |

These are `NI_DUP` differences, which is what removing a dispatch would actually save — a lower bound for anything
that overlaps a neighbour (duplicating the 286 MB LM head costs 0.04 ms, because the copy runs underneath other
work). The hyper-connections are 162 dispatches of about 25 us over 1 MB matrices: latency-bound by shape, and
`hc_up` reads what `hc_down` wrote, so the pair cannot be merged.

The dense projections move about 0.77 GB per cycle over 7.9 ms: **97 GB/s**, against 129 GB/s for the expert
gate/up kernel. In isolation the same kernel runs at 64.5 GB/s with 64 threads a threadgroup and 131.4 with 128
(`tools/bench_qmvs.cpp`) — the cost scales with threadgroups, not bytes — but 128 threads is **4% slower in the
cycle**, because small threadgroups are what let the GPU cover each other's memory latency. Five structural changes
to this kernel have now been measured in place (2 or 8 rows per threadgroup, staged x, the pair kernel, 128
threads) and all of them lose. The remaining 30% is a scheduling problem, not a kernel one: decode runs a single
chain, so nothing overlaps it the way prefill's two-chain `play_pair` does.

Two rows against a 2048-wide matrix do not fill ten GPU cores; the LM head reaches 90% because its N is two
orders of magnitude wider. Splitting K across more threadgroups is the obvious fix and is not in this tree yet.

## Measured

All numbers from `ni_run` or a local `serve`, cold chassis, temperature 0, this 4-bit pack. The scripts that
produced them are in [`tuning/`](tuning/), and [`tuning/RESULTS.md`](tuning/RESULTS.md) has the full record,
including the runs that went nowhere.

### Decode

600-token outputs, temperature 0, one server per case, 60 s of cooldown between runs, `--spec 1` (the default in
this tree). Prose prompts, not synthetic ids: random ids make the MTP head look better than it is, because the
model degenerates into repetition and every draft gets accepted (that measurement reads 79 tok/s at 289 tokens).

| Context | Output | Decode |
|---:|---:|---:|
| 302 | 600 | **69.7 tok/s** |
| 51K | 600 | **59.2 tok/s** |
| 96K | 600 | **46.6 tok/s** |

Heat moves these by about 15% either way, and the 96K case more than that: it has read 36.7 on a hot chassis and
56.9 after a cooldown, so treat it as a range rather than a point. The 51K case has read 49.4 to 59.2. These are
ceilings for a cold machine, not constants.

Two conditions matter more than the context length:

- **Outputs longer than about 1,500 tokens settle at 36–40 tok/s** whatever the context, because a fanless M5
  loses roughly 30% of its sustained clock after about 55 seconds at full load. This is thermal, not software.
- **Decode right after a long prefill is 32–38 tok/s**, not the numbers above: 110 s of prefill at full load is
  already enough to cost a third of the clock.
- **If the weights stop being wired, decode falls to 22–28 tok/s.** macOS unpins the 20.5 GB under memory
  pressure and every token then re-reads weight pages from the SSD. The server logs
  `memory pressure warning: the weights are no longer kept wired while idle` when this happens. Restarting the
  server re-wires them in about 3.6 s and is faster than waiting.

### Prefill

| Prompt | Prefill | Rate |
|---:|---:|---:|
| 51,488 | 65.5 s | 786 tok/s |
| 95,888 | 132.1 s | 726 tok/s |

Both from a cool chassis. Heat moves prefill more than anything else in this file, because it runs the GPU flat out
for a minute or more: after the chip has been busy, the 95,888-token prompt has taken 163 s (588 tok/s) instead of
132 s, and a 60,835-token one 109.9 s (554 tok/s). That is 23% apart with nothing changed but the temperature.

The chunk size does not matter in this configuration, and the reason is in the kernel selection: the routed
experts' prefill GEMMs land on `qrm_gu` / `qrm_dn`, whose tiles are **32 rows** (`NI_MOE_QMR` in the startup log).
A 1024-row chunk hands each of 256 experts `1024 × 8 / 256 = 32` rows — exactly one tile, nothing to pad. Measured
at 51.5K tokens over two interleaved rounds with 40 s of cooldown:

| Chunk | Round 1 | Round 2 |
|---|---:|---:|
| auto (1024) | 63.2 s | 67.8 s |
| 1536 | 63.9 s | 67.1 s |
| 2048 | 65.1 s | 71.0 s |

The spread between configurations is smaller than the drift between rounds, so they are the same. An earlier
version of this file recommended pinning 2048 rows; that was measured with int8 KV and does not hold on fp16.

### Prefix cache

This is the number that decides how the engine feels in use, and it is not a tok/s figure. A 60,835-token first
turn costs 109.9 s of prefill. The next turn of the same conversation sends 60,855 tokens, of which 60,831 are
already in the cache:

```
turn 1   prompt 60835 (cached     0)   109872 ms
turn 2   prompt 60855 (cached 60831)      168 ms
```

0.17 s instead of 110 s. So keep a conversation inside one server process — and note that `--disk-cache` is on by
default (12 GB here, in `~/.cache/kapitsa/prefix-cache`) and survives restarts, which is what makes the 3.6 s
re-wire after a memory-pressure episode cheap.

### Speculative decoding

The engine's MTP head drafts tokens ahead. Depth 2 (upstream's default for this backend) verifies 3 rows per
cycle; depth 1 verifies 2. Each verified row routes to its own 8 experts, and a cycle reads the union of their
weights — so on a bandwidth-bound MoE the extra row costs more than the extra accepted token returns.

| Context | Depth 2 | Depth 1 | Output |
|---|---:|---:|---|
| ~3K | 65.0 tok/s | **72.7 tok/s** (+11.8%) | byte-identical |
| 51K | 47.6 tok/s | **49.4 tok/s** | byte-identical |

These are the A/B figures, measured before depth 1 became the default; the decode table above is the shipped
configuration. Depth 3 and 4 are slower still (53.3 and 34.4 tok/s) and stop reproducing the same text, so they
are not offered. `--spec 2` restores upstream's behaviour.

### How this compares

Same model, same chip: an M5 with a 10-core GPU and 32 GB of unified memory. Everything here is somebody else's
published number, kept exactly as they reported it.

| Engine | Quantisation | Decode | Prompt | Source |
|---|---|---:|---:|---|
| oMLX v0.8.5 (MTP on) | `oQ4e-mtp`, mixed precision | **20.9 tok/s** at 1K | 680 tok/s at 4K | [omlx.ai session](https://omlx.ai/benchmarks/performance/0j17p9ly), peak memory 13.1 GB |
| llama.cpp b12977 | `AD-IQ3_S`, 3-bit | **31.0 tok/s** | not reported | [llamaperf report](https://llamaperf.com/report/ea49f7b8-277c-4001-8a3a-2b9b0f0fa9ea) |
| **this tree** | MLX 4-bit | **69.7 tok/s** at 302 | 786 tok/s at 51K | measured here, above |

Read that carefully before quoting it:

- Those are **single community uploads**, not controlled experiments. The oMLX session is a Python coding prompt at
  temperature 1; the numbers above are prose at temperature 0 with 600-token outputs. Context lengths differ too.
- Their quantisations are **not the same class**. The oMLX session peaks at 13.1 GB, against 21.4 GB here, so it is
  reading fewer bytes per token and still decoding at a third of the rate.
- The oMLX session's decode rate *rises* with context (20.9 at 1K, 29.8 at 16K), which suggests its 1K figure carries
  warm-up. This tree's falls (69.7 at 302 to 46.6 at 96K), as a bandwidth-bound decode should.

The cross-check that does not depend on prompt shape: on an M5 Max (128 GB, roughly 3.5x this Mac's bandwidth),
llama.cpp with MTP reports 118.5 tok/s. Three and a half times the bandwidth for 1.7x the throughput means those
engines turn bandwidth into tokens at about half the rate this one does.

What those engines have that this one does not: **batched decode** (the oMLX session reports 1x20.9, 2x33.8,
4x46.3 tok/s aggregate) and a GUI. This tree serves one slot, one request at a time.

## What changed from upstream

| Change | File | Effect |
|---|---|---|
| `NI_KV_I8=1` no longer crashes on a multi-chunk prompt: the Qwen4 sparse-attention kernels read rows through `kv_int8.h` instead of assuming 256 halves | `src/kernels/qwen4.metal` | correctness only; int8 KV is **not** faster (decode −4.9%) and stays opt-in. Sent upstream as [PR #1504](https://github.com/nace-ai/kapitsa/pull/1504) |
| Default MTP draft depth 2 → 1 | `src/model/qwen4_exp.h` | +11.8% decode at short context, +10% at 51K, byte-identical output |
| `tuning/`: harness, quality gate, results | `tuning/` | not part of the binary |

### What was tried and rejected

Every one of these was measured, not assumed:

- **ANE for the projections** — Qwen4's dense projections run on the Neural Engine at 1.20% error and answer
  correctly, but the ANE finishes all 40 layers in 117–121 ms, 10% of a 37.6 s prefill, and the M5's GPU matrix
  units do the same GEMMs at the same speed. No end-to-end gain.
- **Dispatch fusion** — three candidates (fold `moe_combine` into the next gated residual, split `hc_pre` back
  out, retile the `o_proj` GEMV). All bitwise identical, all zero gain. The reverse experiment is the proof:
  **81 extra dispatches per token cost nothing**.
- **int8 KV as the default** — correct after the fix, but 4.9% slower to decode at 30K and 19% slower at 96K, and
  the memory it frees is spent by the planner on larger prefill chunks. Halving the cache does not pay even where
  attention reads dominate, because the dequantisation costs more than the bytes save.
- **Rewriting the 4-bit dequant** — the inner loop is mask, int-to-float, fma per weight; removing one of the three
  made the kernel *slower* (24.1-24.9 ms/cycle against 22.8), so operation counts do not predict its time and a
  rewrite would be a guess. What the gap needs first is Metal counter samples, not code.
- **Retiling the row GEMVs** — 2, 4 and 8 output rows per threadgroup all measured, 4 is the optimum (2 rows is 4%
  worse, 8 within noise). The block height is not what holds `qmvs_multi` back.
- **Pinning the prefill chunk** — no effect on fp16: 1024, 1536 and 2048 all land inside the round-to-round drift,
  because the expert tiles are 32 rows and a 1024-row chunk fills exactly one. 2048 only helped with int8 KV.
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
its timings to the terminal and stops on Ctrl-C.

Before starting it measures available memory (free + inactive + speculative pages) and **refuses to run below
21 GB**, warning below 24 GB. The weights and the 150k KV cache want about 24.4 GB, and starting short of that
does not fail cleanly: macOS swaps, unpins the weights, decode falls to 22–28 tok/s and the whole machine gets
sluggish. It also refuses to start a second copy, which would need another 24 GB, and notes swap already in use.

Under the hood it is:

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

## Questions

**Can a 32 GB MacBook Air M5 run Qwen4-35B-A3B?**
Yes. The weights are 20.5 GB resident and a 150k KV cache takes 3.9 GB, so a run needs about 24.4 GB of the 32 GB.
The 12.8 GB Engram table is mapped from the SSD and read row by row, not held in memory. `run-m5air.sh` refuses to
start below 45% free memory rather than let macOS swap and unpin the weights.

**How fast is it on that machine?**
69.7 tok/s at 302 tokens of context, 59.2 at 51K, 46.6 at 96K — 600-token outputs, temperature 0, on a cool
chassis. Decode reads 2.5 GB per cycle, so it is bandwidth-bound at about 107 GB/s, or 70% of this Mac's 153 GB/s.

**How long until the first token on a long prompt?**
A 51,488-token prompt takes 65.5 s of prefill (786 tok/s); 95,888 tokens takes 132.1 s (726 tok/s). A first turn of
60,835 tokens has taken 109.9 s. The second turn of the same conversation reuses 60,831 of those tokens and takes
0.168 s — the prefix cache is the number that decides how the engine feels in use.

**How does it compare with oMLX or llama.cpp on the same Mac?**
On an M5 with a 10-core GPU and 32 GB: oMLX 20.9 tok/s at 1K context, llama.cpp 31.0 tok/s with a 3-bit quant, this
tree 69.7 at 302 tokens. Those are single community uploads with different prompts and quantisation classes — see
[How this compares](#how-this-compares) for what that does and does not mean.

**Does it need the network, or send anything anywhere?**
No. `run-m5air.sh` serves on 127.0.0.1 only, there is no telemetry, and the model is loaded from a local folder.
`--local` is set for exactly that reason.

**Can it take images?**
Yes — Qwen4-35B-A3B ships a Qwen3.5 ViT, loaded on the first image and about 0.90 GB extra. Text-only runs never
allocate it.

**Why does decode slow down after a while?**
Two reasons, both physical. A fanless M5 loses roughly 30% of its sustained clock after about 55 seconds at full
load, so long outputs settle at 36–40 tok/s. And if macOS unpins the 20.5 GB under memory pressure, every token
re-reads weight pages from the SSD and decode drops to 22–28 tok/s; restarting the server re-wires them in 3.6 s.

**Is the output the same as upstream Kapitsa?**
Yes, bit for bit. Both changes in this tree — MTP draft depth 1, and the fused gate/up kernel — were verified with
`tuning/quality.py` against upstream output: `max|dlogit| = 0` on a single chunk, at the chunk seam, and at 9K of
context.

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
