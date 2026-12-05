# Qwen4-35B-A3B on an M5 Air

A measurement record for `Qwen4-35B-A3B-MLX-4bit` (35B total, 3B active, 256 routed experts, top 8, a 20B Engram
table) on a MacBook Air with the 10-core M5 GPU, 32 GB of unified memory and no fan. Kapitsa 0.2.43, built from
source. Every number below comes from this machine and says how it was taken; nothing here is an estimate.

The point of the exercise is to know which knobs are worth turning. The short answer: almost none of them are. Decode
runs at 86% of the memory bandwidth the chip has, and the only thing that moves it is reading fewer bytes.

## 0. Budget and layout

| | |
|---|---|
| GPU budget | 25.7 GB (recommended working set 26.8 GB) |
| weights resident | 20.5 GB (routed experts 18.57 GB, dense 1.39 GB, MTP head) |
| Engram (PLE) table | 12.8 GB, memory-mapped from the SSD, rows read per token |
| KV, fp16 | 26 KB/token |
| KV, int8 | 16 KB/token |

At `--context 150k` the plan allocates 21.37 GB and leaves 4.36 GB of KV room = 162,852 tokens (fp16).

## 1. What the launcher pins, and why

`tuning/qwen4-tuned.sh` is the foreground launcher (Ctrl-C stops the server). Its flags are the conclusions of the
sections below:

| flag | value | reason |
|---|---|---|
| `--idle-unload` | `0` | the default `auto` releases the 20.5 GB of weights after ten idle minutes under memory pressure; the next request reads them again and rebuilds 97 pipelines. The logs of a day of use had 2 unloads and 11 reloads. This is the only change that is reproducibly worth it. |
| `--slots` | `1` | each slot holds its own KV; on 32 GB a second slot buys no throughput |
| `--context` | `150k` | the user's setting; 3.9 GB of fp16 KV |
| `--mem-budget` | not set | raising it to 29 GB makes the planner pick 4224-row chunks: 95K prefill 142.0 s -> 158.1 s |
| `--prefill-chunk` | not set | see section 3: the best chunk depends on the KV layout, and on the default (fp16) one the planner's choice is also the fastest |
| `NI_KV_I8` | not set | fixed, but decode is 4.9% slower and the room it frees goes to bigger chunks (section 4) |
| `NI_ANE_PROJ` | not set | works, answers correctly, no speed (section 5) |

## 2. Decode: the time goes to bytes, not to dispatch

`ni_run`, 600-token outputs, cold chip (45 s idle before each run), fp16 KV:

| context | decode |
|---|---|
| 289 tokens | 66.6 tok/s |
| 51K tokens | 51.4 tok/s |
| 96K tokens | 35.1 tok/s |

Long outputs (more than 1,500 tokens) fall to 36-40 tok/s whatever the context: this chassis is fanless and loses
about 30% after 55 s at full load. Software cannot fix that.

One decode step reads, counted from the safetensors headers (`data_offsets`, not estimated):

| | whole model | read per token |
|---|---|---|
| routed experts | 18.572 GB | 0.580 GB (8 of 256) |
| dense (attn, GDN, hyper-connections, shared expert, lm_head) | 1.394 GB | 1.394 GB (all of it) |
| Engram (PLE) table | 12.800 GB | only its rows |
| **total** | | **1.974 GB** |

66.6 tok/s x 1.974 GB = **131 GB/s, 86% of the M5 Air's 153 GB/s**. A 4-bit GEMV that reads packed weights,
dequantises and writes back tops out around 90%, so the whole decode path has about 5% left in it.

`NI_PROFILE=1`, 19 decode steps, isolated dispatch times and the bandwidth each one implies:

| kernel | ms/step | calls | per call | bytes | bandwidth |
|---|---|---|---|---|---|
| `moe_gate_up3_r2` (8 experts, gate+up) | 3.43 | 40 | 85.8 us | 10.6 MB | 123 GB/s |
| `moe_down2` (8 experts, down) | 1.85 | 40 | 46.2 us | 5.3 MB | 115 GB/s |
| `qmv2_b4_g64_r4` (lm_head) | 2.14 | 1 | 2.03 ms | 286 MB | 141 GB/s |
| `qmvf_b8_t1_r4` (shared expert) | 0.61 | 41 | 14.8 us | 2.2 MB | 150 GB/s |
| `hc_down_sk3_n2_b4` + `hc_up_mix3_c2_b4` | 2.71 | 162 | 16.9 us | - | - |

The routed experts are 40% of the bytes and 23% of the time; the dense weights are the larger half of the traffic.
This is a bandwidth-bound step from end to end, not one slow kernel.

## 3. Prefill: the chunk size

Prefill is compute-bound here, so the chunk size matters more than it does on a wide GPU. A 78,227-token prompt,
`kapitsa serve` `prefill_ms`, one build, 45 s of cooldown between runs:

| chunk rows | fp16 KV | int8 KV |
|---|---|---|
| 1024 | **108.9 s** | 137.5 s |
| 2048 | 119.5 s (context capped at 142,439) | **105.9 s** |
| 2112 | - | 108.5 s |
| 4096 | - | 118.5 s |
| 4224 | - | 127.4 s |

Two readings matter:

- On the default fp16 layout the planner's own choice (1024 rows, because 2048-row buffers would not leave a full
  153,600-token conversation in the budget) is also the fastest. Pinning 2048 costs 10% and 11,000 tokens of
  context.
- With int8 KV the planner spends the freed memory on 4224-row chunks, which is 20% slower than 2048. Raising
  `--mem-budget` above the default lands on the same 4224.

So the chunk is not a free win: it trades the context its buffers need against the speed it gives. The best
combination measured here is int8 KV with `--prefill-chunk 2048` pinned (105.9 s), 3% better than the default plan.

## 4. int8 KV

`NI_KV_I8=1` stores each row as 272 bytes (`[256 int8][f32 scale][pad]`) instead of 512. `Qwen4Exp` allocated its
caches through `kv_row_bytes()` and honoured the flag, but the two sparse-attention kernels in `kernels/qwen4.metal`
still indexed rows as 256 halves. Every row read landed 240 bytes past the one it meant, so any prompt that ran two
or more prefill chunks produced NaN logits, the sampler's candidates were all -INFINITY, the draw returned the
`0xffffffff` sentinel as token -1, and the n-gram gather aborted:

```
fatal: n-gram row -4926406 out of range      (ngram.cpp:282)
```

The fix is in `kv_int8.h`'s accessors (`KVQ_ROW`, `kvq_load4`), the way `attn.metal` and `qattn_t.metal` already
read the cache; the fp16 path is unchanged. With it, int8 KV answers the same prompts correctly.

It is not faster: three alternating runs at 30K context give fp16 53.1 tok/s and int8 50.5 (median, -4.9%, intervals
overlap). At these lengths a step is bound by the expert weights, so halving the cache only pays the dequantisation.
What the smaller rows buy is room, and by default the planner spends it on bigger prefill chunks (section 3), which
is why `NI_KV_I8` stays off in the launcher.

## 5. Speculative depth: one draft, not two

`Qwen4Exp` overrode the base class's MoE default and drafted two tokens per cycle. A verify of R rows routes each
row to its own 8 of 256 experts, so the weights a cycle reads are the union over its rows: depth 2 verifies three
rows against depth 1's two. On a step that already runs at 86% of this Mac's bandwidth, that union costs more than
the extra accepted token returns.

Measured at temperature 0 on this pack, prose prompts, 400 tokens:

| Context | Depth 2 | Depth 1 | Output |
|---|---:|---:|---|
| ~3K | 65.0 tok/s | **72.7 tok/s** (+11.8%) | byte-identical |
| 51K | 47.6 tok/s | **49.4 tok/s** | byte-identical |

Depth 3 and 4 are slower still (53.3 and 34.4 tok/s) and stop reproducing the same text, so they are not options.
The base class already defaults MoE to 1 for this reason (`qwen35.h`); this backend predates that note. The gain is
smaller at 51K because the attention reads grow with the context and dilute the expert saving.

`tuning/spec-ab.py` reproduces the table. It starts a server per depth and compares the returned text, not only the
logits, because a depth that changes the output is not a speedup.

## 6. The Neural Engine on the projections

Worth trying because Qwen4's dense projections (qkv, z, q, k, v) are 1.20B parameters across the model, more than
the 1.01B of experts a token activates. `NI_ANE_PROJ=1` builds two ANE lanes for a MoE model, puts `qkv + z` of the
linear layers and `q/k/v` of the attention layers on them, and leaves the sparse indexer on the GPU in the same
command buffer.

It works: 12,288 rows, three functions, 170.3 MB of Metal, a load-time check at 1.20% error against a 5% gate, and
both paths answer 17 x 23 = 391.

It does not help. A 30,900-token prompt (997-row chunks): GPU projections 37,020 / 37,228 ms, ANE projections
36,950 / 37,613 ms (+0.7%, inside the noise). `NI_ANE_STATS=1` says why: the ANE runs all 40 layers' projections in
117-121 ms per chunk, 3.7 s of a 37.6 s prefill, 10%. The other 90% is the expert gather, and the M5's GPU matrix
units run these GEMMs at the same speed as the ANE.

## 7. Dispatch fusion: three negative results

`tuning/quality.py` is the gate every one of these had to pass first. The engine is deterministic (two runs of the
same configuration give bitwise identical logits), so the gate can ask for exact equality rather than "looks fine":
same argmax, same top-10 set, `max|dlogit| <= 1e-3`, and the same 64 greedy token ids. Three cases cover one chunk
(300 tokens), a chunk seam (3,000) and several chunks (9,000).

| candidate | mechanism | quality | speed |
|---|---|---|---|
| `NI_HC_PRECOMB=1` | fold `moe_combine` into the next layer's gated residual, 40 fewer dispatches per chunk | bitwise equal (0) | 20K prefill 26.79 s vs 26.56 s |
| `NI_HC_FOLD=0` | the reverse experiment: `hc_pre` as its own dispatch, **81 more dispatches per token** | 4.3e-06 (fp32 reassociation) | 55.4 vs 55.1 tok/s |
| `NI_QMV_TILE=r4s4` | `o_proj`'s GEMV at 4 rows x 4 simdgroups instead of 2 x 8 | bitwise equal (0) | 33-35 tok/s, no change |

The second one settles the question: 81 extra dispatches per token cost nothing, so fusing 162 into 81 cannot save
anything either. The third corrects an earlier misreading: in isolation `qmv2_b4_g64_r2` reaches only 55% of peak
bandwidth, which looks like a 40% opportunity, but at the LM head's tile it is bitwise identical and exactly as
fast. **An isolated `NI_PROFILE` time is not a tuning signal; only A/B in the real pipeline is.**

The one lever left is reading fewer bytes: the hyper-connection down/up pair (81 of them, 8-bit g64, 340 MB) and the
shared expert (8-bit g64, 91 MB) would drop to 176 MB and 48 MB at 4 bits, 207 MB per token or -10.5%, about +12% in
theory (65 -> 73 tok/s). Both sit on the residual trunk, so this trades quality for speed; it is not done here.

## 8. Reproducing

```bash
# the launcher (foreground; Ctrl-C stops it)
./tuning/qwen4-tuned.sh

# one measurement: fresh server, salted prompt (defeats the prefix cache), 45 s of cooldown
python3 tuning/bench.py --label base --ctx-chars 380000 --out-tokens 1 --cooldown 45
python3 tuning/bench.py --label chunk2048 --ctx-chars 380000 --out-tokens 1 --cooldown 45 \
        --serve-arg=--prefill-chunk --serve-arg=2048

# quality gate: store a baseline on a known-good build, then check any change against it
./tuning/quality.py --baseline
./tuning/quality.py --env NI_HC_PRECOMB=1 --speed

# the int8 KV defect, before and after the fix
./tuning/repro-int8kv.sh
./tuning/ab-kv.sh
```

`bench.py` starts one server per case and kills it afterwards, so cases share no prefix cache, no thermal history and
no memory plan. Prompts carry a random salt for the same reason: without it a repeated prompt is served from the SSD
prefix cache and prefill looks impossibly fast.

---

# Round five: where a prefill goes, and what the cache is worth (2026-12-05)

## 9. The chunk size is not the lever, and the reason is 32

An earlier round concluded that pinning 2048 rows was worth 17% of prefill. That was measured with int8 KV and it
does not survive on the default fp16 configuration. The mechanism is in the kernel selection, not in the chunking:
the routed experts' prefill GEMMs land on `qrm_gu` / `qrm_dn`, whose tiles are 32 rows (`NI_MOE_QMR: MoE prefill
expert GEMMs qrm_gu/qrm_dn, 32-row tiles` in the startup log). A chunk of T rows hands each of 256 experts
T * 8 / 256 = T / 32 rows, so a 1024-row chunk fills exactly one 32-row tile per expert: no padding, nothing for a
bigger chunk to recover. The 64-row tile that motivated the old advice belongs to the `qmtm_*` path, which this
model does not take.

Measured at 51.5K tokens, two interleaved rounds, 40 s of cooldown, one server per case:

| Chunk | Round 1 | Round 2 |
|---|---:|---:|
| auto (1024) | 63.2 s | 67.8 s |
| 1536 | 63.9 s | 67.1 s |
| 2048 | 65.1 s | 71.0 s |

The spread between configurations is smaller than the drift between rounds, so the honest reading is that they are
identical. Nothing is pinned in the launcher.

## 10. Where a 20K prefill actually goes

`NI_PROFILE=1`, one chunk, 20,000 tokens, 605.7 tok/s:

| Kernel | Share |
|---|---:|
| `qmt_m128_n64` (dense GEMM on tensor_ops) | 25.6% |
| `attn_sparse_rows` | 17.2% |
| `qmtm_gu_m64_n64` + `qmtm_dn_m64_n64` (routed experts) | 19.3% |
| `attn_prefill11m` | 8.0% |
| `hc_pre_h` + `hc_mix_h` | 7.8% |
| `gdn_step_parr4_l16` + `gdn_prep_par` + `gdn_gnorm_sg` | 8.2% |
| `qsa_score` + `qsa_select` + `qsa_select_mask` | 5.1% |
| `moe_combine` | 2.1% |

Round four's caveat still applies: these are isolated-dispatch timings and they overstate the small kernels. The
useful part is the ordering — the routed experts are a fifth of a prefill, the dense GEMMs and attention are half,
and the glue is not where the time is. There is no single kernel at 3x its achievable rate to go after.

## 11. The prefix cache is worth 650x on the second turn

A 60,835-token first turn costs 109.9 s of prefill. The next turn of the same conversation sends 60,855 tokens,
60,831 of them already cached:

```
turn 1   prompt 60835 (cached     0)   in 109872 ms   120 tokens in 3085 ms (38.8 tok/s)
turn 2   prompt 60855 (cached 60831)   in    168 ms   120 tokens in 3667 ms (32.5 tok/s)
fresh    prompt 60839 (cached     0)   in 111495 ms   120 tokens in 2690 ms (36.2 tok/s)
```

0.17 s against 110 s, and the third case confirms the cache is what did it: a prompt of the same size with a
different first token pays the full price again.

Two things follow. First, a conversation should stay inside one server process. Second, `--disk-cache` (auto by
default, 12 GB on this machine in `~/.cache/kapitsa/prefix-cache`) is what makes a restart cheap: the weights
re-wire in 3.6 s and the conversation's prefix is still on disk.

Note also the decode rate in those lines: 32-39 tok/s, not the 56.5 measured on a cold chassis at the same context.
110 s of prefill at full load is enough for a fanless M5 to lose a third of its clock. Every "long context is slow"
report in this repository is partly this.

## 12. The launcher now refuses to start short of memory

The weights (20.5 GB) plus the 150k KV cache (3.9 GB) want 24.4 GB. Starting below that does not fail cleanly:
macOS swaps, the weights lose their wired status, decode drops to 22-28 tok/s and the machine becomes sluggish.
`run-m5air.sh` now sums free + inactive + speculative pages and refuses below 21 GB, warns below 24 GB, refuses to
start a second copy (which would need another 24 GB) and notes swap already in use.

## 13. Correction: decode was never at 86% of bandwidth

Round four's headline number was wrong, and it was wrong in the direction that hid the remaining work. It took the
per-token weight total (1.974 GB), divided it by the token rate (66.6 tok/s) and called the result 131 GB/s, 86% of
this Mac's 153 GB/s. But a speculative step is a cycle that verifies two rows and emits 1.5-1.9 tokens, so the
dense weights are read once for two tokens, not once each. The per-cycle byte count is:

| | GB per cycle |
|---|---:|
| dense (attention + GDN, hc down/up, shared expert, LM head) | 1.394 |
| routed experts, union of the verified rows | 0.58 (1 row) / 1.12 (2 rows) |
| **total** | **1.97 / 2.51** |

At 23.5 ms per cycle that is 84 GB/s for one row and **107 GB/s for two, or 70% of peak** — not 86%. The depth-2
configuration round four measured (66.6 tok/s) works out to about 100 GB/s, 65%.

The per-kernel profile of the shipped default (`--spec 1`, 289 tokens, 26 steps, 23.744 ms/cycle) shows where the
missing 30% is:

| Kernel | ms/cycle | Share | Bytes | Achieved |
|---|---:|---:|---:|---:|
| `qmvs_multi` | 9.074 | 38.2% | ~0.77 GB | 85 GB/s (55%) |
| `moe_gate_up_rows_g64` | 4.977 | 21.0% | ~0.58 GB | 117 GB/s (76%) |
| `moe_down_rows_g64` | 2.681 | 11.3% | ~0.29 GB | 108 GB/s (71%) |
| `hc_down_sk3_n2_b4` | 2.158 | 9.1% | ~0.34 GB | 83 GB/s (54%) |
| `hc_up_mix4_c4_b4` | 1.938 | 8.2% | | |
| `qmv2_b4_g64_r4` (LM head) | 2.081 | 8.8% | 0.286 GB | 138 GB/s (90%) |

The pattern is the matrix width. The LM head has N = 248,320 and reaches 90%; the attention projections and the
hyper-connections have N in the low thousands and land at 54-55%, because two rows over a narrow matrix do not
produce enough threadgroups to fill ten GPU cores. Splitting K across threadgroups (and reducing) is the standard
answer and is the one substantial piece of work left in this tree.

That is the honest state: decode has roughly 25-30% of headroom at short context, the mechanism is understood, and
it is a kernel job rather than a knob.

---

# Round six: the config space is closed, and so is the profiler (2026-12-05)

Three more attempts, all negative. They are recorded because each one removes a hypothesis that looks reasonable
from the outside.

## 14. int8 KV loses at long context too

The case for int8 KV was that attention reads grow with context, so halving the row should pay more at 96K than at
3K. It does not. 95,888 tokens, 300 output tokens, one server per case, 60 s of cooldown between cases:

| Configuration | Prefill | Decode |
|---|---:|---:|
| fp16 KV, auto chunk | **132.1 s** | **56.9 tok/s** |
| int8 KV, auto chunk | 137.0 s | 45.8 |
| int8 KV, chunk 2048 | 143.3 s | 42.8 |
| fp16 KV, chunk 2048 | 149.7 s | 42.9 |

The cases ran in that order, so the chip heats through them and the decode column is confounded (the first and the
last are the same configuration and differ by 25%). The prefill column is not: int8 is 3.7% slower than fp16 with
the same planner, and pinning 2048 rows costs 13% at this length on fp16. Both readings agree with the 30K
measurement from round four — int8 KV buys capacity, never speed — so `NI_KV_I8` stays opt-in and nothing in the
launcher changes.

## 15. The 4-row block is the optimum, in both directions

Round four measured 8 rows per threadgroup as slightly worse. The opposite direction was untested, and it is the
one the profile suggests: if the small-N GEMVs are short of parallelism, thinner blocks should help.

| Rows per threadgroup | ms/cycle (three alternating rounds) |
|---|---:|
| 2 | 27.51, 24.64, 24.64 |
| **4 (the default)** | **32.74, 23.77, 23.72** |
| 8 | 23.55, 24.36, 23.66 |

(The 32.74 and 27.51 are cold first runs; the medians are 24.64 against 23.72.) Two rows is 4% worse, eight rows is
within noise of worse. The tiling is already at its optimum, so the 55% that `NI_PROFILE` reports for `qmvs_multi`
is not a tiling problem.

## 16. What that means: NI_PROFILE cannot attribute the missing 30%

The decode profile says `qmvs_multi` moves about 20 MB per call in 106 us, which is 190 GB/s — above this Mac's
153 GB/s peak. That is impossible, and it is the same trap round four fell into with `qmv2_b4_g64_r2`: an isolated
dispatch is timed with its own start and end, so small kernels look slow and the arithmetic that follows from those
timings does not hold.

What does hold is the end-to-end number: 2.5 GB per 23.5 ms cycle is 107 GB/s, 70% of peak. The 30% is real, but
attributing it needs GPU counters (Metal's `MTLCounterSampleBuffer`), not a per-dispatch wall clock. Until this tree
has that, any "kernel X is at 55%" claim in it should be read as a hypothesis, not a measurement.

What is left is therefore one job, not several: replace the 4-bit dequant in the row GEMVs with something that does
fewer ALU operations per weight — fp16 pairs, or a tensor_ops MMA path with dequantised tiles in shared memory —
and verify it against `tuning/quality.py` before believing it.

---

# Round seven: fusing gate and up (the one that worked, small)

`moe_gu_rows_impl` called `qmv2_rows` twice, once for the routed experts' gate matrix and once for up. Both read the
same x and both rebuild the same `xv` (x pre-scaled by 4^-j so the masked codes need no shift) and the same `xsum`
before the weight loop. `qmv2_rows2` builds them once and walks both matrices in the same pass. Per row the
operations are the same ones in the same order, so the output is bitwise what the two calls wrote — `quality.py`
confirms `max|dlogit| = 0` on all three cases.

Six alternating rounds, 289 tokens, `--spec 1`, ms per cycle:

| | r1 | r2 | r3 | r4 | r5 | r6 | median |
|---|---:|---:|---:|---:|---:|---:|---:|
| two passes | 22.95 | 23.11 | 22.99 | 23.90 | 23.02 | 23.02 | 23.02 |
| fused | 22.90 | 22.83 | 22.81 | 22.84 | 22.83 | 22.86 | **22.83** |

0.85% — every fused sample but the first is below every unfused sample but one. End-to-end, single samples on the
new build: 69.7 tok/s at 302 tokens and 59.2 at 51K, against 67.5 and 56.5 measured before the change (those are
single samples with a hot chip each; the controlled number is the 0.85% above).

## 17. Why the dequant rewrite is not justified by evidence

The plan was to cut the three operations per weight (mask, int-to-float, fma) to two by changing the accumulation
scheme. A diagnostic run measured that: with the mask removed from the inner loop — strictly fewer operations —
the fused kernel got **slower**, 24.1-24.9 ms per cycle against 22.8. The codegen changes with the expression, so
counting operations does not predict this kernel's time.

That leaves the 30% gap unattributed, and the honest position is that a rewrite would be a guess with a precision
risk attached (fp16 accumulation would have to pass `max|dlogit| <= 1e-3`, which is tight for a 4096-term dot
product). The next step is measurement, not code: Metal counter samples to say which unit is busy, then a rewrite
aimed at whatever that says.

---

# Round eight: attributing the cycle without isolated dispatches

`NI_PROFILE` cannot attribute (round six, section 16): it gives every dispatch its own command buffer, so the
small ones look slow and the numbers imply bandwidth the chip does not have. `NI_DUP=<kernel>` does not have that
problem — it runs each dispatch of the named kernel twice inside the normal pipeline, so the difference against a
plain run is that kernel's cost in context. Two runs each, 289 tokens, `--spec 1`, ms per cycle:

| Run | r1 | r2 | Δ |
|---|---:|---:|---:|
| baseline | 22.89 | 22.79 | — |
| + `moe_gate_up_rows_g64` | 27.30 | 27.35 | **4.5** |
| + `moe_down_rows_g64` | 24.67 | 24.63 | **1.9** |
| + `qmvs_multi` | 30.59 | 30.82 | **7.9** |

So 62% of a decode cycle is three kernels:

| Kernel | ms/cycle | Share |
|---|---:|---:|
| `qmvs_multi` (attention and GDN projections, 4 matrices per call) | 7.9 | 35% |
| `moe_gate_up_rows_g64` (fused gate+up) | 4.5 | 20% |
| `moe_down_rows_g64` | 1.9 | 8% |
| everything else (hyper-connections, GDN scan, attention, LM head, sampling) | 8.5 | 37% |

The dense projections are the largest and the least efficient: about 0.77 GB per cycle over 7.9 ms is 97 GB/s,
against 129 GB/s for the expert gate/up kernel, which has the same K, the same 4-bit dequant and the same 16 KB of
weights per threadgroup. That is the one number in this file that points somewhere.

## 18. Staging x in threadgroup memory: tried, worse

The difference between the two kernels is where x comes from. `moe_gu_rows_impl` copies the row into threadgroup
memory once and both simdgroups read it there; `qmvs_row` has each simdgroup pull x from device memory as it walks
K, so a threadgroup reads x twice. Staging it for `qmvs_multi` was the obvious next move — `qmvs_multi_stage`, same
arithmetic, one copy per threadgroup, one barrier.

| Run | r1 | r2 | r3 |
|---|---:|---:|---:|
| `qmvs_multi` | 24.30 | 22.85 | 22.84 |
| `qmvs_multi_stage` | 26.92 | 25.27 | 25.24 |

10% worse. The barrier serialises the two simdgroups that were previously overlapping, and 16 KB of threadgroup
memory per threadgroup costs occupancy. The cached re-read of x was already cheaper than the staging.

Together with the tiling results in section 15 (2 rows and 8 rows both worse than 4), that is three structural
changes to this kernel that all lose. The remaining difference between 97 and 129 GB/s is not something this
codebase can guess its way out of: it needs Metal counter samples to say whether the dense path is waiting on
memory, on issue, or on the dequantisation itself.

---

# Round nine: the kernel in isolation is 2x slower than it needs to be, and that does not help

The in-context numbers (section 18) leave one question: is `qmvs_multi` slow because of what it does, or because of
what runs beside it? `tools/bench_qmvs.cpp` answers it by running the kernel on synthetic data of the same shapes,
60 dispatches back to back, with nothing else in flight.

| Shape | Rows (R) | Threads/tg | ms/dispatch | Weights/s |
|---|---:|---:|---:|---:|
| 8192 x 4096 (q_proj) | 2 | 64 | 0.260 | 64.5 GB/s |
| 8192 x 4096 (q_proj) | 2 | **128** | **0.128** | **131.4 GB/s** |
| 8192 x 4096 (q_proj) | 2 | 256 | 0.245 | 68.5 GB/s |
| 8192 x 4096 (q_proj) | 1 | 64 | 0.134 | 125.2 GB/s |
| 2048 x 8192 (o_proj) | 2 | 64 | 0.064 | 131.1 GB/s |

Two things fall out. The cost scales with the number of threadgroups, not with the bytes: the same work in 1024
threadgroups takes 0.134 ms and in 2048 takes 0.260, and four simdgroups a threadgroup halves it again. And the
threadgroup is the unit of that cost, not the work inside it — a threadgroup carries 16 KB either way.

So the dense projections looked like a 2x win waiting to happen, and the fix was one number: dispatch 128 threads
and halve the threadgroup count.

| Run | tg 64 | tg 128 |
|---|---:|---:|
| r1 | 22.76 | 23.69 |
| r2 | 22.78 | 23.51 |
| r3 | 22.84 | 24.38 |

4% worse in the real cycle. The isolated benchmark and the pipeline disagree, and the pipeline is the one that
matters: 64-thread threadgroups are small enough that many are resident at once, so a threadgroup whose weights are
still in flight is covered by others. In isolation there is nothing to cover it with, so the turnover shows up; in
the cycle it is already hidden, and doubling the work per threadgroup only costs occupancy.

That is the third lesson of this kind in this file. `NI_PROFILE` overstated small kernels (rounds four and six);
this overstated a real inefficiency the other way, by measuring a kernel with no neighbours. Neither is a
substitute for the cycle itself, and the only instrument that has not lied so far is `NI_DUP`'s difference against
a plain run.

## 19. Where that leaves the 30%

Five structural changes to the dense projections have now been measured in the cycle: 2 and 8 output rows per
threadgroup (worse), x staged in threadgroup memory (10% worse), the pair kernel for a 2-row verify (2% worse), and
128 threads per threadgroup (4% worse). Each of them helps or looks like it should help in isolation. None of them
survives the pipeline.

The conclusion this file can defend: at ~70% of peak, the remaining 30% is not in any single kernel's code. It is in
how the kernels are scheduled against each other — which is what the engine's Tape / `play_pair` machinery already
does for prefill (two dependent chains side by side, a latency-bound step waiting under a GEMM step). Decode runs
one chain, so nothing overlaps it. Making the two verify rows into two chains is the one idea here that has not been
tried, and it is a scheduling change, not a kernel one.

---

# Round ten: two doors that were already closed

## 20. Two chains for the two verify rows: not available

The suggestion at the end of round nine was to run the verify's two token rows as two chains, the way prefill runs
two through `play_pair` and hides a latency-bound step under a GEMM step. Reading the encoding, the rows are
already parallel: `qmvs_multi` is dispatched with grid (R, tg) and the expert kernels with (row tiles, slots, R), so
both rows are in the same dispatch and the GPU is free to interleave their threadgroups. Two chains would encode
the same work as two dispatches, and `NI_DUP` already says what an extra dispatch costs: its full time.

`play_pair` works in prefill because there is a *next chunk* to put beside the current one. Decode has one chunk. The
mechanism has nothing to pair.

## 21. The tensor_ops expert path is already on

`moe_qtm()` defaults to `qmt_on()`, `qmt_on()` requires `matrix_units()` and macOS 26, and this Mac's startup log
carries `NI_QMT: dense prefill GEMMs on tensor_ops`. So the 64-row tensor_ops tile — the one that was accepted as a
quality trade upstream for 1.25x prefill — has been in use in every number in this file. Setting `NI_MOE_QTM=1`
changes nothing, which is why `quality.py` reports `max|dlogit| = 0` with it: both runs take the same path. There is
no 25% sitting behind that flag.

## 22. Where the search stands after ten rounds

Measured, in the cycle, all negative: 2 and 8 rows per threadgroup, x staged in threadgroup memory, the pair kernel
for a 2-row verify, 128 threads per threadgroup, int8 KV at 3K and at 96K, prefill chunk sizes from 1024 to 4096,
ANE projections, dispatch fusion. Measured, positive: one MTP draft instead of two (+11.8% at short context,
byte-identical), the gate/up fusion (+0.85%, byte-identical), and `--idle-unload 0` for the reload stall.

The engine runs at 70% of this Mac's bandwidth in a decode cycle and at 786 tok/s of prefill at 51K, with the
tensor_ops tile already in use. What is left is either a quality trade (4-bit for the 8-bit hyper-connections and
shared expert, about 10% of the bytes) or a scheduling problem that needs counter samples to state precisely. Both
are decisions for the owner of the machine, not something to slip into a commit.

---

# Round eleven: this GPU cannot timestamp a dispatch

The plan for the remaining 30% was Metal counter samples: timestamp every dispatch inside the command buffer it
really runs in, so the numbers are in-pipeline and can say whether the dense projections are waiting on memory or
on issue. The implementation is small — a `MTLCounterSampleBuffer`, a sample before each `dispatchThreadgroups`, a
resolve pass at commit, and a completed handler that scales the deltas to the command buffer's own GPU duration (so
the unit of the timestamp counter never enters the arithmetic).

It cannot run here. `[device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]` is **false** on this
M5 Air. The device reports exactly one supported sampling point, `MTLCounterSamplingPointAtStageBoundary`, and one
counter set, `timestamp`. A stage boundary is between passes: a compute pass is one encoder, and a decode cycle is
one encoder, so the finest resolution available is the whole cycle — which `Encoder::gpu_ms()` already reports.

That is the third instrument to fail on this problem, and the most fundamental: per-dispatch GPU timestamps do not
exist on this hardware. It also explains why the engine measures the way it does — `NI_PROFILE` puts each dispatch
in its own command buffer because there is no way to sample inside one, and `NI_DUP` differences against a plain
run because that is the only in-pipeline measurement the API leaves.

The code was written, compiled and removed again; nothing in the tree changed. What remains for the 30% is the
quality trade in section 22, or accepting the current 70%.

---

# Round twelve: the rest of the cycle, and two corrections

Section 19 attributed 62% of a decode cycle to three kernels. The other 38% is now measured the same way (`NI_DUP`,
289 tokens, `--spec 1`, base 22.75 ms/cycle, two rounds where a number mattered):

| Kernel | ms/cycle | Share |
|---|---:|---:|
| `qmvs_multi` (attention and GDN projections) | 7.9 | 35% |
| `moe_gate_up_rows_g64` (fused gate+up) | 4.5 | 20% |
| `hc_down_sk3_n2_b4` | 1.90 | 8% |
| `moe_down_rows_g64` | 1.90 | 8% |
| `hc_up_mix4_c4_b4` | 1.74 | 8% |
| `gdn_step_verify_sg` | 0.68 | 3% |
| `qmvr_multi_t2` | 0.31 | 1.4% |
| `attn_rows_partial` | 0.18 | 0.8% |
| `moe_topk256_rows` | 0.10 | 0.5% |
| `moe_combine` | 0.04 | 0.2% |
| `qmv2_b4_g64_r4` (LM head) | 0.04 | — (see below) |
| not individually measured (attention prep, sampling, embeddings, GDN prep, …) | ~4.3 | 19% |

## 23. Correction: `hc_act_h` does not run in a decode step

The plan after round twelve's table was to fold `hc_act_h` into the down projection's epilogue and take 0.70 ms off
the cycle. That number came from `NI_DUP=hc_act_h`, and it is wrong: the kernel is in the *prefill* path
(`enc_gr_prefill`). In a decode step the activation is already inside `hc_up_mix4_c4_b4` — the isolated profile's
decode table has no `hc_act` row at all, and `NI_DUP` was picking up the prompt's prefill dispatches, which run
before the timed loop.

The error was reading a prefill profile table and a decode profile table as if they were the same list. They are
printed back to back by `NI_PROFILE` and only the header distinguishes them.

## 24. Correction: `NI_DUP` undercounts kernels that overlap

Duplicating the LM head costs 0.04 ms. The LM head reads 286 MB per cycle, and the isolated profile times it at
2.08 ms, so 0.04 cannot be its cost: the second copy runs underneath other work. `NI_DUP` measures the *marginal*
cost of a dispatch in the pipeline, which is what a removal would save — but it is not the kernel's occupancy, and
for anything that overlaps a neighbour the two differ by a lot.

So the table above is a lower bound on the LM head and on anything else that hides under a neighbour, and the
"62%" of section 19 is a floor rather than a total.

## 25. What this closes

Small-kernel fusion was the last idea with a mechanism behind it. With the corrected numbers it is worth this:

| Candidate | ms/cycle | Mergeable? |
|---|---:|---|
| `qmvr_multi_t2` (router GEMV) | 0.31 | with the top-k that follows it |
| `attn_rows_partial` + reduce | 0.18 | internally |
| `moe_topk256_rows` | 0.10 | into the router |
| `moe_combine` | 0.04 | measured at zero gain in round seven |
| `hc_down` + `hc_up` | 3.64 | **no** — up reads down's output |

0.6 ms of candidates, and merging only removes the dispatch (a few microseconds each), not the work. That is about
1-2% for several new kernel variants, which is the opposite of what this tree is for.

The 3.6 ms of hyper-connections is 162 dispatches of 25 us over 1 MB matrices: latency-bound by shape, not by code.
With no dispatch-level counter sampling on this GPU (section 21), there is no instrument left that can say what to
change inside them.
