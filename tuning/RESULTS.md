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
