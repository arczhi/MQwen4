// Steady-state bandwidth of qmvs_multi on synthetic data: the kernel and shapes a decode step uses, with nothing else
// in flight. It answers one question the in-context numbers cannot: is the ~97 GB/s the dense projections reach in a
// decode cycle the kernel itself, or its neighbours evicting each other's cache lines?
//
//   bench_qmvs [N] [K] [iters] [R]
//
// N and K default to q_proj's 8192 x 4096; R to 2, the rows a depth-1 verify carries.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "metal/gpu.h"

using ni::Buffer;
using ni::Encoder;
using ni::Gpu;
using ni::Pipeline;

namespace {

struct QmvtParams {
  uint32_t K, R, nseg, x_ld;
  uint32_t N[4];
  uint32_t tg_begin[5];
  uint32_t bits[4];
  uint32_t y_ld[4];
  uint32_t add[4];
};

}  // namespace

// A kernel that only reads: same access pattern as a GEMV over the weights, none of the dequantisation. It answers
// whether the 107 GB/s a decode cycle reaches is the machine's practical limit for streaming a 20 GB weight set, or
// whether the kernels are leaving bandwidth on the table.
static const char* kStream = R"(
#include <metal_stdlib>
using namespace metal;
kernel void bench_stream(const device uint4* w [[buffer(0)]], device float* out [[buffer(1)]],
                         constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const uint4 v = w[gid];
  if ((v.x ^ v.y ^ v.z ^ v.w) == 0xdeadbeefu) out[0] = 1.0f;  // keeps the read alive
}
// The same read with LP independent loads in flight per thread: does a small transfer reach peak when each thread
// has more memory-level parallelism, or is the block size itself the limit?
template <int LP>
kernel void bench_stream_lp(const device uint4* w [[buffer(0)]], device float* out [[buffer(1)]],
                            constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint base = gid * LP;
  if (base >= n) return;
  uint acc = 0;
  uint4 v[LP];
  for (int i = 0; i < LP; ++i) v[i] = w[min(base + uint(i), n - 1u)];
  for (int i = 0; i < LP; ++i) acc ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  if (acc == 0xdeadbeefu) out[0] = 1.0f;
}
template [[host_name("bench_stream_lp2")]] kernel void bench_stream_lp<2>(const device uint4*, device float*,
                                                                          constant uint&, uint);
template [[host_name("bench_stream_lp4")]] kernel void bench_stream_lp<4>(const device uint4*, device float*,
                                                                          constant uint&, uint);
template [[host_name("bench_stream_lp8")]] kernel void bench_stream_lp<8>(const device uint4*, device float*,
                                                                          constant uint&, uint);
)";

static int stream_main(int iters) {
  fprintf(stderr, "stream source: %zu bytes\n", strlen(kStream));
  Gpu& g = Gpu::get();
  g.compile_extra("bench_stream", kStream);  // a library of its own, so the engine's source is untouched
  Pipeline pipe = g.pipeline("bench_stream");
  struct Case { const char* name; size_t bytes; };
  const Case cases[] = {{"0.5 MB", size_t(1) * 512 * 1024},
                        {"1 MB", size_t(1) * 1024 * 1024},
                        {"1.5 MB", size_t(3) * 512 * 1024},
                        {"3 MB", size_t(3) * 1024 * 1024},
                        {"4 MB", size_t(4) * 1024 * 1024},
                        {"8 MB", size_t(8) * 1024 * 1024},
                        {"16 MB", size_t(16) * 1024 * 1024},
                        {"32 MB", size_t(32) * 1024 * 1024},
                        {"64 MB", size_t(64) * 1024 * 1024},
                        {"256 MB", size_t(256) * 1024 * 1024}};
  Buffer out = g.alloc(256, "sink");
  printf("streaming read, no dequantisation\n");
  for (const Case& c : cases) {
    // Cold data: every pass reads a different slice, so the size under test is the DRAM footprint, not a cache
    // resident buffer re-read 60 times.
    const int slices = 40;
    const size_t total = c.bytes * slices;
    Buffer w = g.alloc(total, "stream_w", false);
    const uint32_t n = uint32_t(c.bytes / 16);
    printf("  %-8s", c.name);
    for (const char* kern : {"bench_stream", "bench_stream_lp2", "bench_stream_lp4"}) {
      const int lp = kern[strlen(kern) - 1] == '2' ? 2 : kern[strlen(kern) - 1] == '4' ? 4 : 1;
      Pipeline kp = g.pipeline(kern);
      const uint32_t threads_needed = uint32_t((n + lp - 1) / lp);
      auto enc2 = [&](int k) {
        auto e = g.begin();
        e->use(kp);
        for (int i = 0; i < k; ++i) {
          e->buf(0, w, size_t(i % slices) * c.bytes);
          e->buf(1, out);
          e->val(2, n);
          e->dispatch((threads_needed + 255) / 256, 1, 1, 256);
        }
        e->commit_and_wait();
        return e->gpu_ms();
      };
      enc2(2);
      const double ms2 = enc2(iters);
      printf("  lp=%d %6.1f GB/s", lp, double(c.bytes) / (ms2 / iters * 1e6));
    }
    printf("\n");
    g.release(w);
  }
  g.release(out);
  printf("  (153 GB/s is the chip's peak; a 4-bit GEMV adds dequantisation on top of this)\n");
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--stream") return stream_main(argc > 2 ? atoi(argv[2]) : 40);
  const uint32_t N = argc > 1 ? uint32_t(atoi(argv[1])) : 8192;
  const uint32_t K = argc > 2 ? uint32_t(atoi(argv[2])) : 4096;
  const int iters = argc > 3 ? atoi(argv[3]) : 60;
  const uint32_t R = argc > 4 ? uint32_t(atoi(argv[4])) : 2;
  const uint32_t threads = argc > 5 ? uint32_t(atoi(argv[5])) : 64;  // 64 = 2 simdgroups, 128 = 4, 256 = 8
  const uint32_t rows_per_tg = 4 * (threads / 32);                   // 4 output rows a simdgroup

  Gpu& g = Gpu::get();
  g.compile();

  // 4-bit weights: K / 2 bytes a row; scales and biases one bfloat a group of 64
  const size_t wbytes = size_t(N) * (K / 2);
  const size_t sbytes = size_t(N) * (K / 64) * sizeof(uint16_t);

  std::vector<uint8_t> wv(wbytes, 0x35);          // arbitrary 4-bit codes
  std::vector<uint16_t> sv(N * (K / 64), 0x3c00);  // bfloat 1.0
  std::vector<uint16_t> bv(N * (K / 64), 0x0000);
  std::vector<float> xv(size_t(R) * K, 0.01f);
  std::vector<float> yv(size_t(R) * N, 0.0f);

  Buffer w = g.wrap(wv.data(), wbytes, "bench_w", false);
  Buffer s = g.wrap(sv.data(), sbytes, "bench_s", false);
  Buffer b = g.wrap(bv.data(), sbytes, "bench_b", false);
  Buffer x = g.wrap(xv.data(), xv.size() * sizeof(float), "bench_x", true);
  Buffer y = g.wrap(yv.data(), yv.size() * sizeof(float), "bench_y", true);

  QmvtParams p{};
  p.K = K;
  p.R = R;
  p.nseg = 1;
  p.x_ld = K;
  p.N[0] = N;
  p.tg_begin[0] = 0;
  p.tg_begin[1] = (N + rows_per_tg - 1) / rows_per_tg;
  p.bits[0] = 4;
  p.y_ld[0] = N;
  p.add[0] = 0;

  const uint32_t tg = (N + rows_per_tg - 1) / rows_per_tg;
  Pipeline pipe = g.pipeline("qmvs_multi");

  // one warm-up pass, then the timed one: both in one command buffer per pass
  auto encode = [&](int n) {
    auto e = g.begin();
    e->use(pipe);
    for (int i = 0; i < n; ++i) {
      e->buf(0, w); e->buf(1, s); e->buf(2, b); e->buf(3, y);
      e->buf(4, w); e->buf(5, s); e->buf(6, b); e->buf(7, y);
      e->buf(8, w); e->buf(9, s); e->buf(10, b); e->buf(11, y);
      e->buf(12, w); e->buf(13, s); e->buf(14, b); e->buf(15, y);
      e->buf(16, x);
      e->val(17, p);
      e->dispatch(R, tg, 1, threads);
    }
    e->commit_and_wait();
    return e->gpu_ms();
  };

  encode(3);
  const double ms = encode(iters);

  const double per = ms / iters;
  const double gbs = double(wbytes) / (per * 1e6);  // bytes per dispatch over ms per dispatch
  printf("qmvs_multi  N %u  K %u  R %u  threads %u  tg %u\n", N, K, R, threads, tg);
  printf("  %.3f ms/dispatch   %.1f GB/s of weights   %.2f GB moved in %d dispatches\n", per, gbs,
         double(wbytes) * iters / 1e9, iters);
  printf("  (153 GB/s is this Mac's peak; a 4-bit GEMV that reads packed weights and dequantises tops out near 90%%)\n");

  g.release(w); g.release(s); g.release(b); g.release(x); g.release(y);
  return 0;
}
