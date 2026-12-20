// nebhash v2 attempts on CUDA from a table of per-sample gradients. The contract is in nebhash2_table_cuda.h.
//
// The gradient of an attempt is the sum of the gradients of its 16 samples, clipped afterwards, and the gradient of a
// sample depends on the model and on that sample only. For one model state the host evaluates every sample once with
// neb2_sample_grad of the C reference and uploads one row per sample. A row holds, per layer: every gradient entry of
// a convolution (8 or 16 bits, or 32 when a value does not fit), and for a linear layer its cout errors then its cin
// inputs, whose outer product is the gradient of the layer. One thread block evaluates one attempt: it gathers the
// factors of its 16 rows, transposed so that one entry of a linear layer is four dp4a, sums, clips, and hashes.
#include "nebhash2_table_cuda.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "nebhash2.h"
#include "cuda/blake3_device.cuh"

#ifndef THREADS
#define THREADS 128
#endif
#define CHUNK 65536u  // attempts per launch
// The launch shape (THREADS or 32 threads per attempt) is chosen per model. After each build, launches of at
// least TUNE_MIN attempts alternate the two shapes, timed after one warm-up, until each has TUNE_ATTEMPTS; the faster
// is kept. Both shapes give the same tickets, and the timed launches are real work.
#define TUNE_MIN 1024u
#define TUNE_ATTEMPTS 262144u

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

#define QR(a, b, c, d) \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16); x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12); \
  x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8);  x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);

static __device__ void chacha8_block(const uint32_t key[8], uint32_t out[16], uint32_t counter) {
  uint32_t s[16], x[16];
  s[0] = 0x61707865u; s[1] = 0x3320646eu; s[2] = 0x79622d32u; s[3] = 0x6b206574u;
  for (int i = 0; i < 8; i++) s[4 + i] = key[i];
  s[12] = counter; s[13] = 0; s[14] = 0; s[15] = 0;
  for (int i = 0; i < 16; i++) x[i] = s[i];
  for (int r = 0; r < 4; r++) {
    QR(0, 4, 8, 12) QR(1, 5, 9, 13) QR(2, 6, 10, 14) QR(3, 7, 11, 15)
    QR(0, 5, 10, 15) QR(1, 6, 11, 12) QR(2, 7, 8, 13) QR(3, 4, 9, 14)
  }
  for (int i = 0; i < 16; i++) out[i] = x[i] + s[i];
}

enum { NARROW = 0, WIDE = 1, LINEAR = 2, NARROW8 = 3 };

// The layout of a row and of the shared memory of a block.
struct TPlan {
  int nlayers;
  int kind[NEB2_MAX_LAYERS], nw[NEB2_MAX_LAYERS], cin[NEB2_MAX_LAYERS], cout[NEB2_MAX_LAYERS];
  int at[NEB2_MAX_LAYERS];                             // offset of the layer in a row
  int sh_d[NEB2_MAX_LAYERS], sh_in[NEB2_MAX_LAYERS];   // linear: error words in shared; sh_in is unused (rows are reloaded)
  int row, shared_words;
  uint32_t linear_zero[8];
  // conv layers: blk = weights per output channel; am = offset of the layer's channel-activity word in a row (bit o:
  // some weight of output channel o has a non-zero gradient for this sample), -1 when cout > 32 (no mask)
  int blk[NEB2_MAX_LAYERS], am[NEB2_MAX_LAYERS];
  // linear outputs table (sparse walks): per sample ltrow words, output o of linear layer i at 8 (lt[i] + o)
  int lt[NEB2_MAX_LAYERS], ltrow;
};
static __device__ __constant__ TPlan P;
// The combined ticket's two models (bank 0: first slot, bank 1: second). Constant memory, not a device pointer: the hot
// loops re-read the plan and sm_6x does not cache plain global loads in L1.
static __device__ __constant__ TPlan PC[2];

#ifdef NEB_NEGATIVE_CONTROL_TABLE_CLIP
#define CLIPV (NEB_CLIP - 1)  // wrong on purpose: the check must fail
#else
#define CLIPV NEB_CLIP
#endif

__device__ __forceinline__ uint32_t warp_sum(uint32_t v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);  // one REDUX (sm_80+) instead of 5 shuffles
#else
  for (int off = 16; off; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
#endif
}

__global__ void header_prefix(const uint32_t *header, uint32_t *cv) {
  uint32_t first[16];
  for (int i = 0; i < 16; i++) first[i] = header[i];
  blake3_compress(blake3_iv(), first, 0, 64, BLAKE3_CHUNK_START, cv);
}

// Key compression state after round 0's columns 0, 2 and 3 (they do not read the nonce, message word 3), passed to
// cdirect_kernel by value (constant bank, no loads); key_pre_host builds it from the full 80-byte header. sm_6x
// starts each key there; later archs use only m0..m2 and the plain compression.
struct KeyPre {
  uint32_t w[16];
  uint32_t m0, m1, m2;
};
static void key_pre_host(const uint8_t *header, KeyPre *p) {
  uint32_t first[16], cv[8], st[16];
  blake3_words_from_le(header, first);
  blake3_compress(blake3_iv(), first, 0, 64, BLAKE3_CHUNK_START, cv);
  const uint8_t *t = header + 64;
  p->m0 = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
  p->m1 = (uint32_t)t[4] | ((uint32_t)t[5] << 8) | ((uint32_t)t[6] << 16) | ((uint32_t)t[7] << 24);
  p->m2 = (uint32_t)t[8] | ((uint32_t)t[9] << 8) | ((uint32_t)t[10] << 16) | ((uint32_t)t[11] << 24);
  for (int i = 0; i < 8; i++) st[i] = cv[i];
  for (int i = 0; i < 4; i++) st[8 + i] = blake3_iv()[i];
  st[12] = 0;
  st[13] = 0;
  st[14] = 16;
  st[15] = BLAKE3_CHUNK_END | BLAKE3_ROOT;
  blake3_g(st, 0, 4, 8, 12, p->m0, p->m1);
  blake3_g(st, 2, 6, 10, 14, 0u, 0u);
  blake3_g(st, 3, 7, 11, 15, 0u, 0u);
  for (int i = 0; i < 16; i++) p->w[i] = st[i];
}
// The nonce's key from KeyPre: equal to blake3_compress(cv, {m0, m1, m2, nonce, 0...}, 0, 16, CHUNK_END | ROOT).
__device__ __forceinline__ void key_from_pre(const KeyPre &p, uint32_t nonce, uint32_t *k) {
  const uint8_t SIGMA[16] = { 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8 };
  uint32_t st[16];
#pragma unroll
  for (int i = 0; i < 16; i++) st[i] = p.w[i];
  uint32_t m[16] = { p.m0, p.m1, p.m2, nonce };
  blake3_g(st, 1, 5, 9, 13, p.m2, nonce);
  blake3_g(st, 0, 5, 10, 15, 0u, 0u);
  blake3_g(st, 1, 6, 11, 12, 0u, 0u);
  blake3_g(st, 2, 7, 8, 13, 0u, 0u);
  blake3_g(st, 3, 4, 9, 14, 0u, 0u);
#pragma unroll
  for (int r = 1; r < 7; r++) {
    uint32_t pm[16];
#pragma unroll
    for (int i = 0; i < 16; i++) pm[i] = m[SIGMA[i]];
#pragma unroll
    for (int i = 0; i < 16; i++) m[i] = pm[i];
    blake3_round(st, m);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) k[i] = st[i] ^ st[i + 8];
}

// One linear layer of an attempt (NT = threads per block). With FIXED (cin % 8 == 0, NT % 8 == 0) every entry
// f = o * cin + q of this thread has f & 7 == tid & 7, so one accumulator replaces the runtime-indexed lane[f & 7].
// Sums are mod 2^32, so the order of the additions does not change the ticket.
static_assert(THREADS % 8 == 0, "the fixed lane index needs THREADS % 8 == 0");
// bit 4w + b = byte b of error word w is non-zero, i.e. draw 4w + b contributes to this output
__device__ __forceinline__ uint32_t draw_bits(const int32_t *d) {
  uint32_t m = 0;
#pragma unroll
  for (int w = 0; w < 4; w++)
#pragma unroll
    for (int b = 0; b < 4; b++) m |= (((uint32_t)d[w] >> (8 * b)) & 0xffu ? 1u : 0u) << (4 * w + b);
  return m;
}  // NT: 128 or 32
template <int NT, bool FIXED>
__device__ __forceinline__ void linear_layer(const uint8_t *__restrict__ rows, const uint32_t *rb, const int32_t *S,
                                             const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t dm,
                                             uint32_t base, uint32_t *lane) {
  const int cin = plan.cin[i];
  const int xat = plan.at[i] + plan.cout[i];
  uint32_t acc = 0;
  for (int q = tid; q < cin; q += NT) {
    int32_t x[4];
    for (int w = 0; w < 4; w++) {
      uint32_t v = 0;
      for (int b = 0; b < 4; b++)
        v |= ((dm >> (4 * w + b)) & 1u ? (uint32_t)__ldg(&rows[rb[4 * w + b] + xat + q]) : 0u) << (8 * b);
      x[w] = (int32_t)v;
    }
    for (int j = 0; j < nact; j++) {
      const int o = act[j];
      const int32_t *d = S + plan.sh_d[i] + 4 * o;
      int G = 0;
      G = __dp4a(d[0], x[0], G);
      G = __dp4a(d[1], x[1], G);
      G = __dp4a(d[2], x[2], G);
      G = __dp4a(d[3], x[3], G);
      const uint32_t f = (uint32_t)(o * cin + q);
      const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
      const uint32_t v = ((uint32_t)cg ^ (f + base)) - (f + base);
      if (FIXED) acc += v; else lane[f & 7] += v;
    }
  }
  if (FIXED) lane[tid & 7] += acc;
}

// Linear layer, two inputs per thread (cin % 8 == 0, even xat): one 16-bit load per sample brings x[q] and x[q+1];
// PRMT transposes four samples into the sample-packed words dp4a takes (byte k = sample 4w + k). Two fixed lanes.
template <int NT>
__device__ __forceinline__ void linear_layer_pairs(const uint8_t *__restrict__ rows, const uint32_t *rb, const int32_t *S,
                                                   const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t dm,
                                                   uint32_t base, uint32_t *lane) {
  const int cin = plan.cin[i];
  const int xat = plan.at[i] + plan.cout[i];
  uint32_t acc0 = 0, acc1 = 0;
  for (int q = 2 * tid; q < cin; q += 2 * NT) {
    int32_t x0[4], x1[4];
#pragma unroll
    for (int w = 0; w < 4; w++) {
      // a draw with no non-zero error in this layer multiplies its inputs by 0: its loads are skipped
      const uint32_t a = (dm >> (4 * w + 0)) & 1u ? __ldg((const unsigned short *)(rows + rb[4 * w + 0] + xat + q)) : 0u;
      const uint32_t b = (dm >> (4 * w + 1)) & 1u ? __ldg((const unsigned short *)(rows + rb[4 * w + 1] + xat + q)) : 0u;
      const uint32_t c = (dm >> (4 * w + 2)) & 1u ? __ldg((const unsigned short *)(rows + rb[4 * w + 2] + xat + q)) : 0u;
      const uint32_t d = (dm >> (4 * w + 3)) & 1u ? __ldg((const unsigned short *)(rows + rb[4 * w + 3] + xat + q)) : 0u;
      const uint32_t t01 = a | (b << 16), t23 = c | (d << 16);  // bytes: s0q s0q1 s1q s1q1 | s2q s2q1 s3q s3q1
      x0[w] = (int32_t)__byte_perm(t01, t23, 0x6420);
      x1[w] = (int32_t)__byte_perm(t01, t23, 0x7531);
    }
    for (int j = 0; j < nact; j++) {
      const int o = act[j];
      const int32_t *d = S + plan.sh_d[i] + 4 * o;
      const int32_t d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
      int G0 = __dp4a(d0, x0[0], 0), G1 = __dp4a(d0, x1[0], 0);
      G0 = __dp4a(d1, x0[1], G0); G1 = __dp4a(d1, x1[1], G1);
      G0 = __dp4a(d2, x0[2], G0); G1 = __dp4a(d2, x1[2], G1);
      G0 = __dp4a(d3, x0[3], G0); G1 = __dp4a(d3, x1[3], G1);
      const uint32_t f0 = (uint32_t)(o * cin + q), f1 = f0 + 1;
      const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
      const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
      acc0 += ((uint32_t)c0 ^ (f0 + base)) - (f0 + base);
      acc1 += ((uint32_t)c1 ^ (f1 + base)) - (f1 + base);
    }
  }
  lane[(2 * tid) & 7] += acc0;
  lane[(2 * tid + 1) & 7] += acc1;
}

// One step of a 16 x 16 bit transpose across each 16-lane group (bit b of lane l <-> bit l of lane b).
template <int Shift, uint32_t LowBits>
static __device__ __forceinline__ uint32_t transpose16_step(uint32_t bits, unsigned lane) {
  const uint32_t other = __shfl_xor_sync(0xffffffffu, bits, Shift);
  if (lane & Shift) return (bits & (LowBits << Shift)) | ((other >> Shift) & LowBits);
  return (bits & LowBits) | ((other & LowBits) << Shift);
}
// 32-thread blocks build the conv channel masks by that transpose instead of a 16-step loop per lane (sm_6x only,
// no gain on sm_86).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define NEB2T_MASK_SHFL 1
#else
#define NEB2T_MASK_SHFL 0
#endif
// Conv layers whose channels are packed blk / 4 lanes each, 32 / (blk / 4) channels per warp. sm_6x only, and only for blk 40
// (the 640-factor layers: 3 channels x 10 lanes instead of one 20-lane warp per channel).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define NEB2T_GROUPED(b) ((b) == 40)
#else
#define NEB2T_GROUPED(b) true
#endif
// Linear outputs table in the sparse walks (an output owned by one draw takes that sample's precomputed lane sums).
// sm_6x reads it in the warp-0 ballot pass; newer arches in the last warp, one lane per output, beside the serial
// active-list pass.
#define NEB2T_LTAB 1
// Linear layer as linear_layer_pairs for walks with at most 4 active draws (FEW kernels): the error bytes of the draws
// with a non-zero error in the layer are packed into one word per output (pk, shared) and their inputs into one word
// per column, one dp4a per output and column instead of four. Exact: the other draws' errors are zero.
template <int NT>
__device__ __forceinline__ void linear_layer_few(const uint8_t *__restrict__ rows, const uint32_t *idx, const int32_t *S,
                                                 const TPlan &plan, int i, int tid, const int *act, int nact, uint32_t dm,
                                                 uint32_t base, uint32_t *lane, int32_t *pk) {
  const int cin = plan.cin[i];
  const int xat = plan.at[i] + plan.cout[i];
  int sel[4];
  uint32_t ro[4];
  uint32_t m = dm;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    sel[k] = m ? __ffs(m) - 1 : -1;
    m &= m - 1;
    ro[k] = sel[k] >= 0 ? idx[sel[k]] * (uint32_t)plan.row + xat : 0u;
  }
  __syncthreads();  // pk of the previous layer is no longer read
  for (int j = tid; j < nact; j += NT) {
    const int32_t *d = S + plan.sh_d[i] + 4 * act[j];
    uint32_t e = 0;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (sel[k] >= 0) e |= (((uint32_t)d[sel[k] >> 2] >> (8 * (sel[k] & 3))) & 0xffu) << (8 * k);
    pk[j] = (int32_t)e;
  }
  __syncthreads();
  uint32_t acc0 = 0, acc1 = 0;
  for (int q = 2 * tid; q < cin; q += 2 * NT) {
    const uint32_t a = sel[0] >= 0 ? __ldg((const unsigned short *)(rows + ro[0] + q)) : 0u;
    const uint32_t b = sel[1] >= 0 ? __ldg((const unsigned short *)(rows + ro[1] + q)) : 0u;
    const uint32_t c = sel[2] >= 0 ? __ldg((const unsigned short *)(rows + ro[2] + q)) : 0u;
    const uint32_t d = sel[3] >= 0 ? __ldg((const unsigned short *)(rows + ro[3] + q)) : 0u;
    const uint32_t t01 = a | (b << 16), t23 = c | (d << 16);
    const int32_t x0 = (int32_t)__byte_perm(t01, t23, 0x6420), x1 = (int32_t)__byte_perm(t01, t23, 0x7531);
    for (int j = 0; j < nact; j++) {
      const int o = act[j];
      const int32_t e = pk[j];
      const int G0 = __dp4a(e, x0, 0), G1 = __dp4a(e, x1, 0);
      const uint32_t f0 = (uint32_t)(o * cin + q), f1 = f0 + 1;
      const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
      const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
      acc0 += ((uint32_t)c0 ^ (f0 + base)) - (f0 + base);
      acc1 += ((uint32_t)c1 ^ (f1 + base)) - (f1 + base);
    }
  }
  lane[(2 * tid) & 7] += acc0;
  lane[(2 * tid + 1) & 7] += acc1;
}

// Launch bounds: sm_6x runs 8 blocks of 128 threads per SM (64 registers; this file is built without --maxrregcount,
// see the build rules) or 32 blocks of 32; sm_75 and newer keep the plain bound.
#ifndef NEB_SM6X_MINB
#define NEB_SM6X_MINB 8
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define NEB_TABLE_BOUNDS __launch_bounds__(NT, NT == 32 ? 32 : NEB_SM6X_MINB)
#else
#define NEB_TABLE_BOUNDS __launch_bounds__(NT)
#endif
// Mode 0: one model, ticket BLAKE3(digest || key). Combined ticket (NEB 1.1.0), BLAKE3(d0 || d1 || key) with model s on
// ChaCha8 block s: mode 1 walks model 0 and stores d0 in digests, mode 2 walks model 1 and hashes. Combined sparse scan
// (csparse_kernel): block b walks the nonce list[2b] and takes the other model's digest from odig (8 words per sample,
// index list[2b + 1]): mode 3 walks model 0 (other = d1), mode 4 model 1 (other = d0).
// Mode 5 (pair digests, model in plan bank 0): block b stores the digest of the active samples ra <= rb, pair start + b
// = rb (rb + 1) / 2 + ra, kx[1 + r] the active sample of rank r and kx[0] an inactive one (the other 14 draws).
// Mode 6 (triple digests, model in plan bank 0): as mode 5 for the active samples ra <= rb <= rc, triple start + b =
// rc (rc + 1) (rc + 2) / 6 + rb (rb + 1) / 2 + ra.
// FEW (modes 3 / 4 / 5 / 6): every walk has at most 4 active draws (caps <= 4), linear layers take linear_layer_few.
template <int NT, int Mode = 0, bool FEW = false>
__global__ void NEB_TABLE_BOUNDS table_kernel(const uint8_t *__restrict__ rows, uint32_t n,
                                                        const uint32_t *__restrict__ h0, uint32_t start,
                                                        const uint32_t *__restrict__ bound, uint32_t *hits,
                                                        uint32_t max_hits, const uint32_t *__restrict__ cv,
                                                        uint32_t *digests = nullptr, const uint32_t *__restrict__ list = nullptr,
                                                        const uint32_t *__restrict__ odig = nullptr,
                                                        const uint32_t *__restrict__ kx = nullptr,
                                                        const uint32_t *__restrict__ ltab = nullptr) {
  constexpr bool second_model = Mode == 2 || Mode == 4;  // ChaCha8 block 1, plan bank 1
  const TPlan &plan = Mode == 0 ? P : PC[second_model];
  extern __shared__ int32_t S[];  // per linear layer: cout x 4 words of errors (inputs reloaded from rows)
  __shared__ uint32_t key[8], idx[NEB_NB], lanes[8], lsum[8];
  __shared__ uint32_t wsum[8][NT / 32];
  __shared__ int active[NEB2_MAX_LAYERS][32], active_count[NEB2_MAX_LAYERS];
  __shared__ int32_t pk[FEW ? 32 : 1];
  __shared__ uint32_t dmask[NEB2_MAX_LAYERS];  // linear layer: bit b = draw b has a non-zero error byte
  // conv: bit b of cm[i][o] = sample b has a non-zero gradient in output channel o of layer i; a sample whose channel
  // is inactive contributes exact zeros to that channel's weights, so its loads are skipped
  __shared__ uint32_t cm[NEB2_MAX_LAYERS][32], smask[NEB2_MAX_LAYERS][NEB_NB];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  // conv layer with a mask: bit b = sample b is active in some channel (the OR of cm[i][*]); in the sparse walks
  // (modes 3 / 4) the sm_6x quads / pairs paths load only these samples (an inactive sample's entries are all zero). Not on
  // newer arches: the masked pairs loop raised the sm_86 128-thread walk from 48 to 64 registers and lost 5 %.
  __shared__ uint32_t lm[NEB2_MAX_LAYERS];
#define NEB2T_LM 1
#endif
  const int tid = threadIdx.x;
  const uint32_t nonce = Mode == 3 || Mode == 4 ? __ldg(&list[2 * blockIdx.x]) : start + blockIdx.x;
  if (tid < 8) {
    lanes[tid] = 0;
    if (Mode >= 3 && NEB2T_LTAB) lsum[tid] = 0;
  }
  // sparse walks with the linear outputs table: an output whose error comes from one draw adds that sample's row
  // of the table (lsum) instead of being summed over the inputs
  const bool lt = NEB2T_LTAB && Mode >= 3 && ltab != nullptr;
#ifdef NEB2T_LM
  if (tid < NEB2_MAX_LAYERS) dmask[tid] = lm[tid] = 0;
#else
  if (tid < NEB2_MAX_LAYERS) dmask[tid] = 0;
#endif
  if (Mode == 5) {
    if (tid < NEB_NB) {
      const uint32_t p = start + blockIdx.x;
      uint32_t rb = (uint32_t)((sqrt(8.0 * p + 1.0) - 1.0) * 0.5);
      while ((rb + 1) * (rb + 2) / 2 <= p) rb++;
      while (rb * (rb + 1) / 2 > p) rb--;
      const uint32_t ra = p - rb * (rb + 1) / 2;
      idx[tid] = __ldg(&kx[tid == 0 ? 1 + ra : tid == 1 ? 1 + rb : 0]);
    }
  } else if (Mode == 6) {
    if (tid < NEB_NB) {
      const uint64_t p = (uint64_t)start + blockIdx.x;
      uint64_t rc = (uint64_t)cbrt(6.0 * (double)p);
      while ((rc + 1) * (rc + 2) * (rc + 3) / 6 <= p) rc++;
      while (rc * (rc + 1) * (rc + 2) / 6 > p) rc--;
      const uint64_t q = p - rc * (rc + 1) * (rc + 2) / 6;
      uint64_t rb = (uint64_t)((sqrt(8.0 * (double)q + 1.0) - 1.0) * 0.5);
      while ((rb + 1) * (rb + 2) / 2 <= q) rb++;
      while (rb * (rb + 1) / 2 > q) rb--;
      const uint64_t ra = q - rb * (rb + 1) / 2;
      idx[tid] = __ldg(&kx[tid == 0 ? 1 + ra : tid == 1 ? 1 + rb : tid == 2 ? 1 + rc : 0]);
    }
  } else if (Mode >= 3) {
    // the select pass (csparse_kernel) already computed this nonce's key and the walked model's draws: 8 key words
    // and 16 sample indices per list entry, loaded in parallel instead of one thread's BLAKE3 + ChaCha8
    if (tid < 8) key[tid] = __ldg(&kx[24 * (size_t)blockIdx.x + tid]);
    else if (tid < 8 + NEB_NB) idx[tid - 8] = __ldg(&kx[24 * (size_t)blockIdx.x + tid]);
  } else if (Mode == 2) {
    // mode 1 stored this nonce's key and raw ChaCha8 block 1 (kx: 24 words per nonce), loaded in parallel
    if (tid < 8) key[tid] = __ldg(&kx[24 * (size_t)blockIdx.x + tid]);
    else if (tid < 8 + NEB_NB)
      idx[tid - 8] = (uint32_t)(((unsigned long long)__ldg(&kx[24 * (size_t)blockIdx.x + tid]) * n) >> 32);
  } else if (Mode == 1) {
    // BLAKE3 on one thread, then ChaCha8 blocks 0 (this walk) and 1 (stored for mode 2) on two lanes; kx is only
    // written in this mode
    if (tid == 0) {
      uint32_t b1[16] = { h0[16], h0[17], h0[18], nonce };
      uint32_t k[8];
      blake3_compress(cv, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
      for (int i = 0; i < 8; i++) key[i] = k[i];
    }
    __syncthreads();
    if (tid < 2) {
      uint32_t k[8], u[16];
      for (int i = 0; i < 8; i++) k[i] = key[i];
      chacha8_block(k, u, tid);
      uint32_t *x = (uint32_t *)kx + 24 * (size_t)blockIdx.x;
      if (tid == 0) {
        for (int j = 0; j < NEB_NB; j++) idx[j] = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
        for (int i = 0; i < 8; i++) x[i] = k[i];
      } else {
        for (int j = 0; j < NEB_NB; j++) x[8 + j] = u[j];
      }
    }
  } else if (tid == 0) {
    uint32_t b1[16] = { h0[16], h0[17], h0[18], nonce };
    uint32_t k[8], u[16];
    blake3_compress(cv, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
    for (int i = 0; i < 8; i++) key[i] = k[i];
    chacha8_block(k, u, second_model ? 1 : 0);
    for (int j = 0; j < NEB_NB; j++) idx[j] = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
  }
  __syncthreads();
  // Row offsets fit in 32 bits for the official dataset (build() rejects a
  // larger table), which avoids a 64-bit multiply on every row byte load.
  uint32_t rb[NEB_NB];
#pragma unroll
  for (int b = 0; b < NEB_NB; b++) rb[b] = idx[b] * (uint32_t)plan.row;
  // Only the cout error words are staged; the cin input words are loaded once per input element and reused across
  // all outputs, so shared memory stays small. Lane sums are mod 2^32, so the loop order does not matter.
  for (int i = 0; i < plan.nlayers; i++) {
    if (plan.kind[i] != LINEAR) continue;
    for (int o = tid; o < plan.cout[i]; o += NT) {
      for (int w = 0; w < 4; w++) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++)
          v |= (uint32_t)__ldg(&rows[rb[4 * w + b] + plan.at[i] + o]) << (8 * b);
        S[plan.sh_d[i] + 4 * o + w] = (int32_t)v;
      }
    }
  }
  if ((NT != 32 || !NEB2T_MASK_SHFL) && tid < NEB_NB)
    for (int i = 0; i < plan.nlayers; i++)
      if (plan.kind[i] != LINEAR && plan.am[i] >= 0)
        smask[i][tid] = __ldg((const uint32_t *)(rows + idx[tid] * (uint32_t)plan.row + plan.am[i]));
  __syncthreads();
  // active outputs of each linear layer, ascending (cout <= 32, checked in build()): one ballot per layer in warp 0 on
  // sm_6x; newer arches keep the serial pass, where the ballot variant spills lane[] to the stack.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  if (tid < 32)
    for (int i = 0; i < plan.nlayers; i++) {
      if (plan.kind[i] != LINEAR) continue;
      const int32_t *d = S + plan.sh_d[i] + 4 * tid;
      if (!lt) {  // as before the table: the table scans compile unchanged
        const bool used = tid < plan.cout[i] && (d[0] | d[1] | d[2] | d[3]) != 0;
        const uint32_t mask = __ballot_sync(0xffffffffu, used);
        if (used) active[i][__popc(mask & ((1u << tid) - 1))] = tid;
        if (tid == 0) active_count[i] = __popc(mask);
        if (used) atomicOr(&dmask[i], draw_bits(d));
        continue;
      }
      const bool nz = tid < plan.cout[i] && (d[0] | d[1] | d[2] | d[3]) != 0;
      const uint32_t db = nz ? draw_bits(d) : 0u;
      const bool one = lt && __popc(db) == 1;
      const bool used = nz && !one;
      const uint32_t mask = __ballot_sync(0xffffffffu, used);
      if (used) active[i][__popc(mask & ((1u << tid) - 1))] = tid;
      if (tid == 0) active_count[i] = __popc(mask);
      if (used) atomicOr(&dmask[i], db);
      if (__any_sync(0xffffffffu, one)) {
        const uint32_t *t = ltab + (size_t)idx[one ? __ffs(db) - 1 : 0] * plan.ltrow + 8 * (plan.lt[i] + tid);
#pragma unroll
        for (int k = 0; k < 8; k++) {
          const uint32_t v = warp_sum(one ? __ldg(&t[k]) : 0u);
          if (tid == 0) lsum[k] += v;
        }
      }
    }
#else
  if (tid < plan.nlayers && plan.kind[tid] == LINEAR) {
    int count = 0;
    for (int o = 0; o < plan.cout[tid]; o++) {
      const int32_t *d = S + plan.sh_d[tid] + 4 * o;
      const uint32_t db = draw_bits(d);
      if (lt && __popc(db) == 1) continue;  // the table pass below
      if ((d[0] | d[1] | d[2] | d[3]) != 0) active[tid][count++] = o;
      dmask[tid] |= db;
    }
    active_count[tid] = count;
  }
  if (lt && tid >= NT - 32) {
    const int lane = tid & 31;
    uint32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool any = false;
    for (int i = 0; i < plan.nlayers; i++) {
      if (plan.kind[i] != LINEAR || lane >= plan.cout[i]) continue;
      const uint32_t db = draw_bits(S + plan.sh_d[i] + 4 * lane);
      if (__popc(db) != 1) continue;
      const uint32_t *t = ltab + (size_t)idx[__ffs(db) - 1] * plan.ltrow + 8 * (plan.lt[i] + lane);
#pragma unroll
      for (int k = 0; k < 8; k++) acc[k] += __ldg(&t[k]);
      any = true;
    }
    if (__any_sync(0xffffffffu, any)) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint32_t v = warp_sum(acc[k]);
        if (lane == 0) lsum[k] += v;
      }
    }
  }
#endif
  // the channel masks: warps 1.. while warp 0 compacts the linear errors; a one-warp block does both in turn
  if (NT == 32 && NEB2T_MASK_SHFL) {
    // lane l loads sample l % 16's activity word, channels (l & 16) .. + 15; the transpose leaves channel l's samples
    const unsigned sample = tid & 15;
    for (int i = 0; i < plan.nlayers; i++) {
      if (plan.kind[i] == LINEAR || plan.am[i] < 0) continue;
      uint32_t bits = (__ldg((const uint32_t *)(rows + idx[sample] * (uint32_t)plan.row + plan.am[i])) >> (tid & 16)) & 0xffffu;
      bits = transpose16_step<1, 0x5555u>(bits, sample);
      bits = transpose16_step<2, 0x3333u>(bits, sample);
      bits = transpose16_step<4, 0x0f0fu>(bits, sample);
      bits = transpose16_step<8, 0x00ffu>(bits, sample);
      if (tid < plan.cout[i]) {
        cm[i][tid] = bits;
#ifdef NEB2T_LM
        if (bits) atomicOr(&lm[i], bits);
#endif
      }
    }
  } else
  if (NT == 32 || tid >= 32) {
    const int o = NT == 32 ? tid : tid - 32;
    for (int i = 0; i < plan.nlayers; i++) {
      if (plan.kind[i] == LINEAR || plan.am[i] < 0 || o >= plan.cout[i]) continue;
      uint32_t m = 0;
#pragma unroll
      for (int b = 0; b < NEB_NB; b++) m |= ((smask[i][b] >> o) & 1u) << b;
      cm[i][o] = m;
#ifdef NEB2T_LM
      if (m) atomicOr(&lm[i], m);
#endif
    }
  }
  __syncthreads();
  uint32_t lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < plan.nlayers; i++) {
    const uint32_t base = 7919u * (uint32_t)(i + 1);
    if (plan.kind[i] == LINEAR) {
      if (FEW && (plan.cin[i] & 7) == 0 && ((plan.at[i] + plan.cout[i]) & 1) == 0)
        linear_layer_few<NT>(rows, idx, S, plan, i, tid, active[i], active_count[i], dmask[i], base, lane, pk);
      else
      if ((plan.cin[i] & 7) == 0 && ((plan.at[i] + plan.cout[i]) & 1) == 0)
        linear_layer_pairs<NT>(rows, rb, S, plan, i, tid, active[i], active_count[i], dmask[i], base, lane);
      else if ((plan.cin[i] & 7) == 0)
        linear_layer<NT, true>(rows, rb, S, plan, i, tid, active[i], active_count[i], dmask[i], base, lane);
      else
        linear_layer<NT, false>(rows, rb, S, plan, i, tid, active[i], active_count[i], dmask[i], base, lane);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
      if (plan.kind[i] == NARROW && plan.am[i] >= 0 && (plan.blk[i] & 7) == 0 && plan.blk[i] <= 64 &&
          !NEB2T_GROUPED(plan.blk[i])) {
        // Pascal: one warp per channel, lane ln holds entries f, f + 1 (f = o * blk + 2 * ln), one 32-bit load per
        // sample active in the channel.
        const int ln = tid & 31, half = plan.blk[i] >> 1;
        uint32_t acc0 = 0, acc1 = 0;
        if (ln < half) {
          for (int o = tid >> 5; o < plan.cout[i]; o += NT / 32) {
            const int f = o * plan.blk[i] + 2 * ln;
            const uint8_t *rp = rows + plan.at[i] + 2 * f;
            int G0 = 0, G1 = 0;
            uint32_t m = cm[i][o];
            while (m) {
              int bb[4];
#pragma unroll
              for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
              uint32_t v[4];
#pragma unroll
              for (int u = 0; u < 4; u++)
                v[u] = bb[u] >= 0 ? __ldg((const uint32_t *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : 0u;
#pragma unroll
              for (int u = 0; u < 4; u++) { G0 += (int)(int16_t)(v[u] & 0xffffu); G1 += (int)v[u] >> 16; }
            }
            const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
            const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
            acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
            acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
          }
        }
        lane[(2 * ln) & 7] += acc0;
        lane[(2 * ln + 1) & 7] += acc1;
      } else
#endif
      if (plan.kind[i] == NARROW && plan.am[i] >= 0 && (plan.blk[i] & 7) == 0 && plan.blk[i] <= 128 &&
          NEB2T_GROUPED(plan.blk[i])) {
        // A sample whose output channel o is inactive (no non-zero gradient in the channel's blk weights) adds exact
        // zeros there, so each channel loads only the samples active in it (cm[i][o]). A channel is blk / 4 lanes of
        // one 64-bit load each (entries f .. f + 3, f = o * blk + 4 * l), and a warp takes 32 / (blk / 4) channels
        // side by side. blk % 8 == 0 keeps the lanes (4 * l + j) & 7 fixed per thread.
        const int ln = tid & 31, q = plan.blk[i] >> 2, groups = 32 / q;
        const int g = ln / q, l = ln - g * q;
        uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        if (g < groups) {
          for (int o = (tid >> 5) * groups + g; o < plan.cout[i]; o += (NT / 32) * groups) {
            const int f = o * plan.blk[i] + 4 * l;
            const uint8_t *rp = rows + plan.at[i] + 2 * f;
            int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
            uint32_t m = cm[i][o];
            while (m) {
              int bb[4];
#pragma unroll
              for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
              uint2 v[4];
#pragma unroll
              for (int u = 0; u < 4; u++)
                v[u] = bb[u] >= 0 ? __ldg((const uint2 *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : make_uint2(0u, 0u);
#pragma unroll
              for (int u = 0; u < 4; u++) {
                G0 += (int)(int16_t)(v[u].x & 0xffffu);
                G1 += (int)v[u].x >> 16;
                G2 += (int)(int16_t)(v[u].y & 0xffffu);
                G3 += (int)v[u].y >> 16;
              }
            }
            const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
            const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
            const int c2 = G2 < -CLIPV ? -CLIPV : (G2 > CLIPV ? CLIPV : G2);
            const int c3 = G3 < -CLIPV ? -CLIPV : (G3 > CLIPV ? CLIPV : G3);
            acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
            acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
            acc2 += (uint32_t)c2 ^ ((uint32_t)(f + 2) + base);
            acc3 += (uint32_t)c3 ^ ((uint32_t)(f + 3) + base);
          }
        }
        lane[(4 * l) & 7] += acc0;
        lane[(4 * l + 1) & 7] += acc1;
        lane[(4 * l + 2) & 7] += acc2;
        lane[(4 * l + 3) & 7] += acc3;
      } else
      if (plan.kind[i] == NARROW8) {
        // Four consecutive int8 factors occupy one aligned word. Transpose the
        // bytes of four rows so each resulting word holds one factor from four
        // samples, then dp4a sums those four samples with no 16-bit truncation.
        uint32_t acc4[4] = {0, 0, 0, 0};  // lane (4 * tid + j) & 7, fixed per thread and j
        for (int f0 = 4 * tid; f0 < plan.nw[i]; f0 += 4 * NT) {
          int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
#pragma unroll
          for (int r = 0; r < NEB_NB; r += 4) {
            const uint32_t p0 = __ldg((const uint32_t *)(rows + rb[r + 0] + plan.at[i] + f0));
            const uint32_t p1 = __ldg((const uint32_t *)(rows + rb[r + 1] + plan.at[i] + f0));
            const uint32_t p2 = __ldg((const uint32_t *)(rows + rb[r + 2] + plan.at[i] + f0));
            const uint32_t p3 = __ldg((const uint32_t *)(rows + rb[r + 3] + plan.at[i] + f0));
            const uint32_t t0 = (p0 & 0xffu) | ((p1 & 0xffu) << 8) | ((p2 & 0xffu) << 16) | ((p3 & 0xffu) << 24);
            const uint32_t t1 = ((p0 >> 8) & 0xffu) | (((p1 >> 8) & 0xffu) << 8) | (((p2 >> 8) & 0xffu) << 16) | (((p3 >> 8) & 0xffu) << 24);
            const uint32_t t2 = ((p0 >> 16) & 0xffu) | (((p1 >> 16) & 0xffu) << 8) | (((p2 >> 16) & 0xffu) << 16) | (((p3 >> 16) & 0xffu) << 24);
            const uint32_t t3 = ((p0 >> 24) & 0xffu) | (((p1 >> 24) & 0xffu) << 8) | (((p2 >> 24) & 0xffu) << 16) | (((p3 >> 24) & 0xffu) << 24);
            G0 = __dp4a((int)t0, (int)0x01010101, G0);
            G1 = __dp4a((int)t1, (int)0x01010101, G1);
            G2 = __dp4a((int)t2, (int)0x01010101, G2);
            G3 = __dp4a((int)t3, (int)0x01010101, G3);
          }
          const int G[4] = {G0, G1, G2, G3};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int f = f0 + j;
            if (f >= plan.nw[i]) break;
            const int cg = G[j] < -CLIPV ? -CLIPV : (G[j] > CLIPV ? CLIPV : G[j]);
            acc4[j] += (uint32_t)cg ^ ((uint32_t)f + base);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) lane[(4 * tid + j) & 7] += acc4[j];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        // quads on sm_6x only (the pairs below are faster on newer arches)
      } else if (plan.kind[i] == NARROW && (plan.nw[i] & 3) == 0) {
        // int16 factors in quads: one 64-bit load per sample brings f .. f+3 (layers and rows are 8-byte aligned,
        // 2 * f is a multiple of 8), a quarter of the loads of the per-factor gather. Sums stay 32-bit (exact).
        // f = 4 * tid + 4 * NT * k, so the lanes are (4 * tid + j) & 7: four fixed accumulators.
        uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        const uint32_t m0 = plan.am[i] >= 0 ? lm[i] : (1u << NEB_NB) - 1;
        for (int f = 4 * tid; f < plan.nw[i]; f += 4 * NT) {
          int G0 = 0, G1 = 0, G2 = 0, G3 = 0;
          const uint8_t *rp = rows + plan.at[i] + 2 * f;
          if (Mode < 3) {  // table scans: most samples are active, the unrolled gather is faster
#pragma unroll
            for (int b = 0; b < NEB_NB; b++) {
              const uint2 v = __ldg((const uint2 *)(rp + rb[b]));
              G0 += (int)(int16_t)(v.x & 0xffffu);
              G1 += (int)v.x >> 16;
              G2 += (int)(int16_t)(v.y & 0xffffu);
              G3 += (int)v.y >> 16;
            }
          }
          uint32_t m = Mode < 3 ? 0u : m0;
          while (m) {
            int bb[4];
#pragma unroll
            for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
            uint2 v[4];
#pragma unroll
            for (int u = 0; u < 4; u++)
              v[u] = bb[u] >= 0 ? __ldg((const uint2 *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : make_uint2(0u, 0u);
#pragma unroll
            for (int u = 0; u < 4; u++) {
              G0 += (int)(int16_t)(v[u].x & 0xffffu);
              G1 += (int)v[u].x >> 16;
              G2 += (int)(int16_t)(v[u].y & 0xffffu);
              G3 += (int)v[u].y >> 16;
            }
          }
          const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
          const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
          const int c2 = G2 < -CLIPV ? -CLIPV : (G2 > CLIPV ? CLIPV : G2);
          const int c3 = G3 < -CLIPV ? -CLIPV : (G3 > CLIPV ? CLIPV : G3);
          acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
          acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
          acc2 += (uint32_t)c2 ^ ((uint32_t)(f + 2) + base);
          acc3 += (uint32_t)c3 ^ ((uint32_t)(f + 3) + base);
        }
        lane[(4 * tid) & 7] += acc0;
        lane[(4 * tid + 1) & 7] += acc1;
        lane[(4 * tid + 2) & 7] += acc2;
        lane[(4 * tid + 3) & 7] += acc3;
#endif
      } else if (plan.kind[i] == NARROW && (plan.nw[i] & 1) == 0) {
        // int16 factors in pairs: one 32-bit load per sample brings entries f and f+1 (low / high half; at, the
        // row size and 2 * f are multiples of 4), halving the loads of the gather. Sums stay 32-bit, so they are
        // exact. f = 2 * tid + 2 * NT * k, so the lanes are (2 * tid + j) & 7: two fixed accumulators.
        uint32_t acc0 = 0, acc1 = 0;
#ifdef NEB2T_LM
        const uint32_t m0 = plan.am[i] >= 0 ? lm[i] : (1u << NEB_NB) - 1;
#endif
        for (int f = 2 * tid; f < plan.nw[i]; f += 2 * NT) {
          int G0 = 0, G1 = 0;
#ifdef NEB2T_LM
          const uint8_t *rp = rows + plan.at[i] + 2 * f;
          if (Mode < 3) {  // table scans: most samples are active, the unrolled gather is faster
#pragma unroll
            for (int b = 0; b < NEB_NB; b++) {
              const uint32_t v = __ldg((const uint32_t *)(rp + rb[b]));
              G0 += (int)(int16_t)(v & 0xffffu);
              G1 += (int)v >> 16;
            }
          }
          uint32_t m = Mode < 3 ? 0u : m0;
          while (m) {
            int bb[4];
#pragma unroll
            for (int u = 0; u < 4; u++) { bb[u] = m ? __ffs(m) - 1 : -1; m &= m - 1; }
            uint32_t v[4];
#pragma unroll
            for (int u = 0; u < 4; u++)
              v[u] = bb[u] >= 0 ? __ldg((const uint32_t *)(rp + idx[bb[u]] * (uint32_t)plan.row)) : 0u;
#pragma unroll
            for (int u = 0; u < 4; u++) { G0 += (int)(int16_t)(v[u] & 0xffffu); G1 += (int)v[u] >> 16; }
          }
#else
#pragma unroll
          for (int b = 0; b < NEB_NB; b++) {
            const uint32_t v = __ldg((const uint32_t *)(rows + rb[b] + plan.at[i] + 2 * f));
            G0 += (int)(int16_t)(v & 0xffffu);
            G1 += (int)v >> 16;
          }
#endif
          const int c0 = G0 < -CLIPV ? -CLIPV : (G0 > CLIPV ? CLIPV : G0);
          const int c1 = G1 < -CLIPV ? -CLIPV : (G1 > CLIPV ? CLIPV : G1);
          acc0 += (uint32_t)c0 ^ ((uint32_t)f + base);
          acc1 += (uint32_t)c1 ^ ((uint32_t)(f + 1) + base);
        }
        lane[(2 * tid) & 7] += acc0;
        lane[(2 * tid + 1) & 7] += acc1;
      } else {
        uint32_t acc = 0;  // lane tid & 7 for every f of this thread
        for (int f = tid; f < plan.nw[i]; f += NT) {
          int G = 0;
          if (plan.kind[i] == NARROW) {
            for (int b = 0; b < NEB_NB; b++) G += __ldg((const int16_t *)(rows + rb[b] + plan.at[i] + 2 * f));
          } else {
            for (int b = 0; b < NEB_NB; b++) G += __ldg((const int32_t *)(rows + rb[b] + plan.at[i] + 4 * f));
          }
          const int cg = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
          acc += (uint32_t)cg ^ ((uint32_t)f + base);
        }
        lane[tid & 7] += acc;
      }
    }
  }
  // One reduction per warp instead of 256 shared-memory atomics per lane.
  // Addition is modulo 2^32, so changing the accumulation order is safe.
  {
    const int warp = tid >> 5;
    for (int k = 0; k < 8; k++) {
      const uint32_t v = warp_sum(lane[k]);
      if (!(tid & 31)) wsum[k][warp] = v;
    }
    __syncthreads();
    if (!tid) {
      for (int k = 0; k < 8; k++) {
        uint32_t v = 0;
        for (int w = 0; w < NT / 32; w++) v += wsum[k][w];
        lanes[k] = v + plan.linear_zero[k] + (Mode >= 3 && NEB2T_LTAB ? lsum[k] : 0u);
      }
    }
  }
  if (tid == 0) {
    uint32_t blk[16], t[8];
    if (Mode == 1 || Mode >= 5) {
      for (int i = 0; i < 8; ++i) digests[8 * (size_t)blockIdx.x + i] = lanes[i];
      return;
    }
    if (Mode >= 2 && Mode <= 4) {
      uint32_t combined_cv[8];
      const uint32_t *other = Mode == 2 ? digests + 8 * blockIdx.x : odig + 8 * (size_t)__ldg(&list[2 * blockIdx.x + 1]);
      for (int i = 0; i < 8; ++i) {
        const uint32_t o = Mode == 2 ? other[i] : __ldg(&other[i]);
        blk[i] = Mode == 3 ? lanes[i] : o;
        blk[8 + i] = Mode == 3 ? o : lanes[i];
      }
      blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START, combined_cv);
      uint32_t tail[16] = {};
      for (int i = 0; i < 8; ++i) tail[i] = key[i];
      blake3_compress(combined_cv, tail, 0, 32, BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
    } else {
      for (int i = 0; i < 8; ++i) { blk[i] = lanes[i]; blk[8 + i] = key[i]; }
      blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
    }
    bool ok = true;
    for (int k = 7; k >= 0; k--) {
      if (t[k] != bound[k]) { ok = t[k] < bound[k]; break; }
    }
    if (ok) {
      const uint32_t at = atomicAdd(hits, 1u);
      if (at < max_hits) hits[1 + at] = nonce;
    }
  }
}

// Sparse scan. Many samples of a trained model have an all-zero gradient, and a zero entry adds the constant
// 0 ^ (f + base) to the digest, so the digest of an attempt depends only on its active draws (samples with a non-zero
// gradient). With none it is the zero digest dig[n], with one it is that sample's own digest dig[s], both built with
// the table. Every evaluated attempt has the same chance (the ticket is a BLAKE3 of digest and key), so this kernel
// evaluates only the attempts with at most one active draw: one thread per nonce, key + ChaCha8 + 16 bitmap lookups,
// one more BLAKE3 when selected. evald counts the evaluated attempts. DUMP writes nonce and ticket of every selected
// attempt instead of comparing (self-test).
template <bool DUMP>
__global__ void __launch_bounds__(256) sparse_kernel(const uint32_t *__restrict__ flags, const uint32_t *__restrict__ dig,
                                                     uint32_t n, const uint32_t *__restrict__ h0, uint32_t start,
                                                     uint32_t count, const uint32_t *__restrict__ bound, uint32_t *hits,
                                                     uint32_t max_hits, const uint32_t *__restrict__ cv, uint32_t *evald) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  bool sel = false;
  uint32_t k[8];
  uint32_t sidx = n;
  const uint32_t nonce = start + g;
  if (g < count) {
    uint32_t b1[16] = { __ldg(&h0[16]), __ldg(&h0[17]), __ldg(&h0[18]), nonce };
    uint32_t c[8], u[16];
#pragma unroll
    for (int i = 0; i < 8; i++) c[i] = __ldg(&cv[i]);
    blake3_compress(c, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
    chacha8_block(k, u, 0);
    int na = 0;
#pragma unroll
    for (int j = 0; j < NEB_NB; j++) {
      const uint32_t s = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
      if ((__ldg(&flags[s >> 5]) >> (s & 31)) & 1u) { na++; sidx = s; }
    }
    sel = na <= 1;
  }
  const uint32_t ball = __ballot_sync(0xffffffffu, sel);
  if ((threadIdx.x & 31) == 0 && ball) atomicAdd(evald, (uint32_t)__popc(ball));
  if (!sel) return;
  uint32_t blk[16], t[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { blk[i] = __ldg(&dig[8 * sidx + i]); blk[8 + i] = k[i]; }
  blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START | BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
  if (DUMP) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) {
      hits[1 + at] = nonce;
      for (int i = 0; i < 8; i++) hits[1 + max_hits + 8 * at + i] = t[i];
    }
    return;
  }
  bool ok = true;
  for (int i = 7; i >= 0; i--) {
    const uint32_t b = __ldg(&bound[i]);
    if (t[i] != b) { ok = t[i] < b; break; }
  }
  if (ok) {
    const uint32_t at = atomicAdd(hits, 1u);
    if (at < max_hits) hits[1 + at] = nonce;
  }
}

// Digest index of a model's two active draws a, b once its pair digests are built (build_pairs): after the zero digest
// n, pair rb (rb + 1) / 2 + ra of the active-sample ranks ra <= rb.
__device__ __forceinline__ uint32_t pair_slot(const uint32_t *__restrict__ rk, uint32_t n, uint32_t a, uint32_t b) {
  uint32_t ra = __ldg(&rk[a]), rb = __ldg(&rk[b]);
  if (ra > rb) { const uint32_t t = ra; ra = rb; rb = t; }
  return n + 1 + rb * (rb + 1) / 2 + ra;
}

// Combined sparse scan (NEB 1.1.0). The digest of each model depends only on its own active draws, so a key whose
// two draw sets hold at most one active sample each (two where that model's pair digests are built: rk0 / rk1, the
// active-sample ranks, non-null) needs no table walk, and a key with one such slot needs only the
// other model's walk. One thread per nonce: key, ChaCha8 blocks 0 and 1, 2 x 16 bitmap lookups. Both slots sparse:
// ticket BLAKE3(dig0[s0] || dig1[s1] || key) here; only slot 1 sparse: {nonce, s1} to list a (walk model 0, mode 3);
// only slot 0 sparse: {nonce, s0} to list b (walk model 1, mode 4), with the key and the walked model's 16 draws in
// ka / kb; else skipped. A walk is listed only when the walked
// model has at most kmax0 / kmax1 active draws (combined_kmax): nonces are free, so the cheap walks are taken. A list entry past cap is dropped
// (not evaluated); evald counts the direct tickets plus the listed entries. Every evaluated attempt is a full ticket.
__global__ void __launch_bounds__(256) csparse_kernel(const uint32_t *__restrict__ f0, const uint32_t *__restrict__ dg0,
                                                      uint32_t n0, const uint32_t *__restrict__ f1,
                                                      const uint32_t *__restrict__ dg1, uint32_t n1,
                                                      const uint32_t *__restrict__ h0, uint32_t start, uint32_t count,
                                                      const uint32_t *__restrict__ bound, uint32_t *hits,
                                                      uint32_t max_hits, const uint32_t *__restrict__ cv,
                                                      uint32_t *evald, uint32_t *la, uint32_t *lb, uint32_t *lcount,
                                                      uint32_t cap, int kmax0, int kmax1, uint32_t *ka, uint32_t *kb,
                                                      const uint32_t *__restrict__ rk0, const uint32_t *__restrict__ rk1) {
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  bool ev = false;
  if (g < count) {
    const uint32_t nonce = start + g;
    uint32_t b1[16] = { __ldg(&h0[16]), __ldg(&h0[17]), __ldg(&h0[18]), nonce };
    uint32_t c[8], k[8], u[16];
#pragma unroll
    for (int i = 0; i < 8; i++) c[i] = __ldg(&cv[i]);
    blake3_compress(c, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
    int na0 = 0, na1 = 0;
    uint32_t s0 = n0, s1 = n1, t0 = n0, t1 = n1;  // the last two active draws of each model
    chacha8_block(k, u, 0);
#pragma unroll
    for (int j = 0; j < NEB_NB; j++) {
      const uint32_t s = (uint32_t)(((unsigned long long)u[j] * n0) >> 32);
      if ((__ldg(&f0[s >> 5]) >> (s & 31)) & 1u) { na0++; t0 = s0; s0 = s; }
    }
    chacha8_block(k, u, 1);
#pragma unroll
    for (int j = 0; j < NEB_NB; j++) {
      const uint32_t s = (uint32_t)(((unsigned long long)u[j] * n1) >> 32);
      if ((__ldg(&f1[s >> 5]) >> (s & 31)) & 1u) { na1++; t1 = s1; s1 = s; }
    }
    // dir0 / dir1: the model's digest is precomputed, s0 / s1 its index
    const bool dir0 = na0 <= 1 || (na0 == 2 && rk0), dir1 = na1 <= 1 || (na1 == 2 && rk1);
    if (na0 == 2 && rk0) s0 = pair_slot(rk0, n0, s0, t0);
    if (na1 == 2 && rk1) s1 = pair_slot(rk1, n1, s1, t1);
    if (dir0 && dir1) {
      ev = true;
      uint32_t blk[16], mid[8], t[8];
#pragma unroll
      for (int i = 0; i < 8; i++) { blk[i] = __ldg(&dg0[8 * s0 + i]); blk[8 + i] = __ldg(&dg1[8 * s1 + i]); }
      blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START, mid);
#pragma unroll
      for (int i = 0; i < 16; i++) blk[i] = i < 8 ? k[i] : 0u;
      blake3_compress(mid, blk, 0, 32, BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
      bool ok = true;
      for (int i = 7; i >= 0; i--) {
        const uint32_t b = __ldg(&bound[i]);
        if (t[i] != b) { ok = t[i] < b; break; }
      }
      if (ok) {
        const uint32_t at = atomicAdd(hits, 1u);
        if (at < max_hits) hits[1 + at] = nonce;
      }
    } else if ((dir1 && na0 <= kmax0) || (dir0 && na1 <= kmax1)) {
      const bool a = dir1 && na0 <= kmax0;  // slot 1 precomputed: walk model 0
      const uint32_t at = atomicAdd(&lcount[a ? 0 : 1], 1u);
      if (at < cap) {
        uint32_t *l = a ? la : lb;
        l[2 * at] = nonce;
        l[2 * at + 1] = a ? s1 : s0;
        // the walk's key and draws (ka / kb: 24 words per entry), so the walk does not recompute them
        uint32_t *x = (a ? ka : kb) + 24 * (size_t)at;
        const uint32_t n = a ? n0 : n1;
        chacha8_block(k, u, a ? 0 : 1);
#pragma unroll
        for (int i = 0; i < 8; i++) x[i] = k[i];
#pragma unroll
        for (int j = 0; j < NEB_NB; j++) x[8 + j] = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
        ev = true;
      }
    }
  }
  const uint32_t ball = __ballot_sync(0xffffffffu, ev);
  if ((threadIdx.x & 31) == 0 && ball) atomicAdd(evald, (uint32_t)__popc(ball));
}

// The 16 draws of one model from ChaCha8 block blk of the key: na = active draws, s / t = the last two active ones.
__device__ __forceinline__ void csparse_draws(const uint32_t *k, int blk, const uint32_t *__restrict__ f, uint32_t n,
                                              int &na, uint32_t &s, uint32_t &t) {
  uint32_t u[16];
  chacha8_block(k, u, blk);
#pragma unroll
  for (int j = 0; j < NEB_NB; j++) {
    const uint32_t x = (uint32_t)(((unsigned long long)u[j] * n) >> 32);
    if ((__ldg(&f[x >> 5]) >> (x & 31)) & 1u) { na++; t = s; s = x; }
  }
}

// As csparse_draws, also keeping the third-last active draw u (triple digests).
__device__ __forceinline__ void csparse_draws3(const uint32_t *k, int blk, const uint32_t *__restrict__ f, uint32_t n,
                                               int &na, uint32_t &s, uint32_t &t, uint32_t &u) {
  uint32_t w[16];
  chacha8_block(k, w, blk);
#pragma unroll
  for (int j = 0; j < NEB_NB; j++) {
    const uint32_t x = (uint32_t)(((unsigned long long)w[j] * n) >> 32);
    if ((__ldg(&f[x >> 5]) >> (x & 31)) & 1u) { na++; u = t; t = s; s = x; }
  }
}
// Digest index of a model's three active draws once its triple digests are built (build_triples): tb (the first
// triple's index) + rc (rc + 1) (rc + 2) / 6 + rb (rb + 1) / 2 + ra of the sorted active-sample ranks.
__device__ __forceinline__ uint32_t triple_slot(const uint32_t *__restrict__ rk, uint32_t tb, uint32_t a, uint32_t b,
                                                uint32_t c) {
  uint32_t x = __ldg(&rk[a]), y = __ldg(&rk[b]), z = __ldg(&rk[c]), t;
  if (x > y) { t = x; x = y; y = t; }
  if (y > z) { t = y; y = z; z = t; }
  if (x > y) { t = x; x = y; y = t; }
  return tb + z * (z + 1) * (z + 2) / 6 + y * (y + 1) / 2 + x;
}

// Combined sparse scan without walks (both caps within the precomputed draws): a key is evaluated only when both
// models' digests are precomputed. The model that passes less often (F: model 1 when F1) is drawn first, per thread;
// passing keys queue per warp in shared memory and the other model (S) is drawn for 32 queued keys at a time, so the
// whole warp works on keys that need it (a per-thread early-out only skips when all 32 lanes fail). Each warp takes
// CD_ROUNDS x 32 consecutive nonces. Queue entry: key (8 words), nonce, F's digest index; stored word-major.
#define CD_WARPS 8
#ifndef CD_ROUNDS
#define CD_ROUNDS 4
#endif
#ifndef CD_MINB
#define CD_MINB 3
#endif
#define CD_Q 64
template <bool F1>
__global__ void __launch_bounds__(32 * CD_WARPS, CD_MINB) cdirect_kernel(const uint32_t *__restrict__ f0,
    const uint32_t *__restrict__ dg0, uint32_t n0, const uint32_t *__restrict__ f1, const uint32_t *__restrict__ dg1,
    uint32_t n1, const uint32_t *__restrict__ h0, uint32_t start, uint32_t count, const uint32_t *__restrict__ bound,
    uint32_t *hits, uint32_t max_hits, const uint32_t *__restrict__ cv, uint32_t *evald,
    const uint32_t *__restrict__ rk0, const uint32_t *__restrict__ rk1, const KeyPre kp, uint32_t tb0, uint32_t tb1) {
  __shared__ uint32_t q[CD_WARPS][10][CD_Q];
  const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  uint32_t (*Q)[CD_Q] = q[w];
  const uint32_t *fF = F1 ? f1 : f0, *fS = F1 ? f0 : f1, *rkF = F1 ? rk1 : rk0, *rkS = F1 ? rk0 : rk1;
  const uint32_t nF = F1 ? n1 : n0, nS = F1 ? n0 : n1;
  const uint32_t tbS = F1 ? tb0 : tb1;  // S's first triple digest, 0 = none (only S, the sparser model, gets them)
  const int DF = rkF ? 2 : 1, DS = tbS ? 3 : rkS ? 2 : 1;
  const uint32_t base = (blockIdx.x * CD_WARPS + w) * (CD_ROUNDS * 32);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  // sm_7x+: the plain key compression (the precomputed columns are no faster there)
  uint32_t c[8];
#pragma unroll
  for (int i = 0; i < 8; i++) c[i] = __ldg(&cv[i]);
#endif
  uint32_t qn = 0, nev = 0;  // warp-uniform
  // second stage for queue entry e (valid lanes only): draw S, ticket when it is precomputed too
  auto finish = [&](bool valid, uint32_t e) {
    bool ok = false;
    if (valid) {
      uint32_t k[8];
#pragma unroll
      for (int i = 0; i < 8; i++) k[i] = Q[i][e];
      const uint32_t nonce = Q[8][e], sF = Q[9][e];
      int na = 0;
      uint32_t sS = nS, tS = nS, uS = nS;
      csparse_draws3(k, F1 ? 0 : 1, fS, nS, na, sS, tS, uS);
      if (na <= DS) {
        ok = true;
        if (na == 3) sS = triple_slot(rkS, tbS, sS, tS, uS);
        else if (na == 2) sS = pair_slot(rkS, nS, sS, tS);
        const uint32_t s0 = F1 ? sS : sF, s1 = F1 ? sF : sS;
        uint32_t blk[16], mid[8], t[8];
#pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = __ldg(&dg0[8 * s0 + i]); blk[8 + i] = __ldg(&dg1[8 * s1 + i]); }
        blake3_compress(blake3_iv(), blk, 0, 64, BLAKE3_CHUNK_START, mid);
#pragma unroll
        for (int i = 0; i < 16; i++) blk[i] = i < 8 ? k[i] : 0u;
        blake3_compress(mid, blk, 0, 32, BLAKE3_CHUNK_END | BLAKE3_ROOT, t);
        bool hit = true;
        for (int i = 7; i >= 0; i--) {
          const uint32_t b = __ldg(&bound[i]);
          if (t[i] != b) { hit = t[i] < b; break; }
        }
        if (hit) {
          const uint32_t at = atomicAdd(hits, 1u);
          if (at < max_hits) hits[1 + at] = nonce;
        }
      }
    }
    nev += __popc(__ballot_sync(0xffffffffu, ok));
  };
  for (int r = 0; r < CD_ROUNDS; r++) {
    const uint32_t g = base + r * 32 + lane;
    bool pass = false;
    uint32_t k[8], sF = nF;
    if (g < count) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
      uint32_t b1[16] = { kp.m0, kp.m1, kp.m2, start + g };
      blake3_compress(c, b1, 0, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT, k);
#else
      key_from_pre(kp, start + g, k);
#endif
      int na = 0;
      uint32_t tF = nF;
      csparse_draws(k, F1 ? 1 : 0, fF, nF, na, sF, tF);
      pass = na <= DF;
      if (pass && na == 2) sF = pair_slot(rkF, nF, sF, tF);
    }
    const uint32_t ball = __ballot_sync(0xffffffffu, pass);
    if (pass) {
      const uint32_t e = qn + __popc(ball & ((1u << lane) - 1u));
#pragma unroll
      for (int i = 0; i < 8; i++) Q[i][e] = k[i];
      Q[8][e] = start + g;
      Q[9][e] = sF;
    }
    qn += __popc(ball);
    __syncwarp();
    if (qn >= 32) {
      finish(true, lane);
      __syncwarp();
      // move entries 32 .. qn-1 to the front
      if (lane < qn - 32) {
#pragma unroll
        for (int i = 0; i < 10; i++) Q[i][lane] = Q[i][32 + lane];
      }
      qn -= 32;
      __syncwarp();
    }
  }
  if (qn) finish(lane < qn, lane);
  if (lane == 0 && nev) atomicAdd(evald, nev);
}

// Host side of a scan, shared across handles: one copy per dataset content and one table per (dataset, model), so k
// GPUs build a table once per model change; a handle asking for a model being built waits for that build. Each handle
// uploads its own device copy.
struct HostData {
  int arch;
  uint32_t n;
  std::vector<uint8_t> values, labels;
};
// sparse scan: bit s of flags = sample s has a non-zero gradient; dig = 8 digest words per sample alone, then the
// zero digest at index n
struct HostTable {
  TPlan plan;
  std::vector<uint8_t> rows;
  std::vector<uint32_t> ltab;  // linear outputs table: per sample plan.ltrow words (zero for inactive samples)
  std::vector<uint32_t> flags, dig;
  uint32_t nactive = 0;
};
struct TableEntry {
  std::shared_ptr<const HostData> data;
  std::vector<int8_t> weights;
  std::mutex m;                          // held while the table is built
  std::shared_ptr<const HostTable> t;    // null until built
};

// threads per attempt for the current model, 0 while timing both shapes (attempts and ms per shape THREADS, 32)
struct Tune {
  int threads, warm;
  uint32_t n[2];
  float ms[2];
};
struct neb2t_scan {
  int device, arch;
  uint32_t nactive;  // samples with a non-zero gradient (copy of the shared table's count)
  uint32_t *d_flags, *d_dig, *d_eval;
  size_t dig_words;    // d_dig capacity: 8 (n + 1) words, + 8 per pair once the pair digests are built
  int pairs;           // pair digests of the current model: 0 not built yet, 1 built (in d_dig), -1 not used
  int triples;         // triple digests (after the pairs in d_dig): 0 not decided yet, 1 built, -1 not used (size),
                       // -2 not the sparser model of the pair
  uint32_t tri_base;   // digest index of the first triple
  uint32_t *d_ltab;    // linear outputs table of the current model (HostTable::ltab)
  size_t ltab_words;
  uint32_t *d_rank, *d_act;  // pair digests: rank of each active sample (n); an inactive sample, then the active ones
  bool sm6x;           // compute capability 6.x: selects the walk cost constants
  // launch-shape timing: [0] table walks, [1] combined sparse walks, whose few active draws favour 32 threads
  Tune tune[2];
  cudaEvent_t ev[2];
  int pin;             // >= 0: every launch uses that shape (neb2t_scan_pin_shape), untimed
  int kmax_pin;        // > 0: combined sparse cap on the walked model's active draws (neb2t_scan_combined_set_kmax)
  double min_frac;     // combined sparse: least share of nonces to evaluate (a limited nonce space)
  TPlan plan;
  uint32_t n, capacity, max_hits;
  std::shared_ptr<const HostData> data;  // dataset copy, shared by every handle opened on the same content
  std::shared_ptr<TableEntry> table;     // host table of the current model, shared likewise
  uint8_t *d_rows;
  size_t d_rows_bytes;
  uint32_t *d_header, *d_bound, *d_hits, *d_cv;
  uint8_t cached_prefix[64];
  bool prefix_ready;
  uint32_t *d_combined_digests, *d_combined_keys;  // combined table walks: d0 (8 words), key + ChaCha8 block 1 (24)
  uint32_t *d_clist, *d_ccount, *d_ckx;  // combined sparse scan (first handle): lists a and b, 2 x CSPARSE_CAP entries each
};

#define TRY(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return (int)e_; } while (0)

static void make_plan(const neb2_arch *A, const int *wide, const int *narrow8, TPlan *p) {
  memset(p, 0, sizeof *p);
  p->nlayers = A->nlayers;
  int at = 0, sh = 0;
  for (int i = 0; i < A->nlayers; i++) {
    const neb2_layer &L = A->l[i];
    p->nw[i] = L.nw;
    p->cin[i] = L.cin;
    p->cout[i] = L.cout;
    p->at[i] = at;
    if (L.kind == NEB2_LINEAR) {
      p->kind[i] = LINEAR;
      for (int f = 0; f < L.nw; f++)
        p->linear_zero[f & 7] += (uint32_t)f + 7919u * (uint32_t)(i + 1);
      at += L.cout + L.cin;
      p->sh_d[i] = sh; sh += 4 * L.cout;
      p->lt[i] = p->ltrow / 8; p->ltrow += 8 * L.cout;
      p->sh_in[i] = sh; // unused: input words are reloaded per q, not staged
    } else {
      p->kind[i] = wide[i] ? WIDE : (narrow8[i] ? NARROW8 : NARROW);
      at += wide[i] ? 4 * L.nw : (narrow8[i] ? ((L.nw + 3) & ~3) : 2 * L.nw);
    }
    at = (at + 7) & ~7;  // 8-byte aligned layers and rows: the int16 quad path loads 64 bits per sample
  }
  for (int i = 0; i < A->nlayers; i++) {
    const neb2_layer &L = A->l[i];
    p->am[i] = -1;
    if (L.kind == NEB2_LINEAR) continue;
    p->blk[i] = L.cout > 0 ? L.nw / L.cout : L.nw;
    if (L.cout <= 32 && L.cout > 0 && L.nw % L.cout == 0) { p->am[i] = at; at += 4; }
  }
  at = (at + 7) & ~7;
  p->row = at;
  p->shared_words = sh;
}

// Per-sample gradients of one model: the convolution entries as int32 (the table width of each layer is chosen
// afterwards from the range actually seen) and the linear factors (cout errors then cin inputs) as int8.
struct SampleGrads {
  std::vector<int32_t> conv;
  std::vector<int8_t> lin;
  int conv_w = 0, lin_w = 0;
};

// One evaluation of every sample with neb2_sample_table_row of the C reference (neb2_sample_grad without the linear
// gradients, which the row never reads: only their factors), on every host thread, recording the range of each
// convolution layer, so the widths are chosen after a single pass.
static void sample_grads(const HostData &d, const neb2_arch *A, const int8_t *weights, SampleGrads &sg,
                         int32_t lo[NEB2_MAX_LAYERS], int32_t hi[NEB2_MAX_LAYERS]) {
  neb2_model *m = (neb2_model *)calloc(1, sizeof *m);
  m->arch = d.arch;
  memcpy(m->w, weights, (size_t)A->nweights);
  for (int l = 0; l < A->nlayers; l++) {
    if (A->l[l].kind == NEB2_LINEAR) sg.lin_w += A->l[l].cout + A->l[l].cin;
    else sg.conv_w += A->l[l].nw;
  }
  sg.conv.assign((size_t)sg.conv_w * d.n, 0);
  sg.lin.assign((size_t)sg.lin_w * d.n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  std::vector<int32_t> tlo((size_t)nt * NEB2_MAX_LAYERS, 0), thi((size_t)nt * NEB2_MAX_LAYERS, 0);
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      std::vector<int32_t> g(NEB2_MAX_WEIGHTS);
      std::vector<int8_t> fac(2 * NEB2_MAX_WEIGHTS);
      int32_t *mylo = tlo.data() + (size_t)t * NEB2_MAX_LAYERS, *myhi = thi.data() + (size_t)t * NEB2_MAX_LAYERS;
      for (uint32_t i = t; i < d.n; i += nt) {
        neb2_sample_table_row(m, d.values.data() + (size_t)i * A->nin, d.labels[i], g.data(), fac.data());
        int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        int8_t *f = sg.lin.data() + (size_t)i * sg.lin_w;
        const int8_t *fp = fac.data();
        for (int l = 0; l < A->nlayers; l++) {
          const neb2_layer &L = A->l[l];
          if (L.kind == NEB2_LINEAR) {
            memcpy(f, fp, (size_t)(L.cout + L.cin));
            f += L.cout + L.cin;
            fp += L.cout + L.cin;
          } else {
            for (int k = 0; k < L.nw; k++) {
              const int32_t v = g[L.w_off + k];
              c[k] = v;
              if (v < mylo[l]) mylo[l] = v;
              if (v > myhi[l]) myhi[l] = v;
            }
            c += L.nw;
          }
        }
      }
    });
  for (auto &x : th) x.join();
  free(m);
  for (int l = 0; l < NEB2_MAX_LAYERS; l++) {
    lo[l] = hi[l] = 0;
    for (unsigned t = 0; t < nt; t++) {
      lo[l] = std::min(lo[l], tlo[(size_t)t * NEB2_MAX_LAYERS + l]);
      hi[l] = std::max(hi[l], thi[(size_t)t * NEB2_MAX_LAYERS + l]);
    }
  }
}

// Writes the row of every sample in the layout of t.plan from the stored gradients, on every host thread.
static void pack_rows(const HostData &d, HostTable &tb, const neb2_arch *A, const SampleGrads &sg) {
  const TPlan &p = tb.plan;
  tb.rows.assign((size_t)p.row * d.n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t i = t; i < d.n; i += nt) {
        uint8_t *row = tb.rows.data() + (size_t)i * p.row;
        const int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        const int8_t *f = sg.lin.data() + (size_t)i * sg.lin_w;
        for (int l = 0; l < A->nlayers; l++) {
          const neb2_layer &L = A->l[l];
          if (p.kind[l] == LINEAR) {
            memcpy(row + p.at[l], f, (size_t)(L.cout + L.cin));
            f += L.cout + L.cin;
            continue;
          }
          if (p.kind[l] == WIDE) {
            memcpy(row + p.at[l], c, (size_t)4 * L.nw);
          } else if (p.kind[l] == NARROW8) {
            uint8_t *o = row + p.at[l];
            for (int k = 0; k < L.nw; k++) o[k] = (uint8_t)(int8_t)c[k];
          } else {
            int16_t *o = (int16_t *)(row + p.at[l]);
            for (int k = 0; k < L.nw; k++) o[k] = (int16_t)c[k];
          }
          if (p.am[l] >= 0) {
            uint32_t act = 0;
            for (int ch = 0; ch < L.cout; ch++)
              for (int k = 0; k < p.blk[l]; k++)
                if (c[ch * p.blk[l] + k]) { act |= 1u << ch; break; }
            memcpy(row + p.am[l], &act, 4);
          }
          c += L.nw;
        }
      }
    });
  for (auto &x : th) x.join();
}

// Sparse scan tables: the active flag of every sample, the digest of every active sample alone and the zero digest
// (index n), as the reference computes them: lane f & 7, f the flat index in the layer, entry clip(G) ^ (f + 7919 *
// (layer + 1)). An entry of a linear layer is d[o] * x[q].
static void sparse_digests(const HostData &d, HostTable &tb, const neb2_arch *A, const SampleGrads &sg) {
  const uint32_t n = d.n;
  tb.flags.assign((n + 31) / 32, 0u);
  tb.dig.assign((size_t)8 * (n + 1), 0u);
  std::vector<uint8_t> act(n, 0);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  // the digest of one sample, or of the zero gradient (i == n)
  auto digest = [&](uint32_t i, uint32_t *lane) {
    const int32_t *c = i < n ? sg.conv.data() + (size_t)i * sg.conv_w : NULL;
    const int8_t *fa = i < n ? sg.lin.data() + (size_t)i * sg.lin_w : NULL;
    for (int k = 0; k < 8; k++) lane[k] = 0;
    for (int l = 0; l < A->nlayers; l++) {
      const neb2_layer &L = A->l[l];
      const uint32_t base = 7919u * (uint32_t)(l + 1);
      if (L.kind == NEB2_LINEAR) {
        for (int o = 0; o < L.cout; o++)
          for (int q = 0; q < L.cin; q++) {
            const uint32_t f = (uint32_t)(o * L.cin + q);
            int G = fa ? (int)fa[o] * (int)fa[L.cout + q] : 0;
            G = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
            lane[f & 7] += (uint32_t)G ^ (f + base);
          }
        if (fa) fa += L.cout + L.cin;
      } else {
        for (int f = 0; f < L.nw; f++) {
          int G = c ? c[f] : 0;
          G = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
          lane[f & 7] += (uint32_t)G ^ ((uint32_t)f + base);
        }
        if (c) c += L.nw;
      }
    }
  };
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t i = t; i < n; i += nt) {
        const int32_t *c = sg.conv.data() + (size_t)i * sg.conv_w;
        bool a = false;
        for (int k = 0; k < sg.conv_w && !a; k++) a = c[k] != 0;
        const int8_t *fa = sg.lin.data() + (size_t)i * sg.lin_w;
        for (int l = 0; l < A->nlayers && !a; l++) {
          const neb2_layer &L = A->l[l];
          if (L.kind != NEB2_LINEAR) continue;
          bool dz = false, xz = false;
          for (int o = 0; o < L.cout; o++) dz |= fa[o] != 0;
          for (int q = 0; q < L.cin; q++) xz |= fa[L.cout + q] != 0;
          a = dz && xz;
          fa += L.cout + L.cin;
        }
        act[i] = a;
        if (a) digest(i, &tb.dig[(size_t)8 * i]);
      }
    });
  for (auto &x : th) x.join();
  digest(n, &tb.dig[(size_t)8 * n]);
  tb.nactive = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (act[i]) { tb.flags[i >> 5] |= 1u << (i & 31); tb.nactive++; }
    else memcpy(&tb.dig[(size_t)8 * i], &tb.dig[(size_t)8 * n], 32);
  }
}

// Linear outputs table: for every active sample s and linear output o, the lane sums of the layer's entries of row o
// with s the only draw contributing to it, d_s[o] x_s[q] clipped, relative to the zero gradient (linear_zero), as the
// walk adds them.
static void lin_tables(const HostData &d, HostTable &tb, const neb2_arch *A, const SampleGrads &sg) {
  const TPlan &p = tb.plan;
  tb.ltab.assign((size_t)p.ltrow * d.n, 0u);
  unsigned nt = std::thread::hardware_concurrency();
  if (nt == 0) nt = 4;
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      for (uint32_t s = t; s < d.n; s += nt) {
        if (!((tb.flags[s >> 5] >> (s & 31)) & 1u)) continue;
        const int8_t *fa = sg.lin.data() + (size_t)s * sg.lin_w;
        for (int l = 0; l < A->nlayers; l++) {
          const neb2_layer &L = A->l[l];
          if (L.kind != NEB2_LINEAR) continue;
          const uint32_t base = 7919u * (uint32_t)(l + 1);
          for (int o = 0; o < L.cout; o++) {
            if (!fa[o]) continue;
            uint32_t *lane = tb.ltab.data() + (size_t)s * p.ltrow + 8 * (p.lt[l] + o);
            for (int q = 0; q < L.cin; q++) {
              const uint32_t f = (uint32_t)(o * L.cin + q);
              int G = (int)fa[o] * (int)fa[L.cout + q];
              G = G < -CLIPV ? -CLIPV : (G > CLIPV ? CLIPV : G);
              lane[f & 7] += ((uint32_t)G ^ (f + base)) - (f + base);
            }
          }
          fa += L.cout + L.cin;
        }
      }
    });
  for (auto &x : th) x.join();
}

static std::shared_ptr<const HostTable> build_host(const HostData &d, const neb2_arch *A, const int8_t *weights) {
  auto tb = std::make_shared<HostTable>();
  SampleGrads sg;
  int32_t lo[NEB2_MAX_LAYERS], hi[NEB2_MAX_LAYERS];
  sample_grads(d, A, weights, sg, lo, hi);
  // narrowest width that holds every entry of the layer: int8 (dp4a path), else int16, else int32
  int wide[NEB2_MAX_LAYERS] = {0}, n8[NEB2_MAX_LAYERS] = {0};
  for (int i = 0; i < A->nlayers; i++) {
    if (A->l[i].kind == NEB2_LINEAR) continue;
    if (lo[i] >= -128 && hi[i] <= 127) n8[i] = 1;
    else if (lo[i] < -32768 || hi[i] > 32767) wide[i] = 1;
  }
  make_plan(A, wide, n8, &tb->plan);
  pack_rows(d, *tb, A, sg);
  sparse_digests(d, *tb, A, sg);
  lin_tables(d, *tb, A, sg);
  return tb;
}

// The caches hold weak references: an entry lives while some handle uses it, so a model nobody mines any more is freed.
static std::mutex g_host_m;
static std::vector<std::weak_ptr<const HostData>> g_host_data;
static std::vector<std::weak_ptr<TableEntry>> g_host_tables;

static std::shared_ptr<const HostData> shared_data(int arch, const uint8_t *values, const uint8_t *labels, uint32_t n,
                                                   size_t nin) {
  std::lock_guard<std::mutex> lk(g_host_m);
  std::shared_ptr<const HostData> d;
  for (size_t i = 0; i < g_host_data.size();) {
    std::shared_ptr<const HostData> x = g_host_data[i].lock();
    if (!x) { g_host_data.erase(g_host_data.begin() + i); continue; }
    if (!d && x->arch == arch && x->n == n && !memcmp(x->values.data(), values, (size_t)n * nin) &&
        !memcmp(x->labels.data(), labels, n))
      d = x;
    i++;
  }
  if (d) return d;
  auto nd = std::make_shared<HostData>();
  nd->arch = arch;
  nd->n = n;
  nd->values.assign(values, values + (size_t)n * nin);
  nd->labels.assign(labels, labels + n);
  g_host_data.push_back(nd);
  return nd;
}

// The table of (d, weights): found or built once; a caller arriving while another builds it waits for that build.
static std::shared_ptr<TableEntry> shared_table(const std::shared_ptr<const HostData> &d, const neb2_arch *A,
                                                const int8_t *weights) {
  std::shared_ptr<TableEntry> e;
  {
    std::lock_guard<std::mutex> lk(g_host_m);
    for (size_t i = 0; i < g_host_tables.size();) {
      std::shared_ptr<TableEntry> x = g_host_tables[i].lock();
      if (!x) { g_host_tables.erase(g_host_tables.begin() + i); continue; }
      if (!e && x->data == d && !memcmp(x->weights.data(), weights, (size_t)A->nweights)) e = x;
      i++;
    }
    if (!e) {
      e = std::make_shared<TableEntry>();
      e->data = d;
      e->weights.assign(weights, weights + A->nweights);
      g_host_tables.push_back(e);
    }
  }
  std::lock_guard<std::mutex> lk(e->m);
  if (!e->t) e->t = build_host(*d, A, weights);
  return e;
}

static int build(neb2t_scan *s, const int8_t *weights) {
  const neb2_arch *A = neb2_arch_get(s->arch);
  // the kernel lists the active outputs of a linear layer in a fixed shared array of 32
  for (int i = 0; i < A->nlayers; i++)
    if (A->l[i].kind == NEB2_LINEAR && A->l[i].cout > 32) return (int)cudaErrorInvalidValue;
  s->table = shared_table(s->data, A, weights);
  const HostTable &tb = *s->table->t;
  s->plan = tb.plan;
  s->nactive = tb.nactive;
  for (Tune &t : s->tune) {
    t.threads = 0;
    t.warm = 1;
    t.n[0] = t.n[1] = 0;
    t.ms[0] = t.ms[1] = 0.f;
  }
  s->pin = -1;
  s->kmax_pin = 0;
  s->min_frac = 0;
  if (tb.rows.size() > UINT32_MAX) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(s->device));
  if (!s->d_flags) TRY(cudaMalloc(&s->d_flags, tb.flags.size() * 4));
  s->pairs = s->triples = 0;
  s->tri_base = 0;
  if (s->dig_words < tb.dig.size()) {
    cudaFree(s->d_dig);
    s->d_dig = NULL;
    s->dig_words = 0;
    TRY(cudaMalloc(&s->d_dig, tb.dig.size() * 4));
    s->dig_words = tb.dig.size();
  }
  TRY(cudaMemcpy(s->d_flags, tb.flags.data(), tb.flags.size() * 4, cudaMemcpyHostToDevice));
  TRY(cudaMemcpy(s->d_dig, tb.dig.data(), tb.dig.size() * 4, cudaMemcpyHostToDevice));
  if (s->ltab_words != tb.ltab.size()) {
    cudaFree(s->d_ltab);
    s->d_ltab = NULL;
    s->ltab_words = 0;
    TRY(cudaMalloc(&s->d_ltab, tb.ltab.size() * 4));
    s->ltab_words = tb.ltab.size();
  }
  TRY(cudaMemcpy(s->d_ltab, tb.ltab.data(), tb.ltab.size() * 4, cudaMemcpyHostToDevice));
  if (tb.rows.size() != s->d_rows_bytes) {
    cudaFree(s->d_rows);
    s->d_rows = NULL;
    TRY(cudaMalloc(&s->d_rows, tb.rows.size()));
    s->d_rows_bytes = tb.rows.size();
  }
  return (int)cudaMemcpy(s->d_rows, tb.rows.data(), tb.rows.size(), cudaMemcpyHostToDevice);
}

extern "C" {

int neb2t_scan_open(int device, int arch, const uint8_t *values, const uint8_t *labels, uint32_t n, const int8_t *weights,
                   uint32_t capacity, uint32_t max_hits, neb2t_scan **out) {
  const neb2_arch *A = neb2_arch_get(arch);
  if (!A || n == 0 || capacity == 0 || max_hits == 0) return (int)cudaErrorInvalidValue;
  neb2t_scan *s = new neb2t_scan();
  s->device = device;
  s->arch = arch;
  s->n = n;
  s->capacity = capacity;
  s->max_hits = max_hits;
  s->data = shared_data(arch, values, labels, n, (size_t)A->nin);
  s->d_rows = NULL;
  s->d_rows_bytes = 0;
  s->d_header = s->d_bound = s->d_hits = NULL;
  s->d_cv = NULL;
  s->d_flags = s->d_dig = s->d_eval = s->d_rank = s->d_act = s->d_ltab = NULL;
  s->ltab_words = 0;
  s->dig_words = 0;
  s->pairs = s->triples = 0;
  s->tri_base = 0;
  s->d_combined_digests = s->d_combined_keys = s->d_clist = s->d_ccount = s->d_ckx = NULL;
  s->nactive = 0;
  s->ev[0] = s->ev[1] = NULL;
  memset(&s->plan, 0, sizeof s->plan);
  cudaError_t e = cudaSetDevice(device);
  int major = 0;
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  s->sm6x = major == 6;
  if (e == cudaSuccess) e = cudaEventCreate(&s->ev[0]);
  if (e == cudaSuccess) e = cudaEventCreate(&s->ev[1]);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_header, 80);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_cv, 32);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_bound, 32);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_hits, ((size_t)max_hits + 1) * 4);
  if (e == cudaSuccess) e = cudaMalloc(&s->d_eval, 4);
  int st = (int)e;
  if (st == 0) st = build(s, weights);
  if (st != 0) {
    neb2t_scan_close(s);
    return st;
  }
  *out = s;
  return 0;
}

int neb2t_scan_set_model(neb2t_scan *s, const int8_t *weights) { return build(s, weights); }

// header, its BLAKE3 prefix (cached), the bound and a cleared hit count
static int upload_job(neb2t_scan *s, const uint8_t *header, const uint8_t *bound) {
  TRY(cudaSetDevice(s->device));
  TRY(cudaMemcpy(s->d_header, header, 80, cudaMemcpyHostToDevice));
  if (!s->prefix_ready || memcmp(s->cached_prefix, header, 64) != 0) {
    header_prefix<<<1, 1>>>(s->d_header, s->d_cv);
    TRY(cudaGetLastError());
    memcpy(s->cached_prefix, header, 64);
    s->prefix_ready = true;
  }
  if (bound) TRY(cudaMemcpy(s->d_bound, bound, 32, cudaMemcpyHostToDevice));
  TRY(cudaMemset(s->d_hits, 0, 4));
  return 0;
}

#define SPARSE_CHUNK (1u << 22)  // nonces per sparse launch

int neb2t_scan_run_sparse(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                          uint32_t *hits, uint32_t *nhits, uint32_t *evaluated) {
  if (count == 0) return (int)cudaErrorInvalidValue;
  const int st = upload_job(s, header, bound);
  if (st) return st;
  TRY(cudaMemset(s->d_eval, 0, 4));
  for (uint32_t done = 0; done < count;) {
    const uint32_t part = count - done < SPARSE_CHUNK ? count - done : SPARSE_CHUNK;
    sparse_kernel<false><<<(part + 255) / 256, 256>>>(s->d_flags, s->d_dig, s->n, s->d_header, start + done, part,
                                                      s->d_bound, s->d_hits, s->max_hits, s->d_cv, s->d_eval);
    TRY(cudaGetLastError());
    done += part;
  }
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, s->d_hits, 4, cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(evaluated, s->d_eval, 4, cudaMemcpyDeviceToHost));
  const uint32_t copied = found < s->max_hits ? found : s->max_hits;  // the kernels store at most max_hits
  if (copied) TRY(cudaMemcpy(hits, s->d_hits + 1, (size_t)copied * 4, cudaMemcpyDeviceToHost));
  *nhits = copied;
  return 0;
}

int neb2t_scan_sparse_dump(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, uint32_t max,
                           uint32_t *nonces, uint8_t *tickets, uint32_t *ndump) {
  if (count == 0 || max == 0) return (int)cudaErrorInvalidValue;
  const int st = upload_job(s, header, NULL);
  if (st) return st;
  uint32_t *d = NULL;
  TRY(cudaMalloc(&d, ((size_t)9 * max + 1) * 4));
  cudaError_t e = cudaMemset(d, 0, 4);
  if (e == cudaSuccess) e = cudaMemset(s->d_eval, 0, 4);
  if (e == cudaSuccess) {
    sparse_kernel<true><<<(count + 255) / 256, 256>>>(s->d_flags, s->d_dig, s->n, s->d_header, start, count, s->d_bound,
                                                      d, max, s->d_cv, s->d_eval);
    e = cudaGetLastError();
  }
  uint32_t found = 0;
  if (e == cudaSuccess) e = cudaMemcpy(&found, d, 4, cudaMemcpyDeviceToHost);
  if (found > max) found = max;
  if (e == cudaSuccess && found) e = cudaMemcpy(nonces, d + 1, (size_t)found * 4, cudaMemcpyDeviceToHost);
  if (e == cudaSuccess && found) e = cudaMemcpy(tickets, d + 1 + max, (size_t)found * 32, cudaMemcpyDeviceToHost);
  cudaFree(d);
  *ndump = found;
  return (int)e;
}

uint32_t neb2t_scan_active(const neb2t_scan *s) { return s->nactive; }

// launch shape of a handle (1 = 32 threads per attempt): pinned, chosen, or while timing the less timed one. Every
// launch on the handle's table (modes 0-4) of at least TUNE_MIN attempts is timed until the choice is made.
static int shape_of(const neb2t_scan *s, int w = 0) {
  const Tune &t = s->tune[w];
  return s->pin >= 0 ? s->pin : t.threads ? (t.threads == 32) : (t.n[1] < t.n[0]);
}
static bool tune_timed(const neb2t_scan *s, uint32_t part, int w = 0) {
  return s->pin < 0 && s->tune[w].threads == 0 && part >= TUNE_MIN;
}
static int tune_end(neb2t_scan *s, int k, uint32_t part, int w = 0) {
  Tune &t = s->tune[w];
  float ms = 0.f;
  TRY(cudaEventRecord(s->ev[1]));
  TRY(cudaEventSynchronize(s->ev[1]));
  TRY(cudaEventElapsedTime(&ms, s->ev[0], s->ev[1]));
  if (t.warm) {
    t.warm = 0;
    return 0;
  }
  t.ms[k] += ms;
  t.n[k] += part;
  if (t.n[0] >= TUNE_ATTEMPTS && t.n[1] >= TUNE_ATTEMPTS)
    t.threads = t.ms[1] / t.n[1] < t.ms[0] / t.n[0] ? 32 : THREADS;
  return 0;
}

int neb2t_scan_run(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound, uint32_t *hits,
                  uint32_t *nhits) {
  if (count == 0 || count > s->capacity) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(s->device));
  TRY(cudaMemcpyToSymbol(P, &s->plan, sizeof s->plan));
  const int st = upload_job(s, header, bound);
  if (st) return st;
  for (uint32_t done = 0; done < count; done += CHUNK) {
    const uint32_t part = count - done < CHUNK ? count - done : CHUNK;
    const size_t shm = (size_t)s->plan.shared_words * 4;
    const bool timed = tune_timed(s, part);
    const int k = shape_of(s);
    if (timed) TRY(cudaEventRecord(s->ev[0]));
    if (k)
      table_kernel<32><<<part, 32, shm>>>(s->d_rows, s->n, s->d_header, start + done, s->d_bound, s->d_hits,
                                          s->max_hits, s->d_cv);
    else
      table_kernel<THREADS><<<part, THREADS, shm>>>(s->d_rows, s->n, s->d_header, start + done, s->d_bound, s->d_hits,
                                                    s->max_hits, s->d_cv);
    TRY(cudaGetLastError());
    if (timed) {
      const int st = tune_end(s, k, part);
      if (st) return st;
    }
  }
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, s->d_hits, 4, cudaMemcpyDeviceToHost));
  const uint32_t copied = found < s->max_hits ? found : s->max_hits;  // the kernels store at most max_hits
  if (copied) TRY(cudaMemcpy(hits, s->d_hits + 1, (size_t)copied * 4, cudaMemcpyDeviceToHost));
  *nhits = copied;
  return 0;
}

int neb2t_scan_combined(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                        uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits) {
  if (!count || count > first->capacity || count > second->capacity || first->device != second->device)
    return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(first->device));
  if (!first->d_combined_digests)
    TRY(cudaMalloc(&first->d_combined_digests, (size_t)first->capacity * 32));
  if (!first->d_combined_keys)
    TRY(cudaMalloc(&first->d_combined_keys, (size_t)first->capacity * 96));
  uint32_t *const keys = first->d_combined_keys;
  // both banks on every call, as neb2t_scan_run does with P: another pair (or a model change) may have used them
  TRY(cudaMemcpyToSymbol(PC, &first->plan, sizeof(TPlan), 0));
  TRY(cudaMemcpyToSymbol(PC, &second->plan, sizeof(TPlan), sizeof(TPlan)));
  const int st = upload_job(second, header, bound);
  if (st) return st;
  for (uint32_t done = 0; done < count; done += CHUNK) {
    const uint32_t part = count - done < CHUNK ? count - done : CHUNK;
    const size_t shm0 = (size_t)first->plan.shared_words * 4;
    const size_t shm1 = (size_t)second->plan.shared_words * 4;
    // each launch walks one handle's table: it feeds that handle's shape measurement as neb2t_scan_run does
    const int warp0 = shape_of(first), warp1 = shape_of(second);
    const bool timed0 = tune_timed(first, part), timed1 = tune_timed(second, part);
    uint32_t *digests = first->d_combined_digests;
    if (timed0) TRY(cudaEventRecord(first->ev[0]));
    if (warp0)
      table_kernel<32, 1><<<part, 32, shm0>>>(first->d_rows, first->n, second->d_header, start + done,
          nullptr, nullptr, 0, second->d_cv, digests, nullptr, nullptr, keys);
    else
      table_kernel<THREADS, 1><<<part, THREADS, shm0>>>(first->d_rows, first->n, second->d_header, start + done,
          nullptr, nullptr, 0, second->d_cv, digests, nullptr, nullptr, keys);
    TRY(cudaGetLastError());
    if (timed0) {
      const int st = tune_end(first, warp0, part);
      if (st) return st;
    }
    if (timed1) TRY(cudaEventRecord(second->ev[0]));
    if (warp1)
      table_kernel<32, 2><<<part, 32, shm1>>>(second->d_rows, second->n, second->d_header, start + done,
          second->d_bound, second->d_hits, second->max_hits, second->d_cv, digests, nullptr, nullptr, keys);
    else
      table_kernel<THREADS, 2><<<part, THREADS, shm1>>>(second->d_rows, second->n, second->d_header, start + done,
          second->d_bound, second->d_hits, second->max_hits, second->d_cv, digests, nullptr, nullptr, keys);
    TRY(cudaGetLastError());
    if (timed1) {
      const int st = tune_end(second, warp1, part);
      if (st) return st;
    }
  }
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, second->d_hits, sizeof found, cudaMemcpyDeviceToHost));
  const uint32_t copied = found < second->max_hits ? found : second->max_hits;
  if (copied) TRY(cudaMemcpy(hits, second->d_hits + 1, (size_t)copied * sizeof(*hits), cudaMemcpyDeviceToHost));
  *nhits = copied;
  return 0;
}

// Combined sparse scan, see csparse_kernel. Per select launch of up to CSPARSE_CHUNK nonces the list counts are read
// back and the lists walked (mode 3 on the first model, mode 4 on the second). Hits and evaluated attempts accumulate in
// the second handle, as in neb2t_scan_combined.
// Active-draw caps of the combined sparse scan. The 16 draws are uniform with replacement, so a model's active draws
// are Binomial(16, nactive / n). Over the caps (K0, K1) this minimises time per evaluated attempt
// = (select + sum of listed walks) / (direct + listed), with a walk of k active draws costing fixed + per_draw * k ns
// and the select pass select ns per key. The costs below were measured on sm_61 and sm_86 (other archs take the
// sm_86 values); walks with a cap of at most 4 use the FEW kernels. Only the caps that evaluate at least
// first->min_frac of the nonces are considered.
static void combined_kmax(const neb2t_scan *first, const neb2t_scan *second, int *k0, int *k1) {
  double P[2][NEB_NB + 1];
  const neb2t_scan *h[2] = {first, second};
  for (int m = 0; m < 2; m++) {
    const double p = h[m]->n ? (double)h[m]->nactive / h[m]->n : 0.0;
    double c = 1.0;  // binomial coefficient
    for (int k = 0; k <= NEB_NB; k++) {
      P[m][k] = c * pow(p, k) * pow(1.0 - p, NEB_NB - k);
      c = c * (NEB_NB - k) / (k + 1);
    }
  }
  const bool sm6x = first->sm6x;
  const double SELECT_COST = sm6x ? 0.46 : 0.58;
  // caps within the precomputed draws run cdirect_kernel instead (about half the cost per key on both archs)
  const double DIRECT_COST = 0.52 * SELECT_COST;
  auto walk = [sm6x](int k, int cap) {
    return sm6x ? (cap <= 4 ? 59.0 + 5.0 * k : 57.0 + 9.9 * k) : (cap <= 4 ? 78.0 + 4.1 * k : 98.0 + 5.4 * k);
  };
  // a model's digest is precomputed up to D active draws (2 with pair digests)
  const int D0 = first->pairs > 0 ? 2 : 1, D1 = second->pairs > 0 ? 2 : 1;
  double lo0 = 0, lo1 = 0;
  for (int k = 0; k <= D0; k++) lo0 += P[0][k];
  for (int k = 0; k <= D1; k++) lo1 += P[1][k];
  double best = 0;
  *k0 = *k1 = NEB_NB;
  for (int a = 1; a <= NEB_NB; a++)
    for (int b = 1; b <= NEB_NB; b++) {
      double f = lo0 * lo1, t = a <= D0 && b <= D1 ? DIRECT_COST : SELECT_COST;
      for (int k = D0 + 1; k <= a; k++) { f += P[0][k] * lo1; t += P[0][k] * lo1 * walk(k, a); }
      for (int k = D1 + 1; k <= b; k++) { f += P[1][k] * lo0; t += P[1][k] * lo0 * walk(k, b); }
      if (f > 0 && f >= first->min_frac && (best == 0 || t / f < best)) { best = t / f; *k0 = a; *k1 = b; }
    }
  // with triple digests (one model, built by build_triples) the no-walk path also takes that model's 3-draw keys;
  // the walk path does not use them
  const int T0 = first->triples > 0 ? 3 : D0, T1 = second->triples > 0 ? 3 : D1;
  if (T0 > D0 || T1 > D1) {
    double t0 = 0, t1 = 0;
    for (int k = 0; k <= T0; k++) t0 += P[0][k];
    for (int k = 0; k <= T1; k++) t1 += P[1][k];
    const double f = t0 * t1;
    if (f > 0 && f >= first->min_frac && (best == 0 || DIRECT_COST / f < best)) { best = DIRECT_COST / f; *k0 = T0; *k1 = T1; }
  }
  if (first->kmax_pin > 0) *k0 = *k1 = first->kmax_pin;
}
void neb2t_scan_combined_kmax(const neb2t_scan *first, const neb2t_scan *second, int *kmax0, int *kmax1) {
  combined_kmax(first, second, kmax0, kmax1);
}
void neb2t_scan_combined_set_kmax(neb2t_scan *first, int kmax) { first->kmax_pin = kmax; }
void neb2t_scan_combined_set_min_frac(neb2t_scan *first, double frac) { first->min_frac = frac; }

// Pair digests: the digest of every pair of active samples (with repeats), so a key whose draws hold two active samples
// of a model needs no walk of it either (pool models: ~7-15x the keys with both digests precomputed). Stored after the
// zero digest in d_dig, built by mode 5 walks on the first combined sparse scan of a model; not used when the
// table would pass NEB2T_PAIR_BYTES or leave less than NEB2T_PAIR_SPARE of device memory free (the scan then
// precomputes single samples only), nor when every sample is active.
#define NEB2T_PAIR_BYTES (1ull << 30)
#define NEB2T_PAIR_SPARE (512ull << 20)
#define NEB2T_PAIR_LAUNCH (1u << 20)  // pairs per launch
static int build_pairs(neb2t_scan *s) {
  if (s->pairs) return 0;
  s->pairs = -1;
  const HostTable &tb = *s->table->t;
  const uint64_t na = tb.nactive, np = na * (na + 1) / 2;
  if (na < 2 || na >= s->n || np * 32 > NEB2T_PAIR_BYTES) return 0;
  const size_t words = (size_t)8 * (s->n + 1 + np);
  TRY(cudaSetDevice(s->device));
  if (words > s->dig_words) {
    size_t fr = 0, tot = 0;
    TRY(cudaMemGetInfo(&fr, &tot));
    if (fr < words * 4 + NEB2T_PAIR_SPARE) return 0;
    uint32_t *d = NULL;
    if (cudaMalloc(&d, words * 4) != cudaSuccess) {
      cudaGetLastError();
      return 0;
    }
    cudaFree(s->d_dig);
    s->d_dig = d;
    s->dig_words = words;
    TRY(cudaMemcpy(s->d_dig, tb.dig.data(), tb.dig.size() * 4, cudaMemcpyHostToDevice));
  }
  std::vector<uint32_t> rank(s->n, ~0u), act(1 + na);
  uint32_t r = 0;
  act[0] = s->n;
  for (uint32_t i = 0; i < s->n; i++) {
    if ((tb.flags[i >> 5] >> (i & 31)) & 1u) { rank[i] = r; act[1 + r++] = i; }
    else if (act[0] == s->n) act[0] = i;
  }
  if (!s->d_rank) TRY(cudaMalloc(&s->d_rank, (size_t)s->n * 4));
  if (!s->d_act) TRY(cudaMalloc(&s->d_act, (size_t)(s->n + 1) * 4));
  TRY(cudaMemcpy(s->d_rank, rank.data(), (size_t)s->n * 4, cudaMemcpyHostToDevice));
  TRY(cudaMemcpy(s->d_act, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
  TRY(cudaMemcpyToSymbol(PC, &s->plan, sizeof(TPlan), 0));
  const size_t shm = (size_t)s->plan.shared_words * 4;
  for (uint64_t p = 0; p < np; p += NEB2T_PAIR_LAUNCH) {
    const uint32_t cnt = (uint32_t)(np - p < NEB2T_PAIR_LAUNCH ? np - p : NEB2T_PAIR_LAUNCH);
    table_kernel<32, 5, true><<<cnt, 32, shm>>>(s->d_rows, s->n, nullptr, (uint32_t)p, nullptr, nullptr, 0, nullptr,
                                                s->d_dig + 8 * ((size_t)s->n + 1 + p), nullptr, nullptr, s->d_act, s->d_ltab);
    TRY(cudaGetLastError());
  }
  TRY(cudaDeviceSynchronize());
  s->pairs = 1;
  return 0;
}
// Triple digests: every unordered triple of active samples (with repeats) of the sparser model, after its pairs in
// d_dig, so the no-walk scan (cdirect_kernel) also takes keys with three of its draws active. Built by mode 6 walks
// with the pairs; not used past NEB2T_TRI_BYTES (~580 active samples) or without NEB2T_PAIR_SPARE free.
#define NEB2T_TRI_BYTES (1ull << 30)
static int build_triples(neb2t_scan *s) {
  if (s->triples) return 0;
  s->triples = -1;
  if (s->pairs <= 0) return 0;
  const uint64_t na = s->table->t->nactive, np = na * (na + 1) / 2, nt = na * (na + 1) * (na + 2) / 6;
  if (na < 3 || nt * 32 > NEB2T_TRI_BYTES) return 0;
  const size_t base = (size_t)s->n + 1 + np, words = 8 * (base + nt);
  if (base + nt > UINT32_MAX / 8) return 0;
  TRY(cudaSetDevice(s->device));
  if (words > s->dig_words) {
    size_t fr = 0, tot = 0;
    TRY(cudaMemGetInfo(&fr, &tot));
    if (fr < words * 4 + NEB2T_PAIR_SPARE) return 0;
    uint32_t *d = NULL;
    if (cudaMalloc(&d, words * 4) != cudaSuccess) {
      cudaGetLastError();
      return 0;
    }
    TRY(cudaMemcpy(d, s->d_dig, 8 * base * 4, cudaMemcpyDeviceToDevice));
    cudaFree(s->d_dig);
    s->d_dig = d;
    s->dig_words = words;
  }
  TRY(cudaMemcpyToSymbol(PC, &s->plan, sizeof(TPlan), 0));
  const size_t shm = (size_t)s->plan.shared_words * 4;
  for (uint64_t p = 0; p < nt; p += NEB2T_PAIR_LAUNCH) {
    const uint32_t cnt = (uint32_t)(nt - p < NEB2T_PAIR_LAUNCH ? nt - p : NEB2T_PAIR_LAUNCH);
    table_kernel<32, 6, true><<<cnt, 32, shm>>>(s->d_rows, s->n, nullptr, (uint32_t)p, nullptr, nullptr, 0, nullptr,
                                                s->d_dig + 8 * (base + p), nullptr, nullptr, s->d_act, s->d_ltab);
    TRY(cudaGetLastError());
  }
  TRY(cudaDeviceSynchronize());
  s->tri_base = (uint32_t)base;
  s->triples = 1;
  return 0;
}
// the model with the smaller share of active samples (cdirect_kernel draws it second)
static bool second_is_denser(const neb2t_scan *first, const neb2t_scan *second) {
  return (double)second->nactive * first->n > (double)first->nactive * second->n;
}
int neb2t_scan_combined_prepare(neb2t_scan *first, neb2t_scan *second) {
  int st = build_pairs(first);
  if (!st) st = build_pairs(second);
  if (st) return st;
  neb2t_scan *sp = second_is_denser(first, second) ? first : second, *dn = sp == first ? second : first;
  if (dn->triples >= 0) dn->triples = -2;  // not the sparser model: no triples (rebuilt if it becomes the sparser)
  if (sp->triples == -2) sp->triples = 0;
  return build_triples(sp);
}
int neb2t_scan_direct_draws(const neb2t_scan *s) { return s->triples > 0 ? 3 : s->pairs > 0 ? 2 : 1; }

#define NEB2T_WALK_KX 1  // the walk takes key + draws from the select pass
#define CSPARSE_CHUNK (1u << 21)
// entries per list and launch: a quarter of a chunk (the capped scan lists ~4-15 % of keys; uncapped ~40 % would drop
// some, which only leaves those nonces unevaluated). Each entry also holds 24 words of key + draws: 2 x 48 MB.
#define CSPARSE_CAP   (1u << 19)
int neb2t_scan_combined_sparse(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                               uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits, uint32_t *evaluated) {
  if (!count || first->device != second->device) return (int)cudaErrorInvalidValue;
  TRY(cudaSetDevice(first->device));
  {
    const int st = neb2t_scan_combined_prepare(first, second);
    if (st) return st;
  }
  if (!first->d_clist) TRY(cudaMalloc(&first->d_clist, (size_t)4 * CSPARSE_CAP * sizeof(uint32_t)));
  if (!first->d_ccount) TRY(cudaMalloc(&first->d_ccount, 2 * sizeof(uint32_t)));
  if (!first->d_ckx) TRY(cudaMalloc(&first->d_ckx, (size_t)2 * 24 * CSPARSE_CAP * sizeof(uint32_t)));
  TRY(cudaMemcpyToSymbol(PC, &first->plan, sizeof(TPlan), 0));
  TRY(cudaMemcpyToSymbol(PC, &second->plan, sizeof(TPlan), sizeof(TPlan)));
  const int st = upload_job(second, header, bound);
  if (st) return st;
  TRY(cudaMemset(second->d_eval, 0, 4));
  uint32_t *la = first->d_clist, *lb = first->d_clist + 2 * CSPARSE_CAP;
  uint32_t *ka = first->d_ckx, *kb = first->d_ckx + 24 * (size_t)CSPARSE_CAP;
  const size_t shm0 = (size_t)first->plan.shared_words * 4, shm1 = (size_t)second->plan.shared_words * 4;
  int kmax0, kmax1;
  combined_kmax(first, second, &kmax0, &kmax1);
  const uint32_t *rk0 = first->pairs > 0 ? first->d_rank : nullptr, *rk1 = second->pairs > 0 ? second->d_rank : nullptr;
  // no walks (both caps within the precomputed draws): the compacting kernel, no list counts to read back; the model
  // with the smaller share of active samples passes more often, so the other one is drawn first
  const bool direct = kmax0 <= neb2t_scan_direct_draws(first) && kmax1 <= neb2t_scan_direct_draws(second);
  if (direct) {
    KeyPre kp;
    key_pre_host(header, &kp);
    const bool f1 = second_is_denser(first, second);
    const uint32_t tb0 = first->triples > 0 ? first->tri_base : 0, tb1 = second->triples > 0 ? second->tri_base : 0;
    const uint32_t per = CD_WARPS * CD_ROUNDS * 32;
    if (f1)
      cdirect_kernel<true><<<(count + per - 1) / per, 32 * CD_WARPS>>>(first->d_flags, first->d_dig, first->n,
          second->d_flags, second->d_dig, second->n, second->d_header, start, count, second->d_bound, second->d_hits,
          second->max_hits, second->d_cv, second->d_eval, rk0, rk1, kp, tb0, tb1);
    else
      cdirect_kernel<false><<<(count + per - 1) / per, 32 * CD_WARPS>>>(first->d_flags, first->d_dig, first->n,
          second->d_flags, second->d_dig, second->n, second->d_header, start, count, second->d_bound, second->d_hits,
          second->max_hits, second->d_cv, second->d_eval, rk0, rk1, kp, tb0, tb1);
    TRY(cudaGetLastError());
  }
  for (uint32_t done = direct ? count : 0; done < count;) {
    const uint32_t part = count - done < CSPARSE_CHUNK ? count - done : CSPARSE_CHUNK;
    TRY(cudaMemset(first->d_ccount, 0, 2 * sizeof(uint32_t)));
    csparse_kernel<<<(part + 255) / 256, 256>>>(first->d_flags, first->d_dig, first->n, second->d_flags, second->d_dig,
                                                 second->n, second->d_header, start + done, part, second->d_bound,
                                                 second->d_hits, second->max_hits, second->d_cv, second->d_eval, la, lb,
                                                 first->d_ccount, CSPARSE_CAP, kmax0, kmax1, ka, kb,
                                                 first->pairs > 0 ? first->d_rank : nullptr,
                                                 second->pairs > 0 ? second->d_rank : nullptr);
    TRY(cudaGetLastError());
    uint32_t nl[2];
    TRY(cudaMemcpy(nl, first->d_ccount, sizeof nl, cudaMemcpyDeviceToHost));
    const uint32_t na = nl[0] < CSPARSE_CAP ? nl[0] : CSPARSE_CAP, nb = nl[1] < CSPARSE_CAP ? nl[1] : CSPARSE_CAP;
    if (na) {
      const int warp0 = shape_of(first, 1);
      const bool timed = tune_timed(first, na, 1);
      if (timed) TRY(cudaEventRecord(first->ev[0]));
      // caps <= 4: the FEW kernel
      const bool few0 = kmax0 <= 4;
      if (few0 && warp0)
        table_kernel<32, 3, true><<<na, 32, shm0>>>(first->d_rows, first->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, la, second->d_dig, ka, first->d_ltab);
      else if (few0)
        table_kernel<THREADS, 3, true><<<na, THREADS, shm0>>>(first->d_rows, first->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, la, second->d_dig, ka, first->d_ltab);
      else if (warp0)
        table_kernel<32, 3><<<na, 32, shm0>>>(first->d_rows, first->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, la, second->d_dig, ka, first->d_ltab);
      else
        table_kernel<THREADS, 3><<<na, THREADS, shm0>>>(first->d_rows, first->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, la, second->d_dig, ka, first->d_ltab);
      TRY(cudaGetLastError());
      if (timed) {
        const int st = tune_end(first, warp0, na, 1);
        if (st) return st;
      }
    }
    if (nb) {
      const int warp1 = shape_of(second, 1);
      const bool timed = tune_timed(second, nb, 1);
      if (timed) TRY(cudaEventRecord(second->ev[0]));
      // caps <= 4: the FEW kernel
      const bool few1 = kmax1 <= 4;
      if (few1 && warp1)
        table_kernel<32, 4, true><<<nb, 32, shm1>>>(second->d_rows, second->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, lb, first->d_dig, kb, second->d_ltab);
      else if (few1)
        table_kernel<THREADS, 4, true><<<nb, THREADS, shm1>>>(second->d_rows, second->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, lb, first->d_dig, kb, second->d_ltab);
      else if (warp1)
        table_kernel<32, 4><<<nb, 32, shm1>>>(second->d_rows, second->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, lb, first->d_dig, kb, second->d_ltab);
      else
        table_kernel<THREADS, 4><<<nb, THREADS, shm1>>>(second->d_rows, second->n, second->d_header, 0, second->d_bound,
            second->d_hits, second->max_hits, second->d_cv, nullptr, lb, first->d_dig, kb, second->d_ltab);
      TRY(cudaGetLastError());
      if (timed) {
        const int st = tune_end(second, warp1, nb, 1);
        if (st) return st;
      }
    }
    done += part;
  }
  uint32_t found = 0;
  TRY(cudaMemcpy(&found, second->d_hits, sizeof found, cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(evaluated, second->d_eval, 4, cudaMemcpyDeviceToHost));
  const uint32_t copied = found < second->max_hits ? found : second->max_hits;
  if (copied) TRY(cudaMemcpy(hits, second->d_hits + 1, (size_t)copied * sizeof(*hits), cudaMemcpyDeviceToHost));
  *nhits = found;
  return 0;
}

// bit s of word s / 32: sample s of the current model has a non-zero gradient
const uint32_t *neb2t_scan_flags(const neb2t_scan *s) { return s->table && s->table->t ? s->table->t->flags.data() : NULL; }

int neb2t_scan_threads(const neb2t_scan *s) { return s->tune[0].threads; }
int neb2t_scan_shapes(const neb2t_scan *) { return 2; }
void neb2t_scan_pin_shape(neb2t_scan *s, int i) { s->pin = i >= 0 && i < neb2t_scan_shapes(s) ? i : -1; }

void neb2t_scan_close(neb2t_scan *s) {
  if (!s) return;
  cudaSetDevice(s->device);
  if (s->ev[0]) cudaEventDestroy(s->ev[0]);
  if (s->ev[1]) cudaEventDestroy(s->ev[1]);
  cudaFree(s->d_rows);
  cudaFree(s->d_header);
  cudaFree(s->d_cv);
  cudaFree(s->d_bound);
  cudaFree(s->d_hits);
  cudaFree(s->d_flags);
  cudaFree(s->d_dig);
  cudaFree(s->d_ltab);
  cudaFree(s->d_rank);
  cudaFree(s->d_act);
  cudaFree(s->d_eval);
  cudaFree(s->d_combined_digests);
  cudaFree(s->d_combined_keys);
  cudaFree(s->d_clist);
  cudaFree(s->d_ccount);
  cudaFree(s->d_ckx);
  delete s;
}

}  // extern "C"
