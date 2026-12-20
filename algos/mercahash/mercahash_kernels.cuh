/*
 * MercaHash V2 kernels and batch launcher. Every phase is sequential within one hash,
 * so parallelism is hashes in flight: init, fill, mix and final run one thread per
 * hash, bind 32 (8 state words x 4 lines, the layout of Mercatura Core's CUDA backend).
 */
#ifndef MERCAHASH_KERNELS_CUH
#define MERCAHASH_KERNELS_CUH

#include <stdint.h>
#include <cuda_runtime.h>
#include "cuda/candidate_report.cuh"

typedef unsigned long long u64;

#define MH_LINE_COUNT    262144u
#define MH_LINE_WORDS    8u
#define MH_LINE_MASK     (MH_LINE_COUNT - 1u)
#define MH_BIND_BLOCKS   4096u
#define MH_MIX_STEPS     16384u
#define MH_FINAL_READS   256u
#define MH_PAD_WORDS     ((size_t)MH_LINE_COUNT * MH_LINE_WORDS)
#ifndef MH_PAD_STRIDE
#define MH_PAD_STRIDE    MH_PAD_WORDS   /* u64 words from one hash's scratchpad to the next */
#endif

#ifndef MH_TPB
#define MH_TPB           16   /* init / fill / mix / final: hashes per block; small blocks spread
                                * the few hundred hashes in flight over every SM */
#endif
#define MH_FILL_CHUNK    65536u
#define MH_BIND_CHUNK    1024u
#ifndef MH_BIND_PF
#define MH_BIND_PF       1      /* bind: load a block's current + ref words before computing */
#endif
#ifndef MH_BIND_HPB
#define MH_BIND_HPB      1      /* bind: hashes (warps) per block */
#endif
#ifndef MH_BIND_SMEM
#define MH_BIND_SMEM     1      /* bind: previous block from shared memory, not DRAM */
#endif
#define MH_MIX_CHUNK     4096u

/* job[0..19] = header (nonce word replaced per hash), job[20..27] = target; one buffer per
 * miner thread, not __constant__, so threads sharing a GPU do not overwrite each other */
#define MH_JOB_WORDS 28

__constant__ u64 c_K[8] = {
	0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL,
	0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL, 0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL,
};
#define K0 0x9E3779B97F4A7C15ULL
#define K1 0xBF58476D1CE4E5B9ULL
#define K2 0x94D049BB133111EBULL
#define K3 0xD6E8FEB86659FD93ULL
#define K4 0xA0761D6478BD642FULL
#define K5 0xE7037ED1A0B428DBULL
#define K6 0x8EBC6AF09C88C6E3ULL
#define K7 0x589965CC75374CC3ULL

/* ROTATION_1 / ROTATION_2 / CHECKPOINT_ROTATION as compile-time selects */
#define R1(j) ((j)==0?13:(j)==1?29:(j)==2?43:(j)==3?57:(j)==4?17:(j)==5?31:(j)==6?47:59)
#define R2(j) ((j)==0?37:(j)==1?53:(j)==2?11:(j)==3?23:(j)==4?41:(j)==5?7:(j)==6?19:61)
#define RC(j) ((j)==0?7:(j)==1?19:(j)==2?31:(j)==3?43:(j)==4?11:(j)==5?23:(j)==6?37:53)
#define KK(j) ((j)==0?K0:(j)==1?K1:(j)==2?K2:(j)==3?K3:(j)==4?K4:(j)==5?K5:(j)==6?K6:K7)

__device__ __forceinline__ u64 rotl(const u64 x, const int r)
{
	return (x << r) | (x >> (64 - r));
}

/* ---------------- SHA3 (FIPS 202), byte-oriented sponge ---------------- */

__device__ __constant__ u64 c_keccak_rc[24] = {
	0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
	0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
	0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
	0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
	0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
	0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

__device__ __noinline__ void mh_keccakf(u64 st[25])
{
	for (int round = 0; round < 24; ++round) {
		u64 bc0, bc1, bc2, bc3, bc4, t;
		bc0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
		bc1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
		bc2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
		bc3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
		bc4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
		t = bc4 ^ rotl(bc1, 1); st[0] ^= t; st[5] ^= t; st[10] ^= t; st[15] ^= t; st[20] ^= t;
		t = bc0 ^ rotl(bc2, 1); st[1] ^= t; st[6] ^= t; st[11] ^= t; st[16] ^= t; st[21] ^= t;
		t = bc1 ^ rotl(bc3, 1); st[2] ^= t; st[7] ^= t; st[12] ^= t; st[17] ^= t; st[22] ^= t;
		t = bc2 ^ rotl(bc4, 1); st[3] ^= t; st[8] ^= t; st[13] ^= t; st[18] ^= t; st[23] ^= t;
		t = bc3 ^ rotl(bc0, 1); st[4] ^= t; st[9] ^= t; st[14] ^= t; st[19] ^= t; st[24] ^= t;

		t = st[1];
		bc0 = st[10]; st[10] = rotl(t, 1); t = bc0;
		bc0 = st[7]; st[7] = rotl(t, 3); t = bc0;
		bc0 = st[11]; st[11] = rotl(t, 6); t = bc0;
		bc0 = st[17]; st[17] = rotl(t, 10); t = bc0;
		bc0 = st[18]; st[18] = rotl(t, 15); t = bc0;
		bc0 = st[3]; st[3] = rotl(t, 21); t = bc0;
		bc0 = st[5]; st[5] = rotl(t, 28); t = bc0;
		bc0 = st[16]; st[16] = rotl(t, 36); t = bc0;
		bc0 = st[8]; st[8] = rotl(t, 45); t = bc0;
		bc0 = st[21]; st[21] = rotl(t, 55); t = bc0;
		bc0 = st[24]; st[24] = rotl(t, 2); t = bc0;
		bc0 = st[4]; st[4] = rotl(t, 14); t = bc0;
		bc0 = st[15]; st[15] = rotl(t, 27); t = bc0;
		bc0 = st[23]; st[23] = rotl(t, 41); t = bc0;
		bc0 = st[19]; st[19] = rotl(t, 56); t = bc0;
		bc0 = st[13]; st[13] = rotl(t, 8); t = bc0;
		bc0 = st[12]; st[12] = rotl(t, 25); t = bc0;
		bc0 = st[2]; st[2] = rotl(t, 43); t = bc0;
		bc0 = st[20]; st[20] = rotl(t, 62); t = bc0;
		bc0 = st[14]; st[14] = rotl(t, 18); t = bc0;
		bc0 = st[22]; st[22] = rotl(t, 39); t = bc0;
		bc0 = st[9]; st[9] = rotl(t, 61); t = bc0;
		bc0 = st[6]; st[6] = rotl(t, 20); t = bc0;
		st[1] = rotl(t, 44);

#pragma unroll
		for (int r = 0; r < 25; r += 5) {
			bc0 = st[r + 0]; bc1 = st[r + 1]; bc2 = st[r + 2]; bc3 = st[r + 3]; bc4 = st[r + 4];
			st[r + 0] = bc0 ^ (~bc1 & bc2);
			st[r + 1] = bc1 ^ (~bc2 & bc3);
			st[r + 2] = bc2 ^ (~bc3 & bc4);
			st[r + 3] = bc3 ^ (~bc4 & bc0);
			st[r + 4] = bc4 ^ (~bc0 & bc1);
		}
		st[0] ^= c_keccak_rc[round];
	}
}

/* the 80 header bytes: job[] with the nonce word replaced, or an explicit header (self-test) */
__device__ __forceinline__ uint32_t mh_header_word(const uint32_t *job, const uint32_t *hdrs, uint32_t id, uint32_t nonce, int k)
{
	if (hdrs) return hdrs[id * 20 + k];
	return (k == 19) ? __byte_perm(nonce, 0, 0x0123) : job[k];   /* be32 nonce */
}

/* SHA3 (rate 72 = SHA3-512, 136 = SHA3-256) of domain || hdr (optional) || LE u64 words;
 * writes the first 64 output bytes. Operands are copies, keeping callers' state in registers. */
__device__ __noinline__ void mh_sha3(const char *domain, const uint32_t *hdr, const u64 *words, int nwords,
	uint32_t rate, u64 out[8])
{
	u64 st[25];
	uint32_t pos = 0;
	for (int i = 0; i < 25; i++) st[i] = 0;
#define MH_ABSORB(byte) { \
		st[pos >> 3] ^= (u64)((byte) & 0xff) << (8 * (pos & 7)); \
		if (++pos == rate) { mh_keccakf(st); pos = 0; } }
	for (; *domain; ++domain) MH_ABSORB((uint8_t)*domain);
	if (hdr) {
		for (int k = 0; k < 20; k++) {
			uint32_t w = hdr[k];
			for (int i = 0; i < 4; i++) { MH_ABSORB(w); w >>= 8; }
		}
	}
	for (int k = 0; k < nwords; k++) {
		u64 v = words[k];
		for (int i = 0; i < 8; i++) { MH_ABSORB((uint32_t)v); v >>= 8; }
	}
#undef MH_ABSORB
	st[pos >> 3] ^= 0x06ULL << (8 * (pos & 7));
	st[(rate - 1) >> 3] ^= 0x80ULL << 56;
	mh_keccakf(st);
	for (int i = 0; i < 8; i++) out[i] = st[i];
}

/* ---------------- ARX ---------------- */

#define MH_G(a, b, c, d) { \
	a += b; d = rotl(d ^ a, 32); \
	c += d; b = rotl(b ^ c, 24); \
	a += b; d = rotl(d ^ a, 16); \
	c += d; b = rotl(b ^ c, 63); }

__device__ __forceinline__ void arx_columns(u64 s[16])
{
	MH_G(s[0], s[4], s[8], s[12]);
	MH_G(s[1], s[5], s[9], s[13]);
	MH_G(s[2], s[6], s[10], s[14]);
	MH_G(s[3], s[7], s[11], s[15]);
}

__device__ __forceinline__ void arx_diagonals(u64 s[16])
{
	MH_G(s[0], s[5], s[10], s[15]);
	MH_G(s[1], s[6], s[11], s[12]);
	MH_G(s[2], s[7], s[8], s[13]);
	MH_G(s[3], s[4], s[9], s[14]);
}

__device__ __forceinline__ void arx_round(u64 s[16])
{
	arx_columns(s);
	arx_diagonals(s);
}

__device__ __forceinline__ void load_state(u64 s[16], const u64 *states, uint32_t id)
{
	const ulonglong2 *p = (const ulonglong2 *)(states + (size_t)id * 16);
#pragma unroll
	for (int i = 0; i < 8; i++) { ulonglong2 v = p[i]; s[2 * i] = v.x; s[2 * i + 1] = v.y; }
}

__device__ __forceinline__ void store_state(const u64 s[16], u64 *states, uint32_t id)
{
	ulonglong2 *p = (ulonglong2 *)(states + (size_t)id * 16);
#pragma unroll
	for (int i = 0; i < 8; i++) p[i] = make_ulonglong2(s[2 * i], s[2 * i + 1]);
}

__device__ __forceinline__ void read_line(const u64 *pad, uint32_t idx, u64 m[8])
{
	const ulonglong2 *p = (const ulonglong2 *)(pad + (size_t)idx * 8);
#pragma unroll
	for (int i = 0; i < 4; i++) { ulonglong2 v = p[i]; m[2 * i] = v.x; m[2 * i + 1] = v.y; }
}

__device__ __forceinline__ void write_line(u64 *pad, uint32_t idx, const u64 w[8])
{
	ulonglong2 *p = (ulonglong2 *)(pad + (size_t)idx * 8);
#pragma unroll
	for (int i = 0; i < 4; i++) p[i] = make_ulonglong2(w[2 * i], w[2 * i + 1]);
}

/* ---------------- kernels ---------------- */

__global__ __launch_bounds__(MH_TPB)
void mh_init(uint32_t count, uint32_t start_nonce, const uint32_t *job, const uint32_t *hdrs, u64 *states)
{
	const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= count) return;
	const uint32_t nonce = start_nonce + id;
	uint32_t hdr[20];
	u64 s[16];
	for (int k = 0; k < 20; k++) hdr[k] = mh_header_word(job, hdrs, id, nonce, k);
	mh_sha3("MercaHash-v2/state/0", hdr, NULL, 0, 72, s);
	mh_sha3("MercaHash-v2/state/1", hdr, NULL, 0, 72, s + 8);

	/* FillScratchpad's domain-separated transition */
	s[0] ^= 0x9E3779B97F4A7C15ULL;
	s[5] ^= 0xBF58476D1CE4E5B9ULL;
	s[10] ^= 0x94D049BB133111EBULL;
	s[15] ^= 0xD6E8FEB86659FD93ULL;
	store_state(s, states, id);
}

__device__ __forceinline__ void fill_line(u64 s[16], u64 *pad, const uint32_t i, const bool diagonal)
{
	const u64 x = (u64)i;
	s[0] += x;
	s[7] ^= rotl(x, 17);
	s[8] += x ^ 0x9E3779B97F4A7C15ULL;
	s[15] ^= rotl(x, 41);

	if (diagonal) arx_diagonals(s);
	else arx_columns(s);

	u64 line[8];
#pragma unroll
	for (int j = 0; j < 8; j++) line[j] = s[j] ^ s[j + 8];
	write_line(pad, i, line);

	s[0] += line[3];
	s[1] ^= rotl(line[4], 11);
	s[2] += line[5];
	s[3] ^= rotl(line[6], 23);
	s[4] += line[7];
	s[5] ^= rotl(line[0], 37);
	s[6] += line[1];
	s[7] ^= rotl(line[2], 53);
	s[8] ^= line[5];
	s[9] += rotl(line[6], 7);
	s[10] ^= line[7];
	s[11] += rotl(line[0], 19);
	s[12] ^= line[1];
	s[13] += rotl(line[2], 31);
	s[14] ^= line[3];
	s[15] += rotl(line[4], 47);
}

/* lines [begin, end), begin even */
__global__ __launch_bounds__(MH_TPB)
void mh_fill(uint32_t count, u64 *states, u64 *scratch, uint32_t begin, uint32_t end)
{
	const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= count) return;
	u64 s[16];
	load_state(s, states, id);
	u64 *pad = scratch + (size_t)id * MH_PAD_STRIDE;
	for (uint32_t i = begin; i < end; i += 2) {
		fill_line(s, pad, i, false);
		fill_line(s, pad, i + 1, true);
	}
	store_state(s, states, id);
}

/* bind: lane j = threadIdx.x & 7 holds a = state[j], b = state[8 + j]; the 4 lane groups take every 4th line */
template <unsigned W>
__device__ __forceinline__ u64 xchg(const u64 x, const unsigned src)
{
	return ((u64)__shfl_sync(0xffffffffu, (uint32_t)(x >> 32), src, W) << 32) |
		__shfl_sync(0xffffffffu, (uint32_t)x, src, W);
}

/* G half round on the split state: lanes 0..3 hold rows a/c, lanes 4..7 rows b/d */
__device__ __forceinline__ void bind_arx8(u64 &a, u64 &b, const unsigned j, const bool diagonal)
{
	const unsigned c = j & 3;
	const unsigned up = 4 + ((c + (diagonal ? 1 : 0)) & 3);    /* lane of the row-b/d partner */
	const unsigned dn = (c + (diagonal ? 5 : 0)) & 3;           /* lane of the row-a/c partner */
	const unsigned dn2 = (c + (diagonal ? 1 : 0)) & 3;
	u64 v;
	v = xchg<8>(a, up);  if (j < 4) a = a + v;                 /* a += b        */
	v = xchg<8>(a, dn);  if (j >= 4) b = rotl(b ^ v, 32);      /* d ^= a, >>>32 */
	v = xchg<8>(b, up);  if (j < 4) b = b + v;                 /* c += d        */
	v = xchg<8>(b, dn2); if (j >= 4) a = rotl(a ^ v, 24);      /* b ^= c, >>>24 */
	v = xchg<8>(a, up);  if (j < 4) a = a + v;
	v = xchg<8>(a, dn);  if (j >= 4) b = rotl(b ^ v, 16);
	v = xchg<8>(b, up);  if (j < 4) b = b + v;
	v = xchg<8>(b, dn2); if (j >= 4) a = rotl(a ^ v, 63);
}

__device__ __forceinline__ void bind_round8(u64 &a, u64 &b, const unsigned j)
{
	bind_arx8(a, b, j, false);
	bind_arx8(a, b, j, true);
}

__device__ __forceinline__ u64 rotl_var(const u64 x, const unsigned r)
{
	return (x << r) | (x >> ((64 - r) & 63));
}

__global__ __launch_bounds__(32 * MH_BIND_HPB)
void mh_bind(uint32_t count, u64 *states, u64 *scratch, uint32_t begin, uint32_t end)
{
	const uint32_t id = blockIdx.x * MH_BIND_HPB + (threadIdx.x >> 5);
	const unsigned lane = threadIdx.x & 31, j = lane & 7;
	if (id >= count) return;
	u64 a = states[(size_t)id * 16 + j], b = states[(size_t)id * 16 + 8 + j];
	if (begin == 0) {
		/* pass 0: state[0] ^= 0 + CONSTANTS[4]; state[8] += 1 * CONSTANTS[5]; ARX round */
		if (j == 0) { a ^= K4; b += K5; }
		bind_round8(a, b, j);
	}
	u64 *pad = scratch + (size_t)id * MH_PAD_STRIDE;
	const unsigned r1 = R1(j), r2 = R2(j);
#if MH_BIND_SMEM
	/* the previous block, one 64-line copy per hash; seeded from DRAM once per launch */
	__shared__ u64 prev_blocks[MH_BIND_HPB][64 * 8];
	u64 *prev_block = prev_blocks[threadIdx.x >> 5];
	{
		const uint32_t p0 = begin == 0 ? MH_BIND_BLOCKS - 1 : begin - 1;
		for (unsigned i = lane; i < 64 * 8; i += 32) prev_block[i] = pad[(size_t)p0 * 64 * 8 + i];
	}
	const unsigned group = lane >> 3, pj = (j + 1) & 7;
#endif
	for (uint32_t block = begin; block < end; ++block) {
		const u64 *head = pad + (size_t)block * 64 * 8;
		const u64 seed = xchg<8>(a, 0) ^ rotl(xchg<8>(a, 7), 19) ^ xchg<8>(b, 5) ^
			head[0] ^ rotl(head[7], 31) ^ ((u64)block * K1) ^ K6;
		const uint32_t previous = block == 0 ? MH_BIND_BLOCKS - 1 : block - 1;
		const uint32_t reference = block == 0 ? MH_BIND_BLOCKS - 1 : (uint32_t)(seed % (u64)block);
		const uint32_t rotation = (uint32_t)(seed >> 17) & 63;
		u64 acc = 0;
		__syncwarp();
#if MH_BIND_SMEM
		(void)previous;
		/* group g owns lines g, g+4, ...; group 0's previous line (4k-1) is overwritten one pass
		 * earlier, so it is carried in a register */
		u64 carry = prev_block[63 * 8 + pj];
#endif
#if MH_BIND_PF && MH_BIND_SMEM
		/* none of these lines is written by this block: issue all 32 loads first */
		u64 cur_w[16], ref_w[16];
#pragma unroll
		for (unsigned t = 0; t < 16; t++) {
			const unsigned line = (lane >> 3) + 4 * t;
			cur_w[t] = pad[((size_t)block * 64 + line) * 8 + j];
			ref_w[t] = pad[((size_t)reference * 64 + ((line + rotation) & 63)) * 8 + ((j + 3) & 7)];
		}
#pragma unroll
		for (unsigned t = 0; t < 16; t++) {
			const uint32_t line = (lane >> 3) + 4 * t;
			const u64 current = cur_w[t];
#else
		for (uint32_t line = lane >> 3; line < 64; line += 4) {
			const u64 current = pad[((size_t)block * 64 + line) * 8 + j];
#endif
#if MH_BIND_SMEM
			u64 prev;
			if (group == 0) { prev = carry; carry = prev_block[(line + 3) * 8 + pj]; }
			else prev = prev_block[(line - 1) * 8 + pj];
			__syncwarp();
#else
			const u64 prev = pad[((size_t)previous * 64 + ((line + 63) & 63)) * 8 + ((j + 1) & 7)];
#endif
#if MH_BIND_PF && MH_BIND_SMEM
			const u64 ref = ref_w[t];
#else
			const u64 ref = pad[((size_t)reference * 64 + ((line + rotation) & 63)) * 8 + ((j + 3) & 7)];
#endif
			const unsigned index = (j + line) & 15;
			const u64 lower = xchg<8>(a, index & 7), upper = xchg<8>(b, index & 7);
			const u64 word = index < 8 ? lower : upper;
			const u64 tag = (u64)block ^ ((u64)line * K0);   /* pass 0: no pass * CONSTANTS[3] term */
			const u64 bound = (current + prev) ^ rotl_var(ref + word, r1) ^ rotl_var(tag, r2);
			pad[((size_t)block * 64 + line) * 8 + j] = bound;
#if MH_BIND_SMEM
			prev_block[line * 8 + j] = bound;
#endif
			const u64 next = xchg<8>(bound, (j + 1) & 7);
			acc ^= bound + rotl_var(next, r2);
		}
		__syncwarp();
		acc ^= xchg<32>(acc, lane ^ 8);
		acc ^= xchg<32>(acc, lane ^ 16);
		const u64 rotated = xchg<8>(acc, (j + 3) & 7);
		a ^= acc + seed;
		b += rotl_var(rotated, r1) ^ (u64)block;
		if (((block + 1) & 15) == 0) bind_round8(a, b, j);
	}
	if (end == MH_BIND_BLOCKS) bind_round8(a, b, j);
	if (lane < 8) { states[(size_t)id * 16 + j] = a; states[(size_t)id * 16 + 8 + j] = b; }
}

__device__ __forceinline__ void mh_checkpoint(u64 s[16], const u64 step, const uint32_t pidx, const u64 pw[8],
	const uint32_t sidx, const u64 sw[8])
{
	u64 msg[35], d[8];
	msg[0] = step;
	msg[1] = pidx;
	msg[2] = sidx;
#pragma unroll
	for (int i = 0; i < 16; i++) msg[3 + i] = s[i];
#pragma unroll
	for (int i = 0; i < 8; i++) { msg[19 + i] = pw[i]; msg[27 + i] = sw[i]; }
	mh_sha3("MercaHash-v2/checkpoint", NULL, msg, 35, 72, d);
#pragma unroll
	for (int j = 0; j < 8; j++) {
		s[j] ^= d[j];
		s[j + 8] += rotl(d[(j + 3) & 7], RC(j));
	}
	arx_round(s);
}

/* steps [begin, end], one-based */
__global__ __launch_bounds__(MH_TPB)
void mh_mix(uint32_t count, u64 *states, u64 *scratch, uint32_t begin, uint32_t end)
{
	const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= count) return;
	u64 s[16];
	load_state(s, states, id);
	u64 *pad = scratch + (size_t)id * MH_PAD_STRIDE;

	for (uint32_t st = begin; st <= end; ++st) {
		const u64 step = st;
		/* primary */
		const uint32_t pidx = (uint32_t)(s[0] ^ rotl(s[5], 17) ^ s[10] ^ rotl(s[15], 41) ^ (step * K0)) & MH_LINE_MASK;
		u64 m[8], pw[8];
		read_line(pad, pidx, m);
#pragma unroll
		for (int j = 0; j < 8; j++) s[j] += m[j] ^ rotl(s[j + 8], R1(j)) ^ (step * KK(j));
#pragma unroll
		for (int j = 0; j < 8; j++) {
			const u64 y = s[j] + m[(j + 3) & 7] + rotl(s[(j + 5) & 7], R2(j));
			s[j + 8] = rotl(s[j + 8] ^ y, R1((j + 3) & 7));
		}
#pragma unroll
		for (int j = 0; j < 8; j++) pw[j] = m[j] ^ s[j] ^ rotl(s[j + 8], R2(j)) ^ (step * KK((j + 1) & 7));
		write_line(pad, pidx, pw);
		s[0] ^= pw[5];
		s[1] += rotl(pw[6], 9);
		s[2] ^= pw[7];
		s[3] += rotl(pw[0], 21);
		s[4] ^= pw[1];
		s[5] += rotl(pw[2], 33);
		s[6] ^= pw[3];
		s[7] += rotl(pw[4], 45);
		s[8] += pw[3];
		s[9] ^= rotl(pw[4], 15);
		s[10] += pw[5];
		s[11] ^= rotl(pw[6], 27);
		s[12] += pw[7];
		s[13] ^= rotl(pw[0], 39);
		s[14] += pw[1];
		s[15] ^= rotl(pw[2], 51);

		if ((st & 15) != 0) continue;

		/* secondary */
		u64 pws = pw[0];
#pragma unroll
		for (int j = 1; j < 8; j++) if ((st & 7) == (uint32_t)j) pws = pw[j];   /* pw[st & 7] without local memory */
		uint32_t sidx = (uint32_t)(s[2] ^ rotl(s[7], 23) ^ s[9] ^ rotl(s[14], 37) ^ pws ^ (step * K3)) & MH_LINE_MASK;
		if (sidx == pidx) sidx ^= 1u;
		u64 sw[8];
		read_line(pad, sidx, m);
#pragma unroll
		for (int j = 0; j < 8; j++) {
			const u64 z = m[j] + s[(j + 11) & 15] + (step ^ KK((j + 5) & 7));
			s[j + 8] += rotl(z, R2(j));
		}
#pragma unroll
		for (int j = 0; j < 8; j++) s[j] = rotl(s[j] ^ m[(j + 5) & 7] ^ s[j + 8], R1(j));
#pragma unroll
		for (int j = 0; j < 8; j++) sw[j] = m[j] + s[j] + rotl(s[j + 8], R1((j + 2) & 7)) + (step * KK((j + 6) & 7));
		write_line(pad, sidx, sw);
		s[0] += sw[7];
		s[1] ^= rotl(sw[0], 13);
		s[2] += sw[1];
		s[3] ^= rotl(sw[2], 25);
		s[4] += sw[3];
		s[5] ^= rotl(sw[4], 35);
		s[6] += sw[5];
		s[7] ^= rotl(sw[6], 49);
		s[8] ^= sw[2];
		s[9] += rotl(sw[3], 17);
		s[10] ^= sw[4];
		s[11] += rotl(sw[5], 29);
		s[12] ^= sw[6];
		s[13] += rotl(sw[7], 43);
		s[14] ^= sw[0];
		s[15] += rotl(sw[1], 55);

		if ((st & 63) == 0) {
			s[0] ^= step;
			s[8] += step * K2;
			arx_round(s);
			arx_round(s);
		}
		if ((st & 1023) == 0)
			mh_checkpoint(s, step, pidx, pw, sidx, sw);
	}
	store_state(s, states, id);
}

__global__ __launch_bounds__(MH_TPB)
void mh_final(uint32_t count, uint32_t start_nonce, const uint32_t *job, const uint32_t *hdrs, const u64 *states, const u64 *scratch,
	uint32_t *res, uint32_t *digests)
{
	const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
	if (id >= count) return;
	u64 s[16];
	load_state(s, states, id);
	const u64 *pad = scratch + (size_t)id * MH_PAD_STRIDE;

	for (uint32_t sample = 0; sample < MH_FINAL_READS; ++sample) {
		const u64 smp = sample;
		const uint32_t idx = (uint32_t)(s[0] ^ rotl(s[5], 17) ^ s[10] ^ rotl(s[15], 41) ^ (smp * K0)) & MH_LINE_MASK;
		u64 m[8];
		read_line(pad, idx, m);
#pragma unroll
		for (int j = 0; j < 8; j++) s[j] += m[j] ^ rotl(s[j + 8], R1(j)) ^ (smp + KK(j));
#pragma unroll
		for (int j = 0; j < 8; j++) s[j + 8] = rotl(s[j + 8] ^ s[j] ^ m[(j + 3) & 7], R2(j));
		s[0] ^= (u64)idx;
		s[8] += rotl((u64)idx, 29);
		if (((sample + 1) & 15) == 0) arx_round(s);
	}

	const uint32_t nonce = start_nonce + id;
	uint32_t hdr[20];
	u64 msg[16], d[8];
	for (int k = 0; k < 20; k++) hdr[k] = mh_header_word(job, hdrs, id, nonce, k);
#pragma unroll
	for (int i = 0; i < 16; i++) msg[i] = s[i];
	mh_sha3("MercaHash-v2/final", hdr, msg, 16, 136, d);

	uint32_t h[8];
#pragma unroll
	for (int i = 0; i < 4; i++) { h[2 * i] = (uint32_t)d[i]; h[2 * i + 1] = (uint32_t)(d[i] >> 32); }

	if (digests) {
#pragma unroll
		for (int i = 0; i < 8; i++) digests[(size_t)id * 8 + i] = h[i];
	}
	if (res) {
		/* full 256-bit compare, word 7 most significant (fulltest order) */
		bool le = true;
#pragma unroll
		for (int i = 7; i >= 0; i--) {
			if (h[i] != job[20 + i]) { le = h[i] < job[20 + i]; break; }
		}
		if (le) report_candidate_2(res, nonce);
	}
}

/* ---------------- host launcher ---------------- */

/* One batch: nonces start_nonce + id over job[], or explicit headers hdrs (20 words each).
 * res (2 slots armed to UINT32_MAX) and digests (8 words per hash) are optional.
 * bind_group > 0 binds the hashes that many at a time (smaller L2 working set; not used by the miner).
 * Returns cudaSuccess, MH_RESTARTED (abandoned on *restart), or the CUDA error. */
#define MH_RESTARTED cudaErrorNotReady
static cudaError_t mh_launch_batch(uint32_t count, uint32_t start_nonce, const uint32_t *job, const uint32_t *hdrs,
	u64 *st, u64 *pad, uint32_t *res, uint32_t *digests, volatile uint32_t *restart, uint32_t bind_group = 0)
{
	const uint32_t grid = (count + MH_TPB - 1) / MH_TPB;
	cudaError_t err;

	mh_init <<<grid, MH_TPB>>> (count, start_nonce, job, hdrs, st);
	for (uint32_t b = 0; b < MH_LINE_COUNT; b += MH_FILL_CHUNK)
		mh_fill <<<grid, MH_TPB>>> (count, st, pad, b, b + MH_FILL_CHUNK);
	if ((err = cudaGetLastError()) != cudaSuccess) return err;
	if (bind_group == 0 || bind_group > count) bind_group = count;
	for (uint32_t o = 0; o < count; o += bind_group) {
		const uint32_t n = count - o < bind_group ? count - o : bind_group;
		for (uint32_t b = 0; b < MH_BIND_BLOCKS; b += MH_BIND_CHUNK) {
			mh_bind <<<(n + MH_BIND_HPB - 1) / MH_BIND_HPB, 32 * MH_BIND_HPB>>> (n, st + (size_t)o * 16,
				pad + (size_t)o * MH_PAD_STRIDE, b, b + MH_BIND_CHUNK);
			if ((err = cudaGetLastError()) != cudaSuccess) return err;
			if ((err = cudaStreamSynchronize(0)) != cudaSuccess) return err;
			if (restart && *restart) return MH_RESTARTED;
		}
	}
	for (uint32_t b = 1; b <= MH_MIX_STEPS; b += MH_MIX_CHUNK) {
		mh_mix <<<grid, MH_TPB>>> (count, st, pad, b, b + MH_MIX_CHUNK - 1);
		if ((err = cudaGetLastError()) != cudaSuccess) return err;
		if ((err = cudaStreamSynchronize(0)) != cudaSuccess) return err;
		if (restart && *restart) return MH_RESTARTED;
	}
	mh_final <<<grid, MH_TPB>>> (count, start_nonce, job, hdrs, st, pad, res, digests);
	if ((err = cudaGetLastError()) != cudaSuccess) return err;
	return cudaStreamSynchronize(0);
}

#endif /* MERCAHASH_KERNELS_CUH */
