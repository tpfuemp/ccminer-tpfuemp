/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * FDCXHash search kernel, after fdcxhash.cpp of github.com/fdcx-chain/fdcx-hash.
 * Copyright (c) 2026 FearDC Team for the FDCX changes to Iron Fish's FishHash.
 *
 * Eight threads share a hash, 16 mix bytes each, and compute eight nonces,
 * PAR at a time.
 */
#ifndef FDCXHASH_KERNEL_CUH
#define FDCXHASH_KERNEL_CUH

#include <cuda_runtime.h>
#include <stdint.h>

#include "fdcxhash_ref.h"
#include "cuda/blake3_device.cuh"
#include "cuda/candidate_report.cuh"

#ifndef FDCX_TPB
#define FDCX_TPB 128
#endif
#ifndef FDCX_PAR
#define FDCX_PAR 4   /* 1, 2, 4 or 8 */
#endif

struct fdcx_job {
	uint32_t mid[8];     /* BLAKE3 state after header bytes 0..63 */
	uint32_t tail[3];    /* header bytes 64..75 */
	uint32_t target[2];  /* target words 6 and 7 */
};

__device__ __forceinline__ uint32_t fdcx_fnv(uint32_t u, uint32_t v) { return (u * FDCX_FNV_PRIME) ^ v; }
__device__ __forceinline__ uint32_t fdcx_swab(uint32_t x)
{
	return ((x << 24) | (x >> 24)) | ((x << 8) & 0x00ff0000u) | ((x >> 8) & 0x0000ff00u);
}
__device__ __forceinline__ uint32_t fdcx_shfl(uint32_t v, uint32_t src) { return __shfl_sync(0xffffffffu, v, src, 8); }

__device__ __forceinline__ void fdcx_g(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t x, uint32_t y)
{
	a += b + x; d ^= a; d = (d >> 16) | (d << 16);
	c += d;     b ^= c; b = (b >> 12) | (b << 20);
	a += b + y; d ^= a; d = (d >> 8) | (d << 24);
	c += d;     b ^= c; b = (b >> 7) | (b << 25);
}

/* all 16 output words; m is overwritten */
__device__ __forceinline__ void fdcx_blake3(uint32_t out[16], const uint32_t cv[8], uint32_t m[16],
	uint32_t len, uint32_t flags)
{
	uint32_t s[16];
	#pragma unroll
	for (int i = 0; i < 8; i++) s[i] = cv[i];
	s[8] = 0x6A09E667u; s[9] = 0xBB67AE85u; s[10] = 0x3C6EF372u; s[11] = 0xA54FF53Au;
	s[12] = 0; s[13] = 0; s[14] = len; s[15] = flags;
	#pragma unroll
	for (int r = 0; r < 7; r++) {
		fdcx_g(s[0], s[4], s[8],  s[12], m[0],  m[1]);
		fdcx_g(s[1], s[5], s[9],  s[13], m[2],  m[3]);
		fdcx_g(s[2], s[6], s[10], s[14], m[4],  m[5]);
		fdcx_g(s[3], s[7], s[11], s[15], m[6],  m[7]);
		fdcx_g(s[0], s[5], s[10], s[15], m[8],  m[9]);
		fdcx_g(s[1], s[6], s[11], s[12], m[10], m[11]);
		fdcx_g(s[2], s[7], s[8],  s[13], m[12], m[13]);
		fdcx_g(s[3], s[4], s[9],  s[14], m[14], m[15]);
		const uint32_t t[16] = { m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
			m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8] };
		#pragma unroll
		for (int i = 0; i < 16; i++) m[i] = t[i];
	}
	#pragma unroll
	for (int i = 0; i < 8; i++) {
		out[i] = s[i] ^ s[i + 8];
		out[i + 8] = s[i + 8] ^ cv[i];
	}
}

/* DIGESTS: write every digest instead of reporting candidates to res */
template <bool DIGESTS, int PAR = FDCX_PAR, int TPB = FDCX_TPB>
__global__ __launch_bounds__(TPB)
void fdcx_search(uint32_t threads, uint32_t start, const uint4 *__restrict__ dag,
	const fdcx_job *__restrict__ job, uint32_t *res, uint32_t *digests)
{
	const uint32_t thread = blockIdx.x * TPB + threadIdx.x;
	const uint32_t lane = threadIdx.x & 7u;
	const uint32_t nonce = start + thread;

	uint32_t seed[16];
	{
		uint32_t cv[8], m[16];
		#pragma unroll
		for (int i = 0; i < 8; i++) cv[i] = job->mid[i];
		m[0] = job->tail[0]; m[1] = job->tail[1]; m[2] = job->tail[2];
		m[3] = fdcx_swab(nonce);
		#pragma unroll
		for (int i = 4; i < 16; i++) m[i] = 0;
		fdcx_blake3(seed, cv, m, 16, BLAKE3_CHUNK_END | BLAKE3_ROOT);
	}

	uint32_t fold[8];
	for (uint32_t h = 0; h < 8; h += PAR) {
		uint4 mix[PAR];
		#pragma unroll
		for (int p = 0; p < PAR; p++) {
			uint32_t w[16];
			#pragma unroll
			for (int i = 0; i < 16; i++) w[i] = fdcx_shfl(seed[i], h + p);
			const uint32_t q = lane & 3u;
			mix[p] = q < 2 ? (q == 0 ? make_uint4(w[0], w[1], w[2], w[3]) : make_uint4(w[4], w[5], w[6], w[7]))
				: (q == 2 ? make_uint4(w[8], w[9], w[10], w[11]) : make_uint4(w[12], w[13], w[14], w[15]));
		}

		#pragma unroll 1
		for (int r = 0; r < FDCX_ACCESSES; r++) {
			uint4 f[PAR][3];
			#pragma unroll
			for (int p = 0; p < PAR; p++) {
				#pragma unroll
				for (int k = 0; k < 3; k++) {
					const uint32_t item = fdcx_shfl(mix[p].x, k) % FDCX_DATASET_ITEMS;
					f[p][k] = dag[(size_t)item * 8u + lane];
				}
			}
			#pragma unroll
			for (int p = 0; p < PAR; p++) {
				const uint4 a = f[p][0], b = f[p][1], c = f[p][2], m = mix[p];
				const uint64_t lo = (((uint64_t)a.y << 32) | a.x) *
					(((uint64_t)fdcx_fnv(m.y, b.y) << 32) | fdcx_fnv(m.x, b.x)) +
					(((uint64_t)(m.y ^ c.y) << 32) | (m.x ^ c.x));
				const uint64_t hi = (((uint64_t)a.w << 32) | a.z) *
					(((uint64_t)fdcx_fnv(m.w, b.w) << 32) | fdcx_fnv(m.z, b.z)) +
					(((uint64_t)(m.w ^ c.w) << 32) | (m.z ^ c.z));
				mix[p] = make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
			}
		}

		/* one word per lane, collected by the nonce's owner */
		#pragma unroll
		for (int p = 0; p < PAR; p++) {
			const uint32_t v = fdcx_fnv(fdcx_fnv(fdcx_fnv(mix[p].x, mix[p].y), mix[p].z), mix[p].w);
			#pragma unroll
			for (int i = 0; i < 8; i++) {
				const uint32_t x = fdcx_shfl(v, i);
				if (lane == h + p) fold[i] = x;
			}
		}
	}

	if (thread >= threads) return;

	uint32_t out[16], m[16], cv[8] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
		0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u };
	fdcx_blake3(out, cv, seed, 64, BLAKE3_CHUNK_START);
	#pragma unroll
	for (int i = 0; i < 8; i++) { cv[i] = out[i]; m[i] = fold[i]; m[i + 8] = 0; }
	fdcx_blake3(out, cv, m, 32, BLAKE3_CHUNK_END | BLAKE3_ROOT);

	if (DIGESTS) {
		#pragma unroll
		for (int i = 0; i < 8; i++) digests[(size_t)thread * 8 + i] = out[i];
	}
	else if (out[7] < job->target[1] || (out[7] == job->target[1] && out[6] <= job->target[0]))
		report_candidate_2(res, nonce);
}

#endif
