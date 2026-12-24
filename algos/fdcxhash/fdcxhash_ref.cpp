/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Written after fdcxhash.cpp of github.com/fdcx-chain/fdcx-hash (MPL-2.0),
 * itself Iron Fish's FishHash. Copyright (c) 2026 FearDC Team for the FDCX
 * changes there. */

#include "fdcxhash_ref.h"

#include <stdlib.h>
#include <string.h>
#include <mutex>

#include "../kawpow/ethash/ethash.hpp"
#include "../kawpow/ethash/ethash-internal.hpp"
#include "cuda/blake3_device.cuh"

static const uint8_t fdcx_seed[32] = {
	0xcf, 0xde, 0x72, 0x9a, 0xae, 0x51, 0xeb, 0x6c, 0xf3, 0xf1, 0x4a, 0x10, 0xaa, 0x7e, 0xa4, 0x82,
	0xbb, 0x31, 0x86, 0x80, 0xf6, 0xde, 0x7a, 0x58, 0x7c, 0x95, 0x42, 0xcf, 0x64, 0x44, 0x0b, 0xb4
};

extern "C" const void *fdcx_light_cache(void)
{
	static std::mutex lock;
	static ethash::hash512 *cache = NULL;

	std::lock_guard<std::mutex> guard(lock);
	if (!cache) {
		cache = (ethash::hash512 *)malloc(FDCX_CACHE_BYTES);
		if (!cache) return NULL;
		ethash::hash256 seed;
		memcpy(seed.bytes, fdcx_seed, 32);
		ethash::build_light_cache(cache, (int)FDCX_CACHE_ITEMS, seed);
	}
	return cache;
}

extern "C" void fdcx_dataset_item(const void *cache, uint32_t index, uint32_t out[32])
{
	const ethash_epoch_context ctx = { 0, (int)FDCX_CACHE_ITEMS, (const ethash_hash512 *)cache, NULL,
		(int)FDCX_DATASET_ITEMS };
	const ethash::hash1024 item = ethash::calculate_dataset_item_1024(
		static_cast<const ethash::epoch_context &>(ctx), index);
	memcpy(out, item.bytes, 128);
}

static inline uint32_t fnv1(uint32_t u, uint32_t v) { return (u * FDCX_FNV_PRIME) ^ v; }

/* BLAKE3 of the header, 64 bytes of output */
static void header_seed(const uint8_t *header80, uint32_t seed[16])
{
	uint32_t cv[8], m[16] = { 0 };
	blake3_prefix(header80, 1, cv);
	for (int i = 0; i < 4; i++) {
		const uint8_t *b = header80 + 64 + 4 * i;
		m[i] = b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
	}

	static const uint8_t perm[16] = { 2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8 };
	uint32_t s[16];
	memcpy(s, cv, 32);
	memcpy(s + 8, blake3_iv(), 16);
	s[12] = s[13] = 0;
	s[14] = 16;
	s[15] = BLAKE3_CHUNK_END | BLAKE3_ROOT;
	for (int r = 0; r < 7; r++) {
		uint32_t t[16];
		blake3_round(s, m);
		for (int i = 0; i < 16; i++) t[i] = m[perm[i]];
		memcpy(m, t, sizeof(m));
	}
	for (int i = 0; i < 8; i++) {
		seed[i] = s[i] ^ s[i + 8];
		seed[i + 8] = s[i + 8] ^ cv[i];
	}
}

extern "C" void fdcxhash_hash(const void *cache, const uint8_t *header80, uint8_t *out32)
{
	uint32_t fin[24], mix[32], f0[32], f1[32], f2[32];

	header_seed(header80, fin);
	memcpy(mix, fin, 64);
	memcpy(mix + 16, fin, 64);

	for (int i = 0; i < FDCX_ACCESSES; i++) {
		fdcx_dataset_item(cache, mix[0] % FDCX_DATASET_ITEMS, f0);
		fdcx_dataset_item(cache, mix[4] % FDCX_DATASET_ITEMS, f1);
		fdcx_dataset_item(cache, mix[8] % FDCX_DATASET_ITEMS, f2);
		for (int j = 0; j < 32; j++) {
			f1[j] = fnv1(mix[j], f1[j]);
			f2[j] ^= mix[j];
		}
		for (int j = 0; j < 32; j += 2) {
			const uint64_t a = f0[j] | (uint64_t)f0[j + 1] << 32;
			const uint64_t b = f1[j] | (uint64_t)f1[j + 1] << 32;
			const uint64_t c = f2[j] | (uint64_t)f2[j + 1] << 32;
			const uint64_t r = a * b + c;
			mix[j] = (uint32_t)r;
			mix[j + 1] = (uint32_t)(r >> 32);
		}
	}
	for (int i = 0; i < 8; i++)
		fin[16 + i] = fnv1(fnv1(fnv1(mix[4 * i], mix[4 * i + 1]), mix[4 * i + 2]), mix[4 * i + 3]);

	/* every supported host is little endian */
	blake3_256((const uint8_t *)fin, sizeof(fin), out32);
}
