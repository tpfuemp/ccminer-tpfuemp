/*
 * MercaHash V2 host reference (consensus function, used for the init
 * self-test and the CPU re-check of every GPU candidate).
 *
 * Ported to C++17 from Mercatura Core at
 * a2e485bfa85c621a9dbace3e6a587544ac3fafdd:
 *   src/crypto/mercahash_v2.cpp  Copyright (c) 2026 The Mercatura Core developers
 *   src/crypto/sha3.cpp          Copyright (c) 2020-present The Bitcoin Core developers,
 *                                based on tiny_sha3 by Markku-Juhani O. Saarinen
 * Both distributed under the MIT software license:
 *
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in
 *   all copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 *   THE SOFTWARE.
 *
 * Changes from Core: std::span -> pointer + size, std::rotl -> rotl64,
 * the SHA3 classes -> one-shot functions over a byte buffer. The arithmetic,
 * order of operations and constants are unchanged.
 */
#include "mercahash_ref.h"

#include <string.h>

namespace {

inline uint64_t rotl64(uint64_t x, int r)
{
	r &= 63;
	return r ? (x << r) | (x >> (64 - r)) : x;
}

inline uint64_t read_le64(const uint8_t *p)
{
	uint64_t v = 0;
	for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
	return v;
}

inline void write_le64(uint8_t *p, uint64_t v)
{
	for (int i = 0; i < 8; ++i) { p[i] = (uint8_t)v; v >>= 8; }
}

/* ---- SHA3 (FIPS 202), KeccakF verbatim from Core's sha3.cpp ---- */

void keccakf(uint64_t st[25])
{
	static const uint64_t RNDC[24] = {
		0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
		0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
		0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
		0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
		0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
		0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
	};
	for (int round = 0; round < 24; ++round) {
		uint64_t bc0, bc1, bc2, bc3, bc4, t;
		bc0 = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
		bc1 = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
		bc2 = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
		bc3 = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
		bc4 = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
		t = bc4 ^ rotl64(bc1, 1); st[0] ^= t; st[5] ^= t; st[10] ^= t; st[15] ^= t; st[20] ^= t;
		t = bc0 ^ rotl64(bc2, 1); st[1] ^= t; st[6] ^= t; st[11] ^= t; st[16] ^= t; st[21] ^= t;
		t = bc1 ^ rotl64(bc3, 1); st[2] ^= t; st[7] ^= t; st[12] ^= t; st[17] ^= t; st[22] ^= t;
		t = bc2 ^ rotl64(bc4, 1); st[3] ^= t; st[8] ^= t; st[13] ^= t; st[18] ^= t; st[23] ^= t;
		t = bc3 ^ rotl64(bc0, 1); st[4] ^= t; st[9] ^= t; st[14] ^= t; st[19] ^= t; st[24] ^= t;

		t = st[1];
		bc0 = st[10]; st[10] = rotl64(t, 1); t = bc0;
		bc0 = st[7]; st[7] = rotl64(t, 3); t = bc0;
		bc0 = st[11]; st[11] = rotl64(t, 6); t = bc0;
		bc0 = st[17]; st[17] = rotl64(t, 10); t = bc0;
		bc0 = st[18]; st[18] = rotl64(t, 15); t = bc0;
		bc0 = st[3]; st[3] = rotl64(t, 21); t = bc0;
		bc0 = st[5]; st[5] = rotl64(t, 28); t = bc0;
		bc0 = st[16]; st[16] = rotl64(t, 36); t = bc0;
		bc0 = st[8]; st[8] = rotl64(t, 45); t = bc0;
		bc0 = st[21]; st[21] = rotl64(t, 55); t = bc0;
		bc0 = st[24]; st[24] = rotl64(t, 2); t = bc0;
		bc0 = st[4]; st[4] = rotl64(t, 14); t = bc0;
		bc0 = st[15]; st[15] = rotl64(t, 27); t = bc0;
		bc0 = st[23]; st[23] = rotl64(t, 41); t = bc0;
		bc0 = st[19]; st[19] = rotl64(t, 56); t = bc0;
		bc0 = st[13]; st[13] = rotl64(t, 8); t = bc0;
		bc0 = st[12]; st[12] = rotl64(t, 25); t = bc0;
		bc0 = st[2]; st[2] = rotl64(t, 43); t = bc0;
		bc0 = st[20]; st[20] = rotl64(t, 62); t = bc0;
		bc0 = st[14]; st[14] = rotl64(t, 18); t = bc0;
		bc0 = st[22]; st[22] = rotl64(t, 39); t = bc0;
		bc0 = st[9]; st[9] = rotl64(t, 61); t = bc0;
		bc0 = st[6]; st[6] = rotl64(t, 20); t = bc0;
		st[1] = rotl64(t, 44);

		for (int r = 0; r < 25; r += 5) {
			bc0 = st[r + 0]; bc1 = st[r + 1]; bc2 = st[r + 2]; bc3 = st[r + 3]; bc4 = st[r + 4];
			st[r + 0] = bc0 ^ (~bc1 & bc2);
			st[r + 1] = bc1 ^ (~bc2 & bc3);
			st[r + 2] = bc2 ^ (~bc3 & bc4);
			st[r + 3] = bc3 ^ (~bc4 & bc0);
			st[r + 4] = bc4 ^ (~bc0 & bc1);
		}
		st[0] ^= RNDC[round];
	}
}

void sha3(size_t rate, const uint8_t *in, size_t len, uint8_t *out, size_t outlen)
{
	uint64_t st[25] = { 0 };
	while (len >= rate) {
		for (size_t i = 0; i < rate / 8; ++i) st[i] ^= read_le64(in + 8 * i);
		keccakf(st);
		in += rate; len -= rate;
	}
	uint8_t last[200] = { 0 };
	memcpy(last, in, len);
	last[len] ^= 0x06;
	last[rate - 1] ^= 0x80;
	for (size_t i = 0; i < rate / 8; ++i) st[i] ^= read_le64(last + 8 * i);
	keccakf(st);
	for (size_t i = 0; i < outlen; ++i) out[i] = (uint8_t)(st[i / 8] >> (8 * (i % 8)));
}

/* ---- MercaHash V2 (mercahash_v2.cpp) ---- */

const size_t   LINE_BYTES = 64;
const size_t   LINE_WORDS = 8;
const size_t   LINE_COUNT = MERCAHASH_V2_SCRATCHPAD_BYTES / LINE_BYTES;          /* 262144 */
const uint64_t LINE_MASK = LINE_COUNT - 1;
const size_t   BIND_BLOCK_LINES = 4096 / LINE_BYTES;                            /* 64 */
const size_t   BIND_BLOCK_COUNT = MERCAHASH_V2_SCRATCHPAD_BYTES / 4096;         /* 4096 */
const size_t   BIND_ARX_INTERVAL = 16;
const uint32_t MIX_STEPS = 16384;
const uint32_t SECONDARY_INTERVAL = 16;
const uint32_t CROSS_LANE_INTERVAL = 64;
const uint32_t CHECKPOINT_INTERVAL = 1024;
const uint32_t FINAL_READS = 256;
static_assert(LINE_COUNT == 262144 && BIND_BLOCK_COUNT == 4096 && BIND_BLOCK_LINES == 64, "V2 geometry");

const char STATE_DOMAIN_0[] = "MercaHash-v2/state/0";
const char STATE_DOMAIN_1[] = "MercaHash-v2/state/1";
const char CHECKPOINT_DOMAIN[] = "MercaHash-v2/checkpoint";
const char FINAL_DOMAIN[] = "MercaHash-v2/final";

const uint64_t CONSTANTS[8] = {
	0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL,
	0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL, 0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL,
};
const int ROTATION_1[8] = { 13, 29, 43, 57, 17, 31, 47, 59 };
const int ROTATION_2[8] = { 37, 53, 11, 23, 41, 7, 19, 61 };
const int CHECKPOINT_ROTATION[8] = { 7, 19, 31, 43, 11, 23, 37, 53 };

typedef uint64_t State[16];
typedef uint64_t Line[8];

/* Appends a string (without its NUL) and returns the new length. */
size_t put_str(uint8_t *buf, size_t pos, const char *s)
{
	size_t n = strlen(s);
	memcpy(buf + pos, s, n);
	return pos + n;
}

size_t put_u64(uint8_t *buf, size_t pos, uint64_t v)
{
	write_le64(buf + pos, v);
	return pos + 8;
}

void initial_state(State state, const uint8_t *header)
{
	uint8_t buf[128], d0[64], d1[64];
	size_t n = put_str(buf, 0, STATE_DOMAIN_0);
	memcpy(buf + n, header, 80);
	mercahash_sha3_512(buf, n + 80, d0);
	n = put_str(buf, 0, STATE_DOMAIN_1);
	memcpy(buf + n, header, 80);
	mercahash_sha3_512(buf, n + 80, d1);
	for (size_t i = 0; i < 8; ++i) {
		state[i] = read_le64(d0 + 8 * i);
		state[i + 8] = read_le64(d1 + 8 * i);
	}
}

inline void G(uint64_t &a, uint64_t &b, uint64_t &c, uint64_t &d)
{
	a += b; d = rotl64(d ^ a, 32);
	c += d; b = rotl64(b ^ c, 24);
	a += b; d = rotl64(d ^ a, 16);
	c += d; b = rotl64(b ^ c, 63);
}

inline void arx_columns(State s)
{
	G(s[0], s[4], s[8], s[12]);
	G(s[1], s[5], s[9], s[13]);
	G(s[2], s[6], s[10], s[14]);
	G(s[3], s[7], s[11], s[15]);
}

inline void arx_diagonals(State s)
{
	G(s[0], s[5], s[10], s[15]);
	G(s[1], s[6], s[11], s[12]);
	G(s[2], s[7], s[8], s[13]);
	G(s[3], s[4], s[9], s[14]);
}

inline void arx_round(State s)
{
	arx_columns(s);
	arx_diagonals(s);
}

inline void read_line(const uint8_t *sp, size_t idx, Line line)
{
	const uint8_t *p = sp + idx * LINE_BYTES;
	for (size_t j = 0; j < LINE_WORDS; ++j) line[j] = read_le64(p + 8 * j);
}

inline void write_line(uint8_t *sp, size_t idx, const Line line)
{
	uint8_t *p = sp + idx * LINE_BYTES;
	for (size_t j = 0; j < LINE_WORDS; ++j) write_le64(p + 8 * j, line[j]);
}

/* ScratchpadFillMode::ALTERNATING_HALF_ROUND (the only V2 mode). */
void fill_scratchpad(State state, uint8_t *sp)
{
	state[0] ^= 0x9E3779B97F4A7C15ULL;
	state[5] ^= 0xBF58476D1CE4E5B9ULL;
	state[10] ^= 0x94D049BB133111EBULL;
	state[15] ^= 0xD6E8FEB86659FD93ULL;

	for (size_t i = 0; i < LINE_COUNT; ++i) {
		const uint64_t x = (uint64_t)i;
		state[0] += x;
		state[7] ^= rotl64(x, 17);
		state[8] += x ^ 0x9E3779B97F4A7C15ULL;
		state[15] ^= rotl64(x, 41);

		if ((i & 1) == 0) arx_columns(state);
		else arx_diagonals(state);

		Line line;
		for (size_t j = 0; j < LINE_WORDS; ++j) line[j] = state[j] ^ state[j + 8];
		write_line(sp, i, line);

		state[0] += line[3];
		state[1] ^= rotl64(line[4], 11);
		state[2] += line[5];
		state[3] ^= rotl64(line[6], 23);
		state[4] += line[7];
		state[5] ^= rotl64(line[0], 37);
		state[6] += line[1];
		state[7] ^= rotl64(line[2], 53);
		state[8] ^= line[5];
		state[9] += rotl64(line[6], 7);
		state[10] ^= line[7];
		state[11] += rotl64(line[0], 19);
		state[12] ^= line[1];
		state[13] += rotl64(line[2], 31);
		state[14] ^= line[3];
		state[15] += rotl64(line[4], 47);
	}
}

void bind_scratchpad(State state, uint8_t *sp, uint32_t passes)
{
	for (uint64_t pass = 0; pass < passes; ++pass) {
		state[0] ^= pass + CONSTANTS[4];
		state[8] += (pass + 1) * CONSTANTS[5];
		arx_round(state);

		for (size_t block = 0; block < BIND_BLOCK_COUNT; ++block) {
			const size_t base_line = block * BIND_BLOCK_LINES;
			Line head;
			read_line(sp, base_line, head);
			const uint64_t block_u64 = (uint64_t)block;

			const uint64_t reference_seed =
				state[0] ^ rotl64(state[7], 19) ^ state[13] ^
				head[0] ^ rotl64(head[7], 31) ^
				(block_u64 * CONSTANTS[1]) ^ ((pass + 1) * CONSTANTS[6]);

			const size_t previous_block = block == 0 ? BIND_BLOCK_COUNT - 1 : block - 1;
			const size_t reference_block = block == 0 ? BIND_BLOCK_COUNT - 1
				: (size_t)(reference_seed % block_u64);
			const size_t reference_rotation = (size_t)((reference_seed >> 17) & (BIND_BLOCK_LINES - 1));

			Line acc = { 0 };
			for (size_t line = 0; line < BIND_BLOCK_LINES; ++line) {
				const size_t current_line = base_line + line;
				const size_t previous_line = previous_block * BIND_BLOCK_LINES +
					((line + BIND_BLOCK_LINES - 1) & (BIND_BLOCK_LINES - 1));
				const size_t reference_line = reference_block * BIND_BLOCK_LINES +
					((line + reference_rotation) & (BIND_BLOCK_LINES - 1));

				Line current, previous, reference, bound;
				read_line(sp, current_line, current);
				read_line(sp, previous_line, previous);
				read_line(sp, reference_line, reference);

				const uint64_t line_tag = block_u64 ^ ((uint64_t)line * CONSTANTS[0]) ^ (pass * CONSTANTS[3]);

				for (size_t j = 0; j < LINE_WORDS; ++j) {
					const uint64_t x = current[j] + previous[(j + 1) & 7];
					const uint64_t y = reference[(j + 3) & 7] + state[(j + line) & 15];
					bound[j] = x ^ rotl64(y, ROTATION_1[j]) ^ rotl64(line_tag, ROTATION_2[j]);
				}
				write_line(sp, current_line, bound);

				for (size_t j = 0; j < LINE_WORDS; ++j)
					acc[j] ^= bound[j] + rotl64(bound[(j + 1) & 7], ROTATION_2[j]);
			}

			for (size_t j = 0; j < LINE_WORDS; ++j) {
				state[j] ^= acc[j] + reference_seed;
				state[j + 8] += rotl64(acc[(j + 3) & 7], ROTATION_1[j]) ^ block_u64;
			}
			if ((block + 1) % BIND_ARX_INTERVAL == 0) arx_round(state);
		}
		arx_round(state);
	}
}

size_t primary_step(State state, uint8_t *sp, uint64_t step, Line written)
{
	const uint64_t seed = state[0] ^ rotl64(state[5], 17) ^ state[10] ^ rotl64(state[15], 41) ^
		(step * CONSTANTS[0]);
	const size_t idx = (size_t)(seed & LINE_MASK);
	Line memory;
	read_line(sp, idx, memory);

	for (size_t j = 0; j < LINE_WORDS; ++j)
		state[j] += memory[j] ^ rotl64(state[j + 8], ROTATION_1[j]) ^ (step * CONSTANTS[j]);

	for (size_t j = 0; j < LINE_WORDS; ++j) {
		const uint64_t y = state[j] + memory[(j + 3) & 7] + rotl64(state[(j + 5) & 7], ROTATION_2[j]);
		state[j + 8] = rotl64(state[j + 8] ^ y, ROTATION_1[(j + 3) & 7]);
	}

	for (size_t j = 0; j < LINE_WORDS; ++j)
		written[j] = memory[j] ^ state[j] ^ rotl64(state[j + 8], ROTATION_2[j]) ^
			(step * CONSTANTS[(j + 1) & 7]);
	write_line(sp, idx, written);

	state[0] ^= written[5];
	state[1] += rotl64(written[6], 9);
	state[2] ^= written[7];
	state[3] += rotl64(written[0], 21);
	state[4] ^= written[1];
	state[5] += rotl64(written[2], 33);
	state[6] ^= written[3];
	state[7] += rotl64(written[4], 45);
	state[8] += written[3];
	state[9] ^= rotl64(written[4], 15);
	state[10] += written[5];
	state[11] ^= rotl64(written[6], 27);
	state[12] += written[7];
	state[13] ^= rotl64(written[0], 39);
	state[14] += written[1];
	state[15] ^= rotl64(written[2], 51);
	return idx;
}

size_t secondary_step(State state, uint8_t *sp, uint64_t step, size_t primary_idx,
	const Line primary_written, Line written)
{
	const uint64_t seed = state[2] ^ rotl64(state[7], 23) ^ state[9] ^ rotl64(state[14], 37) ^
		primary_written[step & 7] ^ (step * CONSTANTS[3]);
	size_t idx = (size_t)(seed & LINE_MASK);
	if (idx == primary_idx) idx ^= 1U;

	Line memory;
	read_line(sp, idx, memory);

	for (size_t j = 0; j < LINE_WORDS; ++j) {
		const uint64_t z = memory[j] + state[(j + 11) & 15] + (step ^ CONSTANTS[(j + 5) & 7]);
		state[j + 8] += rotl64(z, ROTATION_2[j]);
	}
	for (size_t j = 0; j < LINE_WORDS; ++j)
		state[j] = rotl64(state[j] ^ memory[(j + 5) & 7] ^ state[j + 8], ROTATION_1[j]);

	for (size_t j = 0; j < LINE_WORDS; ++j)
		written[j] = memory[j] + state[j] + rotl64(state[j + 8], ROTATION_1[(j + 2) & 7]) +
			(step * CONSTANTS[(j + 6) & 7]);
	write_line(sp, idx, written);

	state[0] += written[7];
	state[1] ^= rotl64(written[0], 13);
	state[2] += written[1];
	state[3] ^= rotl64(written[2], 25);
	state[4] += written[3];
	state[5] ^= rotl64(written[4], 35);
	state[6] += written[5];
	state[7] ^= rotl64(written[6], 49);
	state[8] ^= written[2];
	state[9] += rotl64(written[3], 17);
	state[10] ^= written[4];
	state[11] += rotl64(written[5], 29);
	state[12] ^= written[6];
	state[13] += rotl64(written[7], 43);
	state[14] ^= written[0];
	state[15] += rotl64(written[1], 55);
	return idx;
}

void cross_lane_mix(State state, uint64_t step)
{
	state[0] ^= step;
	state[8] += step * CONSTANTS[2];
	arx_round(state);
	arx_round(state);
}

void checkpoint(State state, uint64_t step, size_t primary_idx, const Line primary_written,
	size_t secondary_idx, const Line secondary_written)
{
	uint8_t buf[512], digest[64];
	size_t n = put_str(buf, 0, CHECKPOINT_DOMAIN);
	n = put_u64(buf, n, step);
	n = put_u64(buf, n, (uint64_t)primary_idx);
	n = put_u64(buf, n, (uint64_t)secondary_idx);
	for (size_t i = 0; i < 16; ++i) n = put_u64(buf, n, state[i]);
	for (size_t i = 0; i < 8; ++i) n = put_u64(buf, n, primary_written[i]);
	for (size_t i = 0; i < 8; ++i) n = put_u64(buf, n, secondary_written[i]);
	mercahash_sha3_512(buf, n, digest);

	for (size_t j = 0; j < LINE_WORDS; ++j) {
		state[j] ^= read_le64(digest + 8 * j);
		state[j + 8] += rotl64(read_le64(digest + 8 * ((j + 3) & 7)), CHECKPOINT_ROTATION[j]);
	}
	arx_round(state);
}

void mix_scratchpad(State state, uint8_t *sp, uint32_t mix_steps)
{
	for (uint64_t step = 1; step <= mix_steps; ++step) {
		Line pw;
		const size_t pidx = primary_step(state, sp, step, pw);
		if (step % SECONDARY_INTERVAL == 0) {
			Line sw;
			const size_t sidx = secondary_step(state, sp, step, pidx, pw, sw);
			if (step % CROSS_LANE_INTERVAL == 0) cross_lane_mix(state, step);
			if (step % CHECKPOINT_INTERVAL == 0) checkpoint(state, step, pidx, pw, sidx, sw);
		}
	}
}

void final_sample(State state, const uint8_t *sp)
{
	for (uint64_t sample = 0; sample < FINAL_READS; ++sample) {
		const uint64_t seed = state[0] ^ rotl64(state[5], 17) ^ state[10] ^ rotl64(state[15], 41) ^
			(sample * CONSTANTS[0]);
		const size_t idx = (size_t)(seed & LINE_MASK);
		Line memory;
		read_line(sp, idx, memory);

		for (size_t j = 0; j < LINE_WORDS; ++j)
			state[j] += memory[j] ^ rotl64(state[j + 8], ROTATION_1[j]) ^ (sample + CONSTANTS[j]);
		for (size_t j = 0; j < LINE_WORDS; ++j)
			state[j + 8] = rotl64(state[j + 8] ^ state[j] ^ memory[(j + 3) & 7], ROTATION_2[j]);

		state[0] ^= (uint64_t)idx;
		state[8] += rotl64((uint64_t)idx, 29);
		if ((sample + 1) % 16 == 0) arx_round(state);
	}
}

void finalize_hash(const State state, const uint8_t *header, uint8_t *out)
{
	uint8_t buf[256];
	size_t n = put_str(buf, 0, FINAL_DOMAIN);
	memcpy(buf + n, header, 80);
	n += 80;
	for (size_t i = 0; i < 16; ++i) n = put_u64(buf, n, state[i]);
	mercahash_sha3_256(buf, n, out);
}

} // namespace

extern "C" void mercahash_sha3_256(const uint8_t *in, size_t len, uint8_t *out32)
{
	sha3(136, in, len, out32, 32);
}

extern "C" void mercahash_sha3_512(const uint8_t *in, size_t len, uint8_t *out64)
{
	sha3(72, in, len, out64, 64);
}

extern "C" void mercahash_v2_hash(const uint8_t *header80, uint8_t *scratch, uint8_t *out32)
{
	State state;
	initial_state(state, header80);
	fill_scratchpad(state, scratch);
	bind_scratchpad(state, scratch, 1);
	mix_scratchpad(state, scratch, MIX_STEPS);
	final_sample(state, scratch);
	finalize_hash(state, header80, out32);
}
