// SPDX-License-Identifier: GPL-3.0-or-later
//
// XHash (Parallax) ccminer bridge: scanhash_xhash + init/free.
//
// Work arrives through the shared KawPoW/ethproxy stratum path (see util.cpp
// and ccminer.cpp): header hash, seed hash, 256-bit target and extranonce
// prefix. The seed hash selects the epoch; every GPU candidate is re-verified
// against the CPU XHash reference before it can become a submitted share.

#include <cuda_runtime.h>
#include <cuda.h>

#include "xhash_core.h"
#include "miner.h"
#include "cuda/helper.cuh"
#include "cuda/selftest_gate.cuh"

#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif

static void   *s_core[MAX_GPUS]   = { 0 };
static bool    s_init[MAX_GPUS]   = { 0 };
static bool    s_selftested[MAX_GPUS] = { 0 };
// this thread's share of the nonce suffix space, inclusive [cursor, last]
struct nonce_range
{
	uint32_t sig;
	bool     set;
	bool     exhausted;
	uint64_t cursor;
	uint64_t last;
};
static nonce_range s_range[MAX_GPUS];
static int     s_epoch[MAX_GPUS]   = { -1 };
static bool    s_nojob_logged[MAX_GPUS] = { 0 };

// Parallax seeds every 720 blocks. If the seed hash is not recognised, fall
// back to the height supplied by the pool.
static int xhash_epoch_for_work(struct work *work)
{
	int seed_epoch = -1;
	bool have_seed = false;
	for (int i = 0; i < 32; i++)
		if (work->kawpow_seed[i]) { have_seed = true; break; }
	if (have_seed)
		seed_epoch = xhash_core_epoch_from_seed(work->kawpow_seed);
	if (seed_epoch >= 0)
		return seed_epoch;
	return (int)(work->height / 720u);
}

extern "C" int scanhash_xhash(int thr_id, struct work *work, uint32_t max_nonce, unsigned long *hashes_done)
{
	const int dev_id = device_map[thr_id];

	// --benchmark: deterministic epoch-0 job with an easy share target.
	if (opt_benchmark && !work->is_kawpow) {
		work->is_kawpow = true;
		work->height = 0;
		for (int i = 0; i < 32; i++) {
			work->kawpow_header[i] = (unsigned char)(i + 1);
			work->kawpow_seed[i] = 0;
		}
		// 2^-24: about one CPU-verified candidate per 16 batches, so the verify cost stays out of the rate
		memset(work->kawpow_target, 0, 32);
		work->kawpow_target[2] = 0x01;
		work->xhash_prefix = 0;
		work->xhash_prefix_len = 0;
	}

	if (!work->is_kawpow) {
		if (!s_nojob_logged[thr_id]) {
			s_nojob_logged[thr_id] = true;
			gpulog(LOG_WARNING, thr_id, "XHash: job has no kawpow header/target");
		}
		*hashes_done = 0;
		return 0;
	}

	// whole search blocks, so the cursor advances by exactly what the grid scans
	const uint32_t throughput = (cuda_default_throughput(thr_id, 1U << 20) + XHASH_SEARCH_THREADS - 1)
		& ~(XHASH_SEARCH_THREADS - 1);
	const int epoch = xhash_epoch_for_work(work);
	if (epoch < 0) {
		gpulog(LOG_ERR, thr_id, "XHash: could not determine epoch from seed/height");
		*hashes_done = 0;
		return 0;
	}

	if (!s_init[thr_id]) {
		// DAG pointer, header and target are per-device constants: a second thread would overwrite them.
		// Scan the device map: gpu_threads misses e.g. -t 3 on two GPUs (threads 0 and 2 on GPU 0).
		for (int t = 0; t < opt_n_threads; t++) {
			if (t != thr_id && device_map[t] == dev_id) {
				gpulog(LOG_ERR, thr_id, "XHash: one CPU thread per GPU only (threads %d and %d on GPU %d, check -t / -d)",
					thr_id, t, dev_id);
				proper_exit(EXIT_CODE_SW_INIT_ERROR);
				*hashes_done = 0;
				return 0;	// proper_exit() returns for every caller but the first
			}
		}
		cudaSetDevice(dev_id);
		if (opt_cudaschedule == -1 && gpu_threads == 1) {
			cudaDeviceReset();
			cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
		}
		s_core[thr_id] = xhash_core_create();
		if (!s_core[thr_id]) {
			gpulog(LOG_ERR, thr_id, "XHash: core init failed");
			return 0;
		}
		gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
			throughput2intensity(throughput), throughput);
		s_init[thr_id] = true;
	}

	int regenerated = 0;
	if (!xhash_core_ensure(s_core[thr_id], epoch, &regenerated)) {
		gpulog(LOG_ERR, thr_id, "XHash: DAG build failed for epoch %d", epoch);
		*hashes_done = 0;
		return 0;
	}
	if (regenerated && !opt_quiet)
		gpulog(LOG_INFO, thr_id, "XHash DAG ready (epoch %d)", epoch);
	s_epoch[thr_id] = epoch;

	if (!s_selftested[thr_id]) {
		/* a mismatch refuses to mine (selftest_gate); a run that could not complete only warns */
		if (getenv("XHASH_SELFTEST_FAULT"))
			gpulog(LOG_WARNING, thr_id, "XHash: SELF-TEST FAULT INJECTION ACTIVE -- for testing only");
		int bad = -1;
		const int st = xhash_core_selftest(s_core[thr_id], epoch, &bad);
		if (st < 0)
			gpulog(LOG_WARNING, thr_id, "XHash self-test could not run, continuing");
		else if (st == 0)
			gpulog(LOG_ERR, thr_id, "XHash self-test FAILED (%s search kernel: GPU mix != CPU reference, epoch %d)",
				bad == 1 ? "dedup" : "standard", epoch);
		else if (!opt_quiet)
			gpulog(LOG_INFO, thr_id, "XHash self-test passed (both search kernels, GPU == CPU on the epoch %d DAG)", epoch);
		selftest_gate(thr_id, "xhash", st != 0);
		s_selftested[thr_id] = true;

		// faster of the two search kernels for this GPU, once the DAG is up (both just passed the self-test)
		if (st > 0) {
			double rates[2];
			const int v = xhash_core_tune(s_core[thr_id], throughput, rates);
			if (v < 0)
				gpulog(LOG_WARNING, thr_id, "XHash: search kernel timing failed, using the standard kernel");
			else if (!opt_quiet)
				gpulog(LOG_INFO, thr_id, "XHash search kernel: standard %.2f MH/s, dedup %.2f MH/s, using %s",
					rates[0] / 1e6, rates[1] / 1e6, v ? "dedup" : "standard");
		}
	}

	// Reset the cursor on a genuinely new job. Not on a new share target: vardiff changes it on the
	// same job, and rescanning from the start would re-submit shares already found (duplicates).
	uint32_t sig = 2166136261u;
	for (int i = 0; i < 32; i++) { sig ^= work->kawpow_header[i]; sig *= 16777619u; }
	for (int i = 0; i < 32; i++) { sig ^= work->kawpow_seed[i]; sig *= 16777619u; }
	sig ^= (uint32_t)epoch; sig *= 16777619u;
	sig ^= (uint32_t)work->xhash_prefix; sig *= 16777619u;
	const unsigned plen = work->xhash_prefix_len;
	sig ^= plen; sig *= 16777619u;
	if (plen >= 8) {
		gpulog(LOG_ERR, thr_id, "XHash: extranonce prefix consumes the whole nonce");
		*hashes_done = 0;
		return 0;
	}
	nonce_range &r = s_range[thr_id];
	if (!r.set || sig != r.sig) {
		r.sig = sig;
		r.set = true;
		// split the suffix space [0, mask] evenly over the miner threads (one per GPU);
		// the first `extra` threads get one nonce more. mask + 1 would overflow at plen 0.
		const uint64_t mask = UINT64_MAX >> (8 * plen);
		const uint64_t n = (uint64_t)opt_n_threads, t = (uint64_t)thr_id;
		const uint64_t per = mask / n, extra = mask % n + 1;
		r.cursor = t * per + (t < extra ? t : extra);
		r.exhausted = per == 0 && t >= extra;
		r.last = r.cursor + per - (t >= extra ? 1 : 0);
	}
	if (r.exhausted) {
		// range done: no other nonces are ours, wait for the next job
		*hashes_done = 0;
		usleep(10000);
		return 0;
	}

	const uint64_t left = r.last - r.cursor;	// nonces left - 1
	const uint32_t batch = left < throughput ? (uint32_t)(left + 1) : throughput;
	const uint64_t start_nonce = work->xhash_prefix | r.cursor;

	uint64_t found_nonce = 0;
	unsigned char mix[32], final[32];
	int rc = xhash_core_search(s_core[thr_id], work->kawpow_header, start_nonce,
		work->kawpow_target, batch, &found_nonce, mix, final);

	*hashes_done = batch;
	if (left == (uint64_t)batch - 1) {
		r.exhausted = true;
		if (opt_debug)
			gpulog(LOG_DEBUG, thr_id, "XHash: nonce range done, waiting for a new job");
	} else
		r.cursor += batch;

	if (rc == 1) {
		work->kawpow_nonce = found_nonce;
		memcpy(work->kawpow_mix, mix, 32);
		work->nonces[0] = (uint32_t)found_nonce;
		work->valid_nonces = 1;
		// Final hash (MSB-first) -> LE words for --show-diff, as in kawpow.
		uint32_t hash_le[8];
		for (int i = 0; i < 8; i++) hash_le[7 - i] = be32dec(final + 4 * i);
		bn_set_target_ratio(work, hash_le, 0);
		return 1;
	}
	if (rc == -2) {
		gpu_increment_reject(thr_id);
		if (!opt_quiet)
			gpulog(LOG_WARNING, thr_id, "XHash result does not validate on CPU!");
	} else if (rc < 0) {
		gpulog(LOG_ERR, thr_id, "XHash: kernel launch failed");
	}
	return 0;
}

extern "C" void free_xhash(int thr_id)
{
	if (!s_init[thr_id]) return;
	if (s_core[thr_id]) { xhash_core_destroy(s_core[thr_id]); s_core[thr_id] = NULL; }
	s_range[thr_id].set = false;
	s_selftested[thr_id] = false;
	s_epoch[thr_id] = -1;
	s_init[thr_id] = false;
}
