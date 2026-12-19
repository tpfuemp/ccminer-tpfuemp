/*
 * HoohashV110 (PEPEPOW) - ccminer host glue (scanhash + free).
 *
 *   - Input : be32enc the 20 work words -> raw 80-byte header.
 *   - Output: the digest is big-endian; the kernel stores it byte-reversed so
 *             cuda_check_hash / fulltest (word 7 = MSB) work.
 *   - Difficulty: 2^16 share-target factor, set in ccminer.cpp.
 *
 * Every candidate is re-hashed on the CPU with the node's reference code
 * (ref/hoohash.c, MIT, vendored unchanged) and submitted on THAT digest. The old
 * reason for skipping it, "MSVC libm != consensus glibc", did not survive a
 * measurement: the reference built with MSVC 19.44 (UCRT, /O2 /MT, the miner's
 * flags) and with glibc 2.35 gave byte-identical digests on 11,004,136 nonces
 * (2026-11-23), and PePe nodes now build it with openlibm, which agrees too.
 * The init self-test checks this CPU path against a real block as well.
 */
#include "miner.h"
#include "cuda/helper.cuh"

// The reference, compiled in this TU: its "../blake3.h" is algos/hoohash/blake3.h,
// a shim onto cuda/blake3_device.cuh. Every math call in it takes a double, so C++
// overload resolution picks the same functions as C. MSBuild does not track this
// include: touch hoohash.cu after editing anything under ref/.
#include "ref/hoohash.c"

// Big-endian digest of a raw 80-byte header; the init self-test calls it too.
extern "C" void hoohash_ref_hash(const void* hdr80, uint8_t out_be[32])
{
	hoohashv110(hdr80, 80, out_be);
}

// CPU digest of one nonce in the kernel's layout (byte-reversed, word 7 = MSB).
static void hoohash_cpu_vhash(const uint32_t* endiandata, uint32_t nonce, uint32_t* vhash)
{
	uint32_t _ALIGN(64) hdr[20];
	uint8_t be[32];
	memcpy(hdr, endiandata, 80);
	be32enc(&hdr[19], nonce);
	hoohashv110(hdr, 80, be);
	uint8_t* v = (uint8_t*)vhash;
	for (int i = 0; i < 32; i++) v[i] = be[31 - i];
}

// CPU check of a candidate; a GPU/CPU split is a kernel fault worth its own line.
static bool hoohash_check(int thr_id, const uint32_t* endiandata, const uint32_t* d_slot,
	uint32_t nonce, const uint32_t* ptarget, uint32_t* vhash)
{
	uint32_t _ALIGN(64) gpu[8];
	cudaMemcpy(gpu, d_slot, 32, cudaMemcpyDeviceToHost);
	hoohash_cpu_vhash(endiandata, nonce, vhash);
	if (memcmp(gpu, vhash, 32) != 0)
		gpulog(LOG_WARNING, thr_id, "GPU/CPU digest mismatch for nonce %08x", nonce);
	return vhash[7] <= ptarget[7] && fulltest(vhash, ptarget);
}

#define HOOHASH_DEFAULT_THROUGHPUT (1U << 21)   // measured over 2^20: 1080 Ti +4 %, 3060 +1 %
#define HOOSAT_DEFAULT_THROUGHPUT  (1U << 20)   // HTN jobs change every ~0.5 s: keep the batch short

static uint32_t* d_hash[MAX_GPUS];
static uint32_t* d_amb[MAX_GPUS];    // 1 + throughput words: the Q22 kernel's fallback list
static bool init[MAX_GPUS] = { 0 };

// launchers from cuda_hoohashv110.cu
extern "C" void hoohash_setBlock(const void* endiandata);
extern "C" void hoohash_gen_matrix(const void* endiandata);
extern "C" void hoohash_forget_matrix(void);
extern "C" bool hoohash_cpu_hash(uint32_t threads, uint32_t startNonce, uint32_t* d_hash, uint32_t* d_amb);
extern "C" bool hoohash_device_selftest(int thr_id);

extern "C" int scanhash_hoohash(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{
	uint32_t* pdata = work->data;
	uint32_t* ptarget = work->target;
	const uint32_t first_nonce = pdata[19];
	const int dev_id = device_map[thr_id];

	uint32_t throughput = cuda_default_throughput(thr_id, HOOHASH_DEFAULT_THROUGHPUT);
	throughput &= 0xffffffc0u; // multiple of 64
	if (init[thr_id])
		throughput = min(throughput, max_nonce - first_nonce);

	// loose enough to produce candidates within the fixed benchmark window
	if (opt_benchmark)
		((uint32_t*)ptarget)[7] = 0x0000ffff;

	if (!init[thr_id])
	{
		// header and matrix are per-device symbols: a second thread on the GPU would overwrite them.
		// Scan the device map: gpu_threads misses e.g. -t 3 on two GPUs (threads 0 and 2 on GPU 0).
		for (int t = 0; t < opt_n_threads; t++) {
			if (t != thr_id && device_map[t] == dev_id) {
				gpulog(LOG_ERR, thr_id, "Hoohash: one CPU thread per GPU only (threads %d and %d on GPU %d, check -t / -d)",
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
		hoohash_forget_matrix();   // after a device reset the cached matrix is gone
		gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
			throughput2intensity(throughput), throughput);

		// fail-closed: exits on a KAT mismatch
		if (hoohash_device_selftest(thr_id))
			gpulog(LOG_INFO, thr_id, "HoohashV110 self-test OK (real-block KAT on both GPU kernels and CPU, range diff, negative)");

		// 16 words/entry: cuda_check_hash (cuda_checkhash_64) strides 64-byte slots.
		CUDA_CALL_OR_RET_X(cudaMalloc(&d_hash[thr_id], 16 * sizeof(uint32_t) * throughput), 0);
		CUDA_CALL_OR_RET_X(cudaMalloc(&d_amb[thr_id], sizeof(uint32_t) * ((size_t)throughput + 1)), 0);
		cuda_check_cpu_init(thr_id, throughput);

		init[thr_id] = true;
	}

	uint32_t _ALIGN(64) endiandata[20];
	for (int k = 0; k < 20; k++)
		be32enc(&endiandata[k], pdata[k]);

	hoohash_setBlock(endiandata);
	hoohash_gen_matrix(endiandata); // regenerated only when the header (nonce aside) changes
	cuda_check_cpu_setTarget(ptarget);

	do {
		if (!hoohash_cpu_hash(throughput, pdata[19], d_hash[thr_id], d_amb[thr_id])) {
			gpulog(LOG_ERR, thr_id, "HoohashV110: kernel launch failed");
			return -1;
		}
		cudaDeviceSynchronize();

		*hashes_done = pdata[19] - first_nonce + throughput;

		work->nonces[0] = cuda_check_hash(thr_id, throughput, pdata[19], d_hash[thr_id]);
		if (work->nonces[0] != UINT32_MAX)
		{
			uint32_t _ALIGN(64) vhash[8];
			const uint32_t idx0 = work->nonces[0] - pdata[19];

			if (hoohash_check(thr_id, endiandata, d_hash[thr_id] + idx0 * 16,
			                  work->nonces[0], ptarget, vhash))
			{
				work->valid_nonces = 1;
				work_set_target_ratio(work, vhash);
				work->nonces[1] = cuda_check_hash_suppl(thr_id, throughput, pdata[19], d_hash[thr_id], 1);
				if (work->nonces[1] != UINT32_MAX)
				{
					const uint32_t idx1 = work->nonces[1] - pdata[19];
					// Guard the second nonce like the first.
					if (hoohash_check(thr_id, endiandata, d_hash[thr_id] + idx1 * 16,
					                  work->nonces[1], ptarget, vhash))
					{
						bn_set_target_ratio(work, vhash, 1);
						work->valid_nonces++;
					}
					pdata[19] = max(work->nonces[0], work->nonces[1]) + 1;
				}
				else
				{
					pdata[19] = work->nonces[0] + 1;
				}
				return work->valid_nonces;
			}
			else
			{
				// also the screen-pass/fulltest-fail case; resume re-scans the tail
				gpu_increment_reject(thr_id);
				if (!opt_quiet)
					gpulog(LOG_WARNING, thr_id, "result for %08x does not validate!", work->nonces[0]);
				pdata[19] = work->nonces[0] + 1;
				continue;
			}
		}

		if ((uint64_t)throughput + pdata[19] >= max_nonce) {
			pdata[19] = max_nonce;
			break;
		}
		pdata[19] += throughput;

	} while (pdata[19] < max_nonce && !work_restart[thr_id].restart);

	*hashes_done = pdata[19] - first_nonce;
	return 0;
}

extern "C" void free_hoohash(int thr_id)
{
	if (!init[thr_id])
		return;

	cudaDeviceSynchronize();
	cudaFree(d_hash[thr_id]);
	cudaFree(d_amb[thr_id]);
	cuda_check_cpu_free(thr_id);
	cudaDeviceSynchronize();
	init[thr_id] = false;
}

/* ===========================================================================
 * Hoosat (HTN): same V110 core, HTND's pre-image (hoosat_ref.h), 64-bit nonce,
 * htn-stratum-bridge jobs (pre-PoW hash + timestamp, see core/util.cpp).
 *
 * The nonce is extranonce (top bytes, if the bridge sets one) | a per-GPU cursor;
 * the kernel scans the low 32 bits of it, so a launch never crosses a 2^32 edge.
 * Every candidate is re-hashed on the CPU, and the submitted PoW hash is the
 * CPU's (the bridge recomputes it and rejects the share unless it matches).
 */
#include "hoosat_ref.h"

typedef double hoo_mat_t[64][64];
static hoo_mat_t* s_htn_mat[MAX_GPUS];          // CPU matrix of the current job, per thread
static uint8_t    s_htn_mat_seed[MAX_GPUS][32];
static bool       s_htn_mat_ok[MAX_GPUS];
static uint32_t*  d_htn_hash[MAX_GPUS];
static uint32_t*  d_htn_amb[MAX_GPUS];          // 1 + throughput words: fallback list
static bool       s_htn_init[MAX_GPUS];
static uint64_t   s_htn_cursor[MAX_GPUS];
// The job the cursor belongs to, compared exactly (a hash key could let a new job keep
// the old one's device symbols).
struct hoosat_job_key {
	uint8_t  prepow[32];
	int64_t  ts;
	uint64_t prefix;
	unsigned prefix_len;
};
static hoosat_job_key s_htn_job[MAX_GPUS];
static bool       s_htn_job_set[MAX_GPUS];
// The last launch, still in d_htn_hash: a call that resumes inside it (after a find) checks
// the rest of the buffer instead of hashing it again.
static uint64_t   s_htn_buf_start[MAX_GPUS];
static uint32_t   s_htn_buf_n[MAX_GPUS];
static bool       s_htn_buf_ok[MAX_GPUS];

// HTND mainnet vector 0 as the benchmark job (pool jobs replace it).
static const uint8_t htn_bench_prepow[32] = {
	0x1a,0x15,0xbf,0xf2, 0x4e,0xb2,0x72,0xda, 0x4a,0xdc,0x88,0x0d, 0xba,0x1d,0xd1,0x7c,
	0xee,0x20,0x4d,0xc1, 0x2d,0x03,0x9e,0x92, 0xe7,0x6b,0x2d,0xc7, 0x34,0xe1,0x7c,0x73
};
static const int64_t htn_bench_ts = 1791717730261LL;

// The init self-test's CPU leg (not on a mining path: allocates its own matrix).
extern "C" void hoosat_ref_pow(const uint8_t prePow[32], int64_t ts, uint64_t nonce, uint8_t out[32])
{
	hoo_mat_t* m = (hoo_mat_t*)malloc(sizeof(hoo_mat_t));
	if (!m) { memset(out, 0xff, 32); return; }
	generateHoohashMatrix(prePow, *m);
	hoosat_pow_mat(*m, prePow, ts, nonce, out);
	free(m);
}

extern "C" bool hoosat_device_selftest(int thr_id);
extern "C" void hoosat_setJob(const uint8_t prePow[32], int64_t ts);
extern "C" bool hoosat_cpu_hash(uint32_t threads, uint32_t startNonce, uint32_t nonceHi, uint32_t* d_hash, uint32_t* d_amb);

// CPU check of one candidate. out = the PoW hash bytes; vhash = the same as LE words
// (word 7 = MSW), which is the PoW value HTND compares with the target.
static bool hoosat_check(int thr_id, const uint8_t prePow[32], int64_t ts, uint64_t nonce,
	const uint32_t* d_slot, const uint32_t* ptarget, uint8_t out[32], uint32_t* vhash)
{
	if (!s_htn_mat_ok[thr_id] || memcmp(s_htn_mat_seed[thr_id], prePow, 32)) {
		generateHoohashMatrix(prePow, *s_htn_mat[thr_id]);
		memcpy(s_htn_mat_seed[thr_id], prePow, 32);
		s_htn_mat_ok[thr_id] = true;
	}
	uint8_t gpu[32];
	cudaMemcpy(gpu, d_slot, 32, cudaMemcpyDeviceToHost);
	hoosat_pow_mat(*s_htn_mat[thr_id], prePow, ts, nonce, out);
	if (memcmp(gpu, out, 32) != 0)
		gpulog(LOG_WARNING, thr_id, "GPU/CPU digest mismatch for nonce %016llx", (unsigned long long)nonce);
	for (int i = 0; i < 8; i++)
		vhash[i] = le32dec(out + 4 * i);
	return vhash[7] <= ptarget[7] && fulltest(vhash, ptarget);
}

extern "C" int scanhash_hoosat(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{
	uint32_t* ptarget = work->target;
	const int dev_id = device_map[thr_id];
	*hashes_done = 0;

	uint32_t throughput = cuda_default_throughput(thr_id, HOOSAT_DEFAULT_THROUGHPUT);
	throughput &= 0xffffffc0u;
	if (!throughput) throughput = 64;

	if (!s_htn_init[thr_id])
	{
		// prePow, midstate and matrix are per-device symbols: a second thread on the GPU would overwrite them.
		// Scan the device map: gpu_threads misses e.g. -t 3 on two GPUs (threads 0 and 2 on GPU 0).
		for (int t = 0; t < opt_n_threads; t++) {
			if (t != thr_id && device_map[t] == dev_id) {
				gpulog(LOG_ERR, thr_id, "Hoosat: one CPU thread per GPU only (threads %d and %d on GPU %d, check -t / -d)",
					thr_id, t, dev_id);
				proper_exit(EXIT_CODE_SW_INIT_ERROR);
				return 0;	// proper_exit() returns for every caller but the first
			}
		}
		cudaSetDevice(dev_id);
		if (opt_cudaschedule == -1 && gpu_threads == 1) {
			cudaDeviceReset();
			cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
		}
		gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
			throughput2intensity(throughput), throughput);

		// fail-closed: exits on a KAT mismatch
		if (hoosat_device_selftest(thr_id))
			gpulog(LOG_INFO, thr_id, "HoohashV110 (HTN) self-test OK (mainnet vector on both GPU kernels and CPU, range diff, negative)");

		s_htn_mat[thr_id] = (hoo_mat_t*)malloc(sizeof(hoo_mat_t));
		if (!s_htn_mat[thr_id]) {
			gpulog(LOG_ERR, thr_id, "Hoosat: out of host memory");
			return -1;
		}
		s_htn_mat_ok[thr_id] = false;
		if (cudaMalloc(&d_htn_hash[thr_id], 16 * sizeof(uint32_t) * throughput) != cudaSuccess ||
		    cudaMalloc(&d_htn_amb[thr_id], sizeof(uint32_t) * ((size_t)throughput + 1)) != cudaSuccess) {
			// undo the partial init, so the retry on the next call does not leak it
			cudaFree(d_htn_hash[thr_id]);
			d_htn_hash[thr_id] = NULL;
			free(s_htn_mat[thr_id]);
			s_htn_mat[thr_id] = NULL;
			gpulog(LOG_ERR, thr_id, "Hoosat: could not allocate the CUDA hash buffers");
			return 0;
		}
		cuda_check_cpu_init(thr_id, throughput);
		s_htn_job_set[thr_id] = false;   // the self-test left its own job in the device symbols
		s_htn_buf_ok[thr_id] = false;
		s_htn_init[thr_id] = true;
	}

	const uint8_t* prePow = work->kawpow_header;
	int64_t ts = work->hoosat_ts;
	if (opt_benchmark) {
		static const uint8_t zero[32] = { 0 };
		if (!memcmp(prePow, zero, 32)) { prePow = htn_bench_prepow; ts = htn_bench_ts; }
		// ~1 candidate per 2^24 nonces (every few seconds): exercises the CPU re-verify,
		// whose time on drain calls is outside the rate (see below), without skewing it
		ptarget[7] = 0x000000ff;
	}
	const unsigned plen = work->xhash_prefix_len;
	if (plen > 7) {
		gpulog(LOG_ERR, thr_id, "Hoosat: extranonce consumes the whole nonce");
		return 0;
	}

	// New job (or a new extranonce): upload it and restart the cursor. A new share
	// target alone keeps the cursor, or shares already sent would be found again.
	hoosat_job_key &job = s_htn_job[thr_id];
	if (!s_htn_job_set[thr_id] || job.ts != ts || job.prefix != work->xhash_prefix ||
	    job.prefix_len != plen || memcmp(job.prepow, prePow, sizeof(job.prepow))) {
		memcpy(job.prepow, prePow, sizeof(job.prepow));
		job.ts = ts;
		job.prefix = work->xhash_prefix;
		job.prefix_len = plen;
		s_htn_job_set[thr_id] = true;
		hoosat_setJob(prePow, ts);
		s_htn_buf_ok[thr_id] = false;
		// disjoint per-GPU ranges: GPU index in the top byte of the bits the extranonce leaves
		const unsigned bits = 64 - 8 * plen;
		s_htn_cursor[thr_id] = bits > 8 ? (uint64_t)thr_id << (bits - 8) : 0;
	}
	const uint64_t mask = (~0ULL) >> (8 * plen);
	const uint64_t cursor = s_htn_cursor[thr_id] & mask;
	const uint64_t start = (work->xhash_prefix & ~mask) | cursor;
	const uint32_t lo = (uint32_t)start, hi = (uint32_t)(start >> 32);
	cuda_check_cpu_setTarget(ptarget);

	// Resuming inside the last launch (same job, after a find): check the rest of its
	// hashes. Otherwise launch. base = launch start, pos = first unchecked slot.
	uint64_t base = start;
	uint32_t pos = 0, n;
	const uint64_t bs = s_htn_buf_start[thr_id];
	if (s_htn_buf_ok[thr_id] && start > bs && start - bs < s_htn_buf_n[thr_id]) {
		base = bs;
		pos = (uint32_t)(start - bs);
		n = s_htn_buf_n[thr_id];
	} else {
		n = throughput;
		if ((uint64_t)lo + n > 0x100000000ULL)
			n = (uint32_t)(0x100000000ULL - lo);   // stop at the 2^32 edge; the next call carries
		s_htn_buf_ok[thr_id] = false;
		if (!hoosat_cpu_hash(n, lo, hi, d_htn_hash[thr_id], d_htn_amb[thr_id])) {
			gpulog(LOG_ERR, thr_id, "Hoosat: kernel launch failed");
			return -1;
		}
		cudaDeviceSynchronize();
		s_htn_buf_start[thr_id] = base;
		s_htn_buf_n[thr_id] = n;
		s_htn_buf_ok[thr_id] = true;
	}

	// Rate credit: the whole launch on the call that ran it, 1 on a drain call. ccminer
	// averages per-call rates unweighted and drops calls under 1000 hashes, so a drain
	// call (the rest of a launch in ~1 ms) must not count as a sample; 0 would zero the
	// reported total. Overcounts one nonce per find.
	*hashes_done = pos ? 1 : n;
	s_htn_cursor[thr_id] = (cursor + (n - pos)) & mask;

	// Start 0: the checker returns the lowest slot index, never UINT32_MAX for a real
	// candidate. A nonce start would make a find at nonce 0xffffffff read as "none".
	const uint32_t slot = cuda_check_hash(thr_id, n - pos, 0, d_htn_hash[thr_id] + (size_t)pos * 16);
	if (slot == UINT32_MAX)
		return 0;

	const uint32_t idx = pos + slot;
	const uint32_t found = (uint32_t)base + idx;
	const uint64_t nonce = ((uint64_t)hi << 32) | found;
	uint8_t out[32];
	uint32_t _ALIGN(64) vhash[8];
	// resume just past the candidate; the next call checks the rest of this launch
	s_htn_cursor[thr_id] = (cursor + (idx + 1 - pos)) & mask;
	if (hoosat_check(thr_id, prePow, ts, nonce, d_htn_hash[thr_id] + (size_t)idx * 16, ptarget, out, vhash)) {
		work->kawpow_nonce = nonce;
		memcpy(work->kawpow_mix, out, 32);
		work->nonces[0] = found;
		work->valid_nonces = 1;
		work_set_target_ratio(work, vhash);
		return 1;
	}
	gpu_increment_reject(thr_id);
	if (!opt_quiet)
		gpulog(LOG_WARNING, thr_id, "result for %016llx does not validate!", (unsigned long long)nonce);
	return 0;
}

extern "C" void free_hoosat(int thr_id)
{
	if (!s_htn_init[thr_id])
		return;

	cudaDeviceSynchronize();
	cudaFree(d_htn_hash[thr_id]);
	cudaFree(d_htn_amb[thr_id]);
	cuda_check_cpu_free(thr_id);
	free(s_htn_mat[thr_id]);
	s_htn_mat[thr_id] = NULL;
	s_htn_mat_ok[thr_id] = false;
	s_htn_job_set[thr_id] = false;
	s_htn_buf_ok[thr_id] = false;
	cudaDeviceSynchronize();
	s_htn_init[thr_id] = false;
}
