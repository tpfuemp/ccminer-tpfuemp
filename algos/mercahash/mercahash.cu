/*
 * MercaHash V2 (Mercatura, MCA) - scanhash, self-test and CPU re-check.
 * One 16 MiB scratchpad per hash in flight; kernels in mercahash_kernels.cuh,
 * host reference in mercahash_ref.cpp (Mercatura Core a2e485b, MIT).
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include <miner.h>
#include "cuda/helper.cuh"
#include "cuda/candidate_report.cuh"
#include "cuda/selftest_gate.cuh"
#include "mercahash_ref.h"

#include "mercahash_kernels.cuh"

/* ---------------- host ---------------- */

static bool init_done[MAX_GPUS] = { 0 };
static uint32_t batch_size[MAX_GPUS];
static uint32_t bind_group[MAX_GPUS];   /* 0 = bind all hashes at once */
static u64 *d_states[MAX_GPUS];
static u64 *d_scratch[MAX_GPUS];
static uint32_t *d_res[MAX_GPUS];
static uint32_t *d_hdrs[MAX_GPUS];
static uint32_t *d_job[MAX_GPUS];       /* header + target, MH_JOB_WORDS */
static uint32_t *d_digests[MAX_GPUS];
static uint8_t *h_scratch[MAX_GPUS];    /* CPU re-check scratchpad */

#define MH_SELFTEST_MAX 8
#define MH_CALL_HASHES  2048   /* minimum hashes per scanhash call */

static cudaError_t mh_run_batch(int thr_id, uint32_t count, uint32_t start_nonce, const uint32_t *hdrs,
	uint32_t *res, uint32_t *digests, bool check_restart)
{
	return mh_launch_batch(count, start_nonce, d_job[thr_id], hdrs, d_states[thr_id], d_scratch[thr_id], res,
		digests, check_restart ? &work_restart[thr_id].restart : NULL, bind_group[thr_id]);
}

/* self-test CUDA failure: out of memory warns and continues, any other error fails closed */
static bool mh_selftest_fault(int thr_id, cudaError_t err)
{
	if (err == cudaErrorMemoryAllocation) {
		gpulog(LOG_WARNING, thr_id, "mercahash self-test: %s", cudaGetErrorString(err));
		s_selftest_cuda_fault = true;
	}
	else if (s_selftest_cuda_error == cudaSuccess) s_selftest_cuda_error = err;
	return false;
}

static void mh_vector_header(unsigned pattern, uint8_t header[80])
{
	for (unsigned i = 0; i < 80; ++i)
		header[i] = pattern == 0 ? 0 : pattern == 1 ? (uint8_t)i : pattern == 2 ? 255 : (uint8_t)((i * 37 + 11) & 255);
	if (pattern >= 4) {
		header[76] = (uint8_t)(pattern - 3);
		header[77] = header[78] = header[79] = 0;
	}
}

static const char *MH_V2_VECTORS[7] = {
	"eb53364febf3cbe079be98c554f125ee3b78cc64d162fb831f4364f0f8b26dd8",
	"98c21c199742ff142100cc795857156909d73ac8fa81012a2803158dc0927b63",
	"306b4fd4000c5605e57f48395daf1e176c8cc92fd72a14440a9d028f4de93d62",
	"1328a9db2db6212d474953c5c5a5e20d91a04179d77c60c460ede9b61015243c",
	"2c3584c45afe5c1d9da5960519512a72fa8c2b12e2fef818ee4a11d9ce1b212d",
	"61660fe9341245f077278ebbf6ccd9f590848fc7ccd0d542fb546dc4944f575e",
	"921ed70fbd12e3cd51f03e34bfed923cc96e874ad22b05379c6ae14c610c8ede",
};

static void mh_hex(const uint8_t *p, size_t n, char *out)
{
	for (size_t i = 0; i < n; ++i) sprintf(out + 2 * i, "%02x", p[i]);
}

/*
 * Init self-test, fail closed:
 *  kat   the 7 Core test vectors on the GPU and on the host reference
 *  scan  nonce mode over vector 3's header, nonces 0x00ffffff..0x01000002, against the host
 *  neg   a flipped header bit must change the digest
 */
static bool mh_selftest(int thr_id)
{
	uint8_t hdrs[MH_SELFTEST_MAX * 80];
	uint32_t digests[MH_SELFTEST_MAX * 8];
	char hex[65];
	bool ok_kat = true, ok_scan = true, ok_neg = true;

	for (unsigned p = 0; p < 7; p++) mh_vector_header(p, hdrs + p * 80);
	memcpy(hdrs + 7 * 80, hdrs + 0 * 80, 80);
	hdrs[7 * 80 + 5] ^= 0x10;                                   /* neg */

	cudaError_t err = cudaMemcpy(d_hdrs[thr_id], hdrs, sizeof(hdrs), cudaMemcpyHostToDevice);
	if (err == cudaSuccess) err = mh_run_batch(thr_id, 8, 0, d_hdrs[thr_id], NULL, d_digests[thr_id], false);
	if (err == cudaSuccess) err = cudaMemcpy(digests, d_digests[thr_id], sizeof(digests), cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
		return selftest_gate(thr_id, "mercahash", mh_selftest_fault(thr_id, err));

	for (unsigned p = 0; p < 7; p++) {
		uint8_t ref[32];
		mh_hex((const uint8_t *)(digests + p * 8), 32, hex);
		if (strcmp(hex, MH_V2_VECTORS[p])) {
			gpulog(LOG_ERR, thr_id, "mercahash self-test kat: vector %u GPU %s", p, hex);
			ok_kat = false;
		}
		mercahash_v2_hash(hdrs + p * 80, h_scratch[thr_id], ref);
		mh_hex(ref, 32, hex);
		if (strcmp(hex, MH_V2_VECTORS[p])) {
			gpulog(LOG_ERR, thr_id, "mercahash self-test kat: vector %u CPU %s", p, hex);
			ok_kat = false;
		}
	}
	if (!memcmp(digests + 7 * 8, digests, 32)) {
		gpulog(LOG_ERR, thr_id, "mercahash self-test neg: a flipped header bit left the digest unchanged");
		ok_neg = false;
	}

	/* scan leg: job header = vector 3, nonce word = be32 of the nonce */
	uint32_t hw[MH_JOB_WORDS] = { 0 };
	memcpy(hw, hdrs + 3 * 80, 80);
	const uint32_t scan0 = 0x00ffffffu;
	err = cudaMemcpy(d_job[thr_id], hw, sizeof(hw), cudaMemcpyHostToDevice);
	if (err == cudaSuccess) err = mh_run_batch(thr_id, 4, scan0, NULL, NULL, d_digests[thr_id], false);
	if (err == cudaSuccess) err = cudaMemcpy(digests, d_digests[thr_id], 4 * 32, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
		return selftest_gate(thr_id, "mercahash", mh_selftest_fault(thr_id, err));
	for (unsigned k = 0; k < 4; k++) {
		uint8_t h[80], ref[32];
		memcpy(h, hw, 80);
		be32enc(h + 76, scan0 + k);
		mercahash_v2_hash(h, h_scratch[thr_id], ref);
		if (memcmp(ref, digests + k * 8, 32)) {
			mh_hex((const uint8_t *)(digests + k * 8), 32, hex);
			gpulog(LOG_ERR, thr_id, "mercahash self-test scan: nonce %08x GPU %s differs from CPU", scan0 + k, hex);
			ok_scan = false;
		}
	}
	mh_hex((const uint8_t *)(digests + 1 * 8), 32, hex);
	if (strcmp(hex, MH_V2_VECTORS[4])) {
		gpulog(LOG_ERR, thr_id, "mercahash self-test scan: nonce 01000000 gave %s", hex);
		ok_scan = false;
	}

	return selftest_gate(thr_id, "mercahash", ok_kat && ok_scan && ok_neg);
}

/* -D, once per thread: the first 64 digests of the first batch vs the host reference */
static void mh_debug_differential(int thr_id, const uint32_t *endiandata, uint32_t start, uint32_t n)
{
	uint32_t *dig = (uint32_t *)malloc((size_t)n * 32);
	if (!dig) return;
	if (cudaMemcpy(dig, d_digests[thr_id], (size_t)n * 32, cudaMemcpyDeviceToHost) == cudaSuccess) {
		uint32_t bad = 0, checked = 0;
		uint8_t h[80], ref[32];
		memcpy(h, endiandata, 80);
		for (uint32_t k = 0; k < n && k < 64; k++, checked++) {
			be32enc(h + 76, start + k);
			mercahash_v2_hash(h, h_scratch[thr_id], ref);
			if (memcmp(ref, dig + k * 8, 32)) bad++;
		}
		gpulog(bad ? LOG_ERR : LOG_DEBUG, thr_id, "mercahash differential: %u/%u GPU digests differ from the CPU",
			bad, checked);
	}
	free(dig);
}

extern "C" int scanhash_mercahash(int thr_id, struct work *work, uint32_t max_nonce, unsigned long *hashes_done)
{
	uint32_t *pdata = work->data;
	uint32_t *ptarget = work->target;
	static __thread bool diff_done = false;
	/* the benchmark restarts each call at nonce 0 on the same header: keep a cursor */
	static uint32_t bench_cursor[MAX_GPUS];

	if (opt_benchmark) {
		ptarget[7] = 0x0000ffff;   /* ~1 candidate per 65536 hashes */
		pdata[19] = bench_cursor[thr_id];
		max_nonce = UINT32_MAX;
	}

	if (!init_done[thr_id]) {
		const int dev_id = device_map[thr_id];
		cudaSetDevice(dev_id);
		if (opt_cudaschedule == -1 && gpu_threads == 1) {
			cudaDeviceReset();
			cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
		}
		CUDA_LOG_ERROR();

		size_t free_mem = 0, total_mem = 0;
		cudaMemGetInfo(&free_mem, &total_mem);
		const size_t reserve = 512u << 20;
		uint32_t fit = free_mem > reserve ? (uint32_t)((free_mem - reserve) / MERCAHASH_V2_SCRATCHPAD_BYTES) : 0;
		if (gpu_threads > 1) fit /= gpu_threads;
		uint32_t n = cuda_default_throughput(thr_id, fit);
		if (n > fit) n = fit;
		if (n > MH_TPB) n -= n % MH_TPB;
		if (n < MH_SELFTEST_MAX) {
			gpulog(LOG_ERR, thr_id, "mercahash needs %u MiB of free VRAM per hash in flight, %u MiB free",
				MERCAHASH_V2_SCRATCHPAD_BYTES >> 20, (unsigned)(free_mem >> 20));
			proper_exit(EXIT_CODE_CUDA_ERROR);
			return -1;   /* proper_exit returns if an exit is already running */
		}
		batch_size[thr_id] = n;
		/* sm_8x: bind in two halves, +3.7 % (RTX 3060); sm_61 loses 6 % that way */
		bind_group[thr_id] = device_sm[dev_id] >= 800 ? (n + 1) / 2 : 0;

		CUDA_SAFE_CALL(cudaMalloc(&d_scratch[thr_id], (size_t)n * MERCAHASH_V2_SCRATCHPAD_BYTES));
		CUDA_SAFE_CALL(cudaMalloc(&d_states[thr_id], (size_t)n * 16 * sizeof(u64)));
		CUDA_SAFE_CALL(cudaMalloc(&d_res[thr_id], 2 * sizeof(uint32_t)));
		CUDA_SAFE_CALL(cudaMalloc(&d_hdrs[thr_id], MH_SELFTEST_MAX * 80));
		CUDA_SAFE_CALL(cudaMalloc(&d_job[thr_id], MH_JOB_WORDS * sizeof(uint32_t)));
		CUDA_SAFE_CALL(cudaMalloc(&d_digests[thr_id], (size_t)n * 32));
		h_scratch[thr_id] = (uint8_t *)malloc(MERCAHASH_V2_SCRATCHPAD_BYTES);
		if (!h_scratch[thr_id]) {
			gpulog(LOG_ERR, thr_id, "mercahash: out of host memory");
			proper_exit(EXIT_CODE_SW_INIT_ERROR);
			return -1;
		}
		gpulog(LOG_INFO, thr_id, "mercahash: %u hashes in flight (%u MiB scratchpads)", n,
			(unsigned)(((size_t)n * MERCAHASH_V2_SCRATCHPAD_BYTES) >> 20));

		mh_selftest(thr_id);
		if (abort_flag)
			return -1;
		init_done[thr_id] = true;
	}

	uint32_t _ALIGN(64) endiandata[20];
	for (int k = 0; k < 20; k++)
		be32enc(&endiandata[k], pdata[k]);
	{
		uint32_t job[MH_JOB_WORDS];
		memcpy(job, endiandata, 80);
		memcpy(job + 20, ptarget, 32);
		const cudaError_t err = cudaMemcpy(d_job[thr_id], job, sizeof(job), cudaMemcpyHostToDevice);
		if (err != cudaSuccess) {
			gpulog(LOG_ERR, thr_id, "mercahash: CUDA error %s", cudaGetErrorString(err));
			proper_exit(EXIT_CODE_CUDA_ERROR);
			return -1;
		}
	}

	/* batches until MH_CALL_HASHES are done (the rate statistics skip calls under 1000
	 * hashes), a candidate turns up, or the work changes */
	const uint32_t first = pdata[19];
	if (first >= max_nonce) { *hashes_done = 0; return 0; }
	uint32_t start = first, res[2] = { UINT32_MAX, UINT32_MAX };
	*hashes_done = 0;
	work->valid_nonces = 0;
	do {
		uint32_t n = batch_size[thr_id];
		if ((uint64_t)start + n > max_nonce) n = max_nonce - start;

		cudaMemcpy(d_res[thr_id], res, sizeof(res), cudaMemcpyHostToDevice);
		const bool want_digests = opt_debug && !diff_done;
		const cudaError_t berr = mh_run_batch(thr_id, n, start, NULL, d_res[thr_id], want_digests ? d_digests[thr_id] : NULL, true);
		if (berr == MH_RESTARTED)
			return 0;          /* the abandoned batch is not counted, earlier ones are */
		if (berr != cudaSuccess) {
			gpulog(LOG_ERR, thr_id, "mercahash: CUDA error %s", cudaGetErrorString(berr));
			proper_exit(EXIT_CODE_CUDA_ERROR);
			return -1;
		}
		if (want_digests) {
			mh_debug_differential(thr_id, endiandata, start, n);
			diff_done = true;
		}

		cudaMemcpy(res, d_res[thr_id], sizeof(res), cudaMemcpyDeviceToHost);
		*hashes_done += n;
		/* last scanned nonce (the miner loop adds one); a third candidate per batch is dropped */
		pdata[19] = start + n - 1;
		bench_cursor[thr_id] = start + n;
		start += n;
	} while (res[0] == UINT32_MAX && *hashes_done < MH_CALL_HASHES && start < max_nonce &&
		!work_restart[thr_id].restart);

	for (int i = 0; i < 2; i++) {
		if (res[i] == UINT32_MAX) break;
		uint32_t _ALIGN(64) vhash[8];
		be32enc(&endiandata[19], res[i]);
		mercahash_v2_hash((const uint8_t *)endiandata, h_scratch[thr_id], (uint8_t *)vhash);
		if (fulltest(vhash, ptarget)) {
			const int k = work->valid_nonces++;
			work->nonces[k] = res[i];
			if (k == 0) work_set_target_ratio(work, vhash);
			else bn_set_target_ratio(work, vhash, 1);
		} else {
			gpu_increment_reject(thr_id);
			if (!opt_quiet)
				gpulog(LOG_WARNING, thr_id, "result for %08x does not validate on CPU!", res[i]);
		}
	}
	return work->valid_nonces;
}

extern "C" void free_mercahash(int thr_id)
{
	if (!init_done[thr_id])
		return;
	cudaDeviceSynchronize();
	cudaFree(d_scratch[thr_id]);
	cudaFree(d_states[thr_id]);
	cudaFree(d_res[thr_id]);
	cudaFree(d_hdrs[thr_id]);
	cudaFree(d_job[thr_id]);
	cudaFree(d_digests[thr_id]);
	free(h_scratch[thr_id]);
	h_scratch[thr_id] = NULL;
	init_done[thr_id] = false;
	cudaDeviceSynchronize();
}
