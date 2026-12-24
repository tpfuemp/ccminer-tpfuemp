// SPDX-License-Identifier: GPL-3.0-or-later
/* FDCXHash (FearDC): scanhash, dataset build, self-test, CPU re-check */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <miner.h>
#include "cuda/helper.cuh"
#include "cuda/selftest_gate.cuh"
#include "fdcxhash_kernel.cuh"
#include "fdcxhash_kat.h"

/* algos/kawpow/cuda_kawpow.cu */
extern "C" cudaError_t kawpow_generate_dag_cpu(
	const uint32_t *d_light, uint32_t *d_dag, uint32_t dag_nodes, uint32_t light_nodes, uint32_t parents);

#define FDCX_ST_NONCES 64
#define FDCX_ST_ITEMS  64

static bool init_done[MAX_GPUS] = { 0 };
static uint4 *d_dag[MAX_GPUS];
static fdcx_job *d_job[MAX_GPUS];
static uint32_t *d_res[MAX_GPUS];
static uint32_t *d_digests[MAX_GPUS];

static cudaError_t fdcx_set_job(int thr_id, const uint8_t *header80, const uint32_t *target)
{
	fdcx_job job;
	blake3_prefix(header80, 1, job.mid);
	memcpy(job.tail, header80 + 64, 12);
	job.target[0] = target[6];
	job.target[1] = target[7];
	return cudaMemcpy(d_job[thr_id], &job, sizeof(job), cudaMemcpyHostToDevice);
}

/* res: the two lowest candidates, UINT32_MAX if none */
static cudaError_t fdcx_scan(int thr_id, uint32_t start, uint32_t n, uint32_t res[2])
{
	res[0] = res[1] = UINT32_MAX;
	cudaError_t err = cudaMemcpy(d_res[thr_id], res, 8, cudaMemcpyHostToDevice);
	if (err != cudaSuccess) return err;
	fdcx_search<false> <<< (n + FDCX_TPB - 1) / FDCX_TPB, FDCX_TPB >>>
		(n, start, d_dag[thr_id], d_job[thr_id], d_res[thr_id], NULL);
	if ((err = cudaGetLastError()) != cudaSuccess) return err;
	return cudaMemcpy(res, d_res[thr_id], 8, cudaMemcpyDeviceToHost);
}

/* FDCXHASH_SELFTEST_FAULT=item|kat|neg|report breaks one check, for testing */
static bool fdcx_selftest_run(int thr_id, const void *cache)
{
	const char *fault = getenv("FDCXHASH_SELFTEST_FAULT");
	if (fault && *fault)
		gpulog(LOG_WARNING, thr_id, "fdcxhash: SELF-TEST FAULT INJECTION ACTIVE (%s) -- for testing only", fault);
	else
		fault = "";

	uint32_t cpu[32], gpu[32], dig[FDCX_ST_NONCES * 8], res[2];
	const uint32_t zero[8] = { 0 };
	bool ok = true;

	if (!strcmp(fault, "item") && cudaMemset(d_dag[thr_id], 0, 4) != cudaSuccess)
		return selftest_cuda_fault();

	int bad = 0;
	for (uint32_t i = 0; i < FDCX_ST_ITEMS; i++) {
		const uint32_t item = (uint32_t)((uint64_t)(FDCX_DATASET_ITEMS - 1) * i / (FDCX_ST_ITEMS - 1));
		if (cudaMemcpy(gpu, d_dag[thr_id] + (size_t)item * 8, 128, cudaMemcpyDeviceToHost) != cudaSuccess)
			return selftest_cuda_fault();
		fdcx_dataset_item(cache, item, cpu);
		if (memcmp(cpu, gpu, 128)) bad++;
	}
	if (bad) {
		gpulog(LOG_ERR, thr_id, "fdcxhash self-test FAILED: %d of %d dataset items differ from the CPU", bad, FDCX_ST_ITEMS);
		ok = false;
	}

	for (uint32_t k = 0; k < FDCXHASH_NUM_KATS; k++) {
		const uint8_t *hdr = fdcxhash_kats[k].header;
		const uint32_t nonce = be32dec(hdr + 76), at = 9 + 7 * k, start = nonce - at;
		uint8_t ref[32], other[80];

		fdcxhash_hash(cache, hdr, ref);
		if (!strcmp(fault, "kat")) ref[0] ^= 1;
		for (int neg = 0; neg < 2; neg++) {
			memcpy(other, hdr, 80);
			if (neg && strcmp(fault, "neg")) other[4] ^= 1;
			if (fdcx_set_job(thr_id, other, zero) != cudaSuccess) return selftest_cuda_fault();
			fdcx_search<true> <<< 1, FDCX_TPB >>>
				(FDCX_ST_NONCES, start, d_dag[thr_id], d_job[thr_id], NULL, d_digests[thr_id]);
			if (cudaMemcpy(dig, d_digests[thr_id], sizeof(dig), cudaMemcpyDeviceToHost) != cudaSuccess)
				return selftest_cuda_fault();
			const bool same = !memcmp(dig + at * 8, fdcxhash_kats[k].digest, 32);
			if (!neg && (!same || memcmp(ref, fdcxhash_kats[k].digest, 32))) {
				gpulog(LOG_ERR, thr_id, "fdcxhash self-test FAILED: %s, GPU %s, CPU %s", fdcxhash_kats[k].name,
					same ? "ok" : "wrong", memcmp(ref, fdcxhash_kats[k].digest, 32) ? "wrong" : "ok");
				ok = false;
			}
			if (neg && same) {
				gpulog(LOG_ERR, thr_id, "fdcxhash self-test FAILED: a changed header gave the same digest");
				ok = false;
			}
		}

		for (int below = 0; below < 2; below++) {
			uint32_t target[8];
			memcpy(target, fdcxhash_kats[k].digest, 32);
			if (below || !strcmp(fault, "report")) {
				if (target[6]-- == 0) target[7]--;
			}
			if (fdcx_set_job(thr_id, hdr, target) != cudaSuccess ||
			    fdcx_scan(thr_id, start, FDCX_ST_NONCES, res) != cudaSuccess)
				return selftest_cuda_fault();
			const bool found = res[0] == nonce || res[1] == nonce;
			if (found == (below != 0)) {
				gpulog(LOG_ERR, thr_id, "fdcxhash self-test FAILED: %s, nonce %08x %s", fdcxhash_kats[k].name,
					nonce, below ? "reported above the target" : "not reported");
				ok = false;
			}
		}
	}
	if (ok && !opt_quiet)
		gpulog(LOG_INFO, thr_id, "fdcxhash self-test OK (%d dataset items, %d mainnet headers, negative, report)",
			FDCX_ST_ITEMS, (int)FDCXHASH_NUM_KATS);
	return ok;
}

/* false: the miner is exiting */
static bool fdcx_init(int thr_id)
{
	const int dev_id = device_map[thr_id];
	const unsigned need = (unsigned)((FDCX_DATASET_BYTES + FDCX_CACHE_BYTES) >> 20);

	/* the dataset does not fit twice */
	for (int t = 0; t < opt_n_threads; t++) {
		if (t != thr_id && device_map[t] == dev_id) {
			gpulog(LOG_ERR, thr_id, "fdcxhash: one CPU thread per GPU only (threads %d and %d on GPU %d, check -t / -d)",
				thr_id, t, dev_id);
			proper_exit(EXIT_CODE_SW_INIT_ERROR);
			return false;
		}
	}

	cudaSetDevice(dev_id);
	if (opt_cudaschedule == -1 && gpu_threads == 1) {
		cudaDeviceReset();
		cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
	}
	CUDA_LOG_ERROR();

	/* only a warning: WDDM can move other programs out */
	size_t free_mem = 0, total_mem = 0;
	if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
		if ((total_mem >> 20) < need) {
			gpulog(LOG_ERR, thr_id, "fdcxhash needs %u MiB of GPU memory, this GPU has %u MiB", need,
				(unsigned)(total_mem >> 20));
			proper_exit(EXIT_CODE_CUDA_ERROR);
			return false;
		}
		if ((free_mem >> 20) < need)
			gpulog(LOG_WARNING, thr_id, "fdcxhash needs %u MiB, only %u MiB are free: the build may be very slow or fail."
				" Close other GPU programs.", need, (unsigned)(free_mem >> 20));
	}

	gpulog(LOG_INFO, thr_id, "fdcxhash: building the %u MiB dataset, this can take a minute",
		(unsigned)(FDCX_DATASET_BYTES >> 20));
	const time_t t0 = time(NULL);
	const void *cache = fdcx_light_cache();
	if (!cache) {
		gpulog(LOG_ERR, thr_id, "fdcxhash: out of host memory");
		proper_exit(EXIT_CODE_SW_INIT_ERROR);
		return false;
	}

	uint32_t *d_light = NULL;
	cudaError_t err = cudaMalloc(&d_dag[thr_id], FDCX_DATASET_BYTES);
	if (err == cudaSuccess) err = cudaMalloc(&d_light, FDCX_CACHE_BYTES);
	if (err == cudaSuccess) err = cudaMalloc(&d_job[thr_id], sizeof(fdcx_job));
	if (err == cudaSuccess) err = cudaMalloc(&d_res[thr_id], 2 * sizeof(uint32_t));
	if (err == cudaSuccess) err = cudaMalloc(&d_digests[thr_id], FDCX_ST_NONCES * 32);
	if (err == cudaSuccess) err = cudaMemcpy(d_light, cache, FDCX_CACHE_BYTES, cudaMemcpyHostToDevice);
	if (err == cudaSuccess)
		err = kawpow_generate_dag_cpu(d_light, (uint32_t *)d_dag[thr_id], FDCX_DATASET_ITEMS * 2u,
			FDCX_CACHE_ITEMS, FDCX_ITEM_PARENTS);
	if (d_light) cudaFree(d_light);
	if (abort_flag)
		return false;
	if (err != cudaSuccess) {
		gpulog(LOG_ERR, thr_id, "fdcxhash: dataset build failed: %s (needs %u MiB, %u of %u MiB were free)",
			cudaGetErrorString(err), need, (unsigned)(free_mem >> 20), (unsigned)(total_mem >> 20));
		proper_exit(EXIT_CODE_CUDA_ERROR);
		return false;
	}
	gpulog(LOG_INFO, thr_id, "fdcxhash: dataset ready after %d s", (int)(time(NULL) - t0));

	selftest_gate(thr_id, "fdcxhash", fdcx_selftest_run(thr_id, cache));
	if (abort_flag)
		return false;
	init_done[thr_id] = true;
	return true;
}

extern "C" int scanhash_fdcxhash(int thr_id, struct work *work, uint32_t max_nonce, unsigned long *hashes_done)
{
	uint32_t *pdata = work->data;
	uint32_t *ptarget = work->target;
	/* the benchmark restarts every call at nonce 0 */
	static uint32_t bench_cursor[MAX_GPUS];

	*hashes_done = 0;
	work->valid_nonces = 0;

	if (opt_benchmark) {
		ptarget[7] = 0x0000001f;   /* rare: the CPU check takes ms */
		max_nonce = UINT32_MAX;
		pdata[19] = bench_cursor[thr_id];
	}
	if (!init_done[thr_id] && !fdcx_init(thr_id))
		return -1;

	const uint32_t throughput = cuda_default_throughput(thr_id, 1U << 20);
	const uint32_t first = pdata[19];
	if (first >= max_nonce) return 0;

	uint32_t _ALIGN(64) endiandata[20];
	for (int k = 0; k < 20; k++)
		be32enc(&endiandata[k], pdata[k]);

	uint32_t start = first, res[2] = { UINT32_MAX, UINT32_MAX };
	cudaError_t err = fdcx_set_job(thr_id, (const uint8_t *)endiandata, ptarget);
	while (err == cudaSuccess) {
		const uint32_t n = (uint32_t)min((uint64_t)throughput, (uint64_t)max_nonce - start);
		err = fdcx_scan(thr_id, start, n, res);
		start += n;
		if (res[0] != UINT32_MAX || start >= max_nonce || work_restart[thr_id].restart)
			break;
	}
	if (err != cudaSuccess) {
		gpulog(LOG_ERR, thr_id, "fdcxhash: CUDA error %s", cudaGetErrorString(err));
		proper_exit(EXIT_CODE_CUDA_ERROR);
		return -1;
	}

	for (int i = 0; i < 2 && res[i] != UINT32_MAX; i++) {
		uint32_t _ALIGN(64) vhash[8];
		be32enc(&endiandata[19], res[i]);
		fdcxhash_hash(fdcx_light_cache(), (const uint8_t *)endiandata, (uint8_t *)vhash);
		if (fulltest(vhash, ptarget)) {
			const int k = work->valid_nonces++;
			work->nonces[k] = res[i];
			if (k == 0) work_set_target_ratio(work, vhash);
			else bn_set_target_ratio(work, vhash, 1);
		} else if (vhash[7] > ptarget[7] || (vhash[7] == ptarget[7] && vhash[6] > ptarget[6])) {
			/* the GPU compares words 7 and 6 only */
			gpu_increment_reject(thr_id);
			if (!opt_quiet)
				gpulog(LOG_WARNING, thr_id, "result for %08x does not validate on CPU!", res[i]);
		}
	}

	/* both slots used: there may be more, continue after the second */
	if (res[1] != UINT32_MAX) start = res[1] + 1;
	*hashes_done = start - first;
	pdata[19] = start - 1;   /* the miner loop adds one */
	bench_cursor[thr_id] = start;
	return work->valid_nonces;
}

extern "C" void free_fdcxhash(int thr_id)
{
	if (!init_done[thr_id])
		return;
	cudaDeviceSynchronize();
	cudaFree(d_dag[thr_id]);
	cudaFree(d_job[thr_id]);
	cudaFree(d_res[thr_id]);
	cudaFree(d_digests[thr_id]);
	init_done[thr_id] = false;
	cudaDeviceSynchronize();
}
