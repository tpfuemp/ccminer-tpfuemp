// SPDX-License-Identifier: GPL-3.0-or-later
//
// ccminer bridge for all pp_params ProgPoW variants; jobs arrive in
// work->kawpow_*. One algo runs per process, so the variants share per-GPU
// state. The core re-verifies every candidate on the host before it is reported.
//
// Core headers (C++ STL) must precede miner.h, which macroizes `bool`.

#include <cuda_runtime.h>
#include <cuda.h>
#include "ppmulti_core.h"
#include "emberpow_params.h"
#include "../kawpow/kawpow_params.h"

#include "miner.h"
#include "cuda/helper.cuh"
#include "cuda/selftest_gate.cuh"

#include <openssl/rand.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>   /* usleep; Windows gets it from compat via miner.h */
#endif

// ---- Per-variant parameters -------------------------------------------------

static const pp_params PP_MEOWPOW = {
    /*epoch_length */ 7500,
    /*period_length*/ 6,
    /*num_regs     */ 16,
    /*cnt_cache    */ 6,
    /*cnt_math     */ 9,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x4D, 0x45, 0x4F, 0x57, 0x43, 0x4F, 0x49, 0x4E,   // MEOWCOIN
                        0x4D, 0x45, 0x4F, 0x57, 0x50, 0x4F, 0x57 },       // MEOWPOW
    /*name         */ "meowpow",
    /*dagchange    */ 110,   // Meowcoin: epoch >= 110 sizes the DAG for epoch*4
    /*dag_epoch_mul*/ 4,
    /*dag_full_off */ 0,     // (MeowPow scales via epoch*4, standard full init)
};

static const pp_params PP_EVRPROGPOW = {
    /*epoch_length */ 12000,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x45, 0x56, 0x52, 0x4D, 0x4F, 0x52, 0x45, 0x2D,   // EVRMORE-
                        0x50, 0x52, 0x4F, 0x47, 0x50, 0x4F, 0x57 },       // PROGPOW
    /*name         */ "evrprogpow",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 256,   // Evrmore: full_dataset_init_size 3x (1<<30 -> 3<<30)
};

static const pp_params PP_FIROPOW = {
    /*epoch_length */ 1300,
    /*period_length*/ 1,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_VANILLA,
    /*seed_words   */ { 0 },
    /*name         */ "firopow",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 64,    // Firo: full_dataset_init_size 1.5x (1<<30 + 1<<29)
};

// Telestai (TLS). Reuses KawPoW's exact keccak seal (RAVENCOINKAWPOW seed words)
// but halves the ProgPoW main loop (cnt_dag 64 -> 32) and reshapes the per-loop
// op counts (cnt_cache 11 -> 12, cnt_math 18 -> 5). Standard ethash DAG sizing.
static const pp_params PP_MERAKI = {
    /*epoch_length */ 27500,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 12,
    /*cnt_math     */ 5,
    /*cnt_dag      */ 32,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x72, 0x41, 0x56, 0x45, 0x4E, 0x43, 0x4F, 0x49,   // rAVENCOI  (kawpow's
                        0x4E, 0x4B, 0x41, 0x57, 0x50, 0x4F, 0x57 },       // NKAWPOW   1st word is 0x72)
    /*name         */ "meraki",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 0,     // Telestai: standard full_dataset_init_size (1<<30)
};

static const pp_params PP_PROGPOWZ = {
    /*epoch_length */ 30000,
    /*period_length*/ 50,
    /*num_regs     */ 32,
    /*cnt_cache    */ 12,
    /*cnt_math     */ 20,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_ZANO,
    /*seed_words   */ { 0 },
    /*name         */ "progpowz",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 0,
};

// ---- Shared per-GPU state (one algo active per process) ---------------------

// Nonce layout: [pool prefix 16][thr_id 4][cursor 44] (ProgPoWZ: [thr_id 4][60]).
// thr_id must fit 4 bits or GPU 16 would scan GPU 0's range.
static_assert(MAX_GPUS <= 16, "ProgPoW nonce packing gives thr_id only 4 bits");

static void*    s_core[MAX_GPUS]       = { 0 };
static bool     s_init[MAX_GPUS]       = { 0 };
static bool     s_selftested[MAX_GPUS] = { 0 };
static uint64_t s_cursor[MAX_GPUS]     = { 0 };
static uint32_t s_sig[MAX_GPUS]        = { 0 };
static bool     s_sig_set[MAX_GPUS]    = { 0 };
static double   s_cov_sum[MAX_GPUS]    = { 0 };
static int      s_cov_n[MAX_GPUS]      = { 0 };

// -D coverage: the lowest hash of a launch over N uniform hashes, scaled by
// N / 2^32, averages 1.0. A search that hashes fewer nonces than it counts
// (skipped range, short grid) drifts above 1 (2.0 = half of them).
#define PPMULTI_COV_WINDOW 256

// A failed call returns at once and the miner loop calls again: wait a second
// so a persistent failure does not spin the CPU and flood the log.
static int ppmulti_fail(unsigned long* hashes_done)
{
    *hashes_done = 0;
    usleep(1000 * 1000);
    return 0;
}

static int ppmulti_scan(const pp_params* pp, int thr_id, struct work* work,
    uint32_t max_nonce, unsigned long* hashes_done)
{
    (void)max_nonce;
    const int dev_id = device_map[thr_id];
    const bool zano = pp->seal_mode == PP_SEAL_ZANO;

    // --benchmark: synthesize a deterministic job so the kernel can run.
    if (opt_benchmark && !work->is_kawpow) {
        work->is_kawpow = true;
        work->height = pp->epoch_length * 4;  // a stable mid-range epoch
        for (int i = 0; i < 32; i++) work->kawpow_header[i] = (unsigned char)(i + 1);
        memset(work->kawpow_target, 0, 32);
        work->kawpow_target[3] = 0xff;  // easy target
        work->kawpow_prefix = 0;
    }

    if (!work->is_kawpow) { *hashes_done = 0; return 0; }

    uint32_t throughput = cuda_default_throughput(thr_id, PPMULTI_DEFAULT_THROUGHPUT);

    if (!s_init[thr_id]) {
        cudaSetDevice(dev_id);
        if (opt_cudaschedule == -1 && gpu_threads == 1) {
            cudaDeviceReset();
            cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        }
        // Bind the runtime primary context for the driver-API (NVRTC) launches.
        if (cuInit(0) != CUDA_SUCCESS) { gpulog(LOG_ERR, thr_id, "%s: cuInit failed", pp->name); return ppmulti_fail(hashes_done); }
        CUdevice cudev; CUcontext cuctx = NULL;
        cuDeviceGet(&cudev, dev_id);
        cuDevicePrimaryCtxRetain(&cuctx, cudev);
        cuCtxSetCurrent(cuctx);

        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev_id);
        const int sm_arch = prop.major * 10 + prop.minor;

        s_core[thr_id] = ppmulti_core_create(sm_arch, pp, opt_debug ? 1 : 0);
        if (!s_core[thr_id]) { gpulog(LOG_ERR, thr_id, "%s: core init failed", pp->name); return ppmulti_fail(hashes_done); }

        gpulog(LOG_INFO, thr_id, "Intensity set to %g, %u cuda threads",
            throughput2intensity(throughput), throughput);
        s_init[thr_id] = true;
    }

    int regenerated = 0;
    if (!ppmulti_core_ensure(s_core[thr_id], (int)work->height, &regenerated)) {
        gpulog(LOG_ERR, thr_id, "%s: DAG build failed for height %u", pp->name, work->height);
        return ppmulti_fail(hashes_done);
    }
    if (regenerated && !opt_quiet)
        gpulog(LOG_INFO, thr_id, "%s DAG ready (height %u)", pp->name, work->height);

    if (!s_selftested[thr_id]) {
        const int st = ppmulti_core_selftest(s_core[thr_id], (int)work->height);
        if (st == PPMULTI_SELFTEST_NORUN) {
            gpulog(LOG_WARNING, thr_id, "%s self-test could not run (JIT or CUDA resource failure), continuing", pp->name);
        } else if (st != PPMULTI_SELFTEST_PASS) {
            gpulog(LOG_ERR, thr_id, "%s self-test FAILED (%s)", pp->name,
                st == PPMULTI_SELFTEST_NEG ? "negative: flipped header did not change the GPU hash" : "GPU != host");
            selftest_gate(thr_id, pp->name, false);  // exits
        }
        s_selftested[thr_id] = true;
    }

    // Job signature: reset the nonce cursor on a genuinely new job.
    uint32_t sig = 2166136261u;
    for (int i = 0; i < 32; i++) { sig ^= work->kawpow_header[i]; sig *= 16777619u; }
    for (int i = 0; i < 32; i++) { sig ^= work->kawpow_target[i]; sig *= 16777619u; }
    sig ^= work->height; sig *= 16777619u;
    if (!s_sig_set[thr_id] || sig != s_sig[thr_id]) {
        if (zano) {
            // EthProxy: the miner owns the nonce; random start, GPU in the top nibble.
            uint64_t random_nonce;
            if (RAND_bytes(reinterpret_cast<unsigned char*>(&random_nonce), sizeof(random_nonce)) != 1) {
                gpulog(LOG_ERR, thr_id, "ProgPoWZ: could not initialize nonce");
                return ppmulti_fail(hashes_done);
            }
            s_cursor[thr_id] = random_nonce & 0x07ffffffffffffffULL;
        } else {
            s_cursor[thr_id] = (uint64_t)thr_id << 44;
        }
        s_sig[thr_id] = sig;
        s_sig_set[thr_id] = true;
    }

    const uint64_t start_nonce = zano
        ? ((uint64_t)thr_id << 60) | (s_cursor[thr_id] & 0x0fffffffffffffffULL)
        : ((uint64_t)work->kawpow_prefix << 48) | (s_cursor[thr_id] & 0xffffffffffffULL);

    uint64_t found_nonce = 0;
    uint32_t best_hi = UINT32_MAX;
    unsigned char mix[32], final[32];
    int rc = ppmulti_core_search(s_core[thr_id], work->kawpow_header, start_nonce,
        work->kawpow_target, (int)work->height, throughput, &found_nonce, mix, final, &best_hi);

    if (opt_debug && rc != -1) {  // -1 = no launch
        s_cov_sum[thr_id] += (double)best_hi * throughput / 4294967296.0;
        if (++s_cov_n[thr_id] == PPMULTI_COV_WINDOW) {
            gpulog(LOG_DEBUG, thr_id, "%s coverage %.2f over %d launches (1.00 = every counted nonce hashed, +-0.06)",
                pp->name, s_cov_sum[thr_id] / PPMULTI_COV_WINDOW, PPMULTI_COV_WINDOW);
            s_cov_sum[thr_id] = 0; s_cov_n[thr_id] = 0;
        }
    }

    *hashes_done = throughput;
    s_cursor[thr_id] += throughput;

    if (rc == 1) {
        work->kawpow_nonce = found_nonce;
        memcpy(work->kawpow_mix, mix, 32);
        work->nonces[0] = (uint32_t)found_nonce;
        work->valid_nonces = 1;
        uint32_t hash_le[8];
        for (int i = 0; i < 8; i++) hash_le[7 - i] = be32dec(final + 4 * i);
        bn_set_target_ratio(work, hash_le, 0);
        return 1;
    } else if (rc == -2) {
        gpu_increment_reject(thr_id);
        if (!opt_quiet)
            gpulog(LOG_WARNING, thr_id, "%s result does not validate on CPU!", pp->name);
    } else if (rc < 0) {
        gpulog(LOG_ERR, thr_id, "%s: kernel launch/JIT failed", pp->name);
        return ppmulti_fail(hashes_done);
    }

    return 0;
}

static void ppmulti_free(int thr_id)
{
    if (!s_init[thr_id]) return;
    if (s_core[thr_id]) { ppmulti_core_destroy(s_core[thr_id]); s_core[thr_id] = NULL; }
    s_sig_set[thr_id] = false;
    s_selftested[thr_id] = false;
    s_init[thr_id] = false;
}

// ---- Per-variant ccminer entry points ---------------------------------------

extern "C" int scanhash_kawpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&kPpKawpow, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_meowpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_MEOWPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_evrprogpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_EVRPROGPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_firopow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_FIROPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_progpowz(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_PROGPOWZ, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_meraki(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_MERAKI, thr_id, work, max_nonce, hashes_done); }

extern "C" int scanhash_emberpow(int thr_id, struct work* work, uint32_t max_nonce, unsigned long* hashes_done)
{ return ppmulti_scan(&PP_EMBERPOW, thr_id, work, max_nonce, hashes_done); }

extern "C" void free_kawpow(int thr_id)     { ppmulti_free(thr_id); }
extern "C" void free_meowpow(int thr_id)    { ppmulti_free(thr_id); }
extern "C" void free_evrprogpow(int thr_id) { ppmulti_free(thr_id); }
extern "C" void free_firopow(int thr_id)    { ppmulti_free(thr_id); }
extern "C" void free_meraki(int thr_id)     { ppmulti_free(thr_id); }
extern "C" void free_emberpow(int thr_id)   { ppmulti_free(thr_id); }
