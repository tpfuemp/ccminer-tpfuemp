// SPDX-License-Identifier: GPL-3.0-or-later
//
// ProgPoW-family epoch/DAG state machine (see ppmulti_dag.h). Builds the ethash
// light cache on the host with KawPoW's vendored reference, uploads it, and
// generates the full DAG on the GPU via KawPoW's kawpow_generate_dag_cpu kernel
// (reused verbatim -- the DAG is standard ethash and variant-independent).

#include "ppmulti_dag.h"
#include "ppmulti_epoch.h"

#include "../kawpow/ethash/ethash.hpp"
#include "../kawpow/ethash/ethash-internal.hpp"
#include "../kawpow/ethash/ethash.h"

#include <cstdio>
#include <cuda_runtime.h>

// Reused from algos/kawpow/cuda_kawpow.cu (single definition in the binary).
extern "C" cudaError_t kawpow_generate_dag_cpu(
    const uint32_t* d_light, uint32_t* d_dag, uint32_t dag_nodes, uint32_t light_nodes, uint32_t parents);

ppmulti_dag::~ppmulti_dag() { release(); }

void ppmulti_dag::release()
{
    if (d_dag_)   { cudaFree(d_dag_);   d_dag_ = nullptr; }
    if (d_light_) { cudaFree(d_light_); d_light_ = nullptr; }
    epoch_ = -1;
    items_ = 0;
}

bool ppmulti_dag::ensure(int seed_epoch, int light_epoch, int full_epoch, const pp_params& p,
                         bool* regenerated)
{
    const bool zano = p.seal_mode == PP_SEAL_ZANO;
    if (regenerated) *regenerated = false;
    if (d_dag_ && seed_epoch == epoch_)
        return true;  // already resident

    // Sizes first (cheap): the light cache is sized for light_epoch, the full
    // dataset for full_epoch (per-variant DAG sizing, see ppmulti_epoch.h).
    const uint32_t light_nodes = (uint32_t)ethash_calculate_light_cache_num_items(light_epoch);
    const uint32_t items = (uint32_t)ethash_calculate_full_dataset_num_items(full_epoch);  // 128-byte items
    const uint32_t dag_nodes = items * 2u;                                                // 64-byte nodes
    const size_t light_bytes = (size_t)light_nodes * 64u;
    const size_t dag_bytes = (size_t)dag_nodes * 64u;

    release();

    // After release() (the old DAG counts as free), before the light cache is
    // built. Larger than the card: refuse. Larger than the free memory: warn only;
    // WDDM may page other programs out, or page the DAG and stall the build.
    {
        static int s_refused_epoch = -1;  // print the refusal once, not on every retry
        const size_t mib = 1024u * 1024u, need = dag_bytes + light_bytes;
        const char* name = p.name ? p.name : "ProgPoW";
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (need > total_b) {
                if (s_refused_epoch != seed_epoch)
                    fprintf(stderr, "ppmulti_dag: the %s DAG for epoch %d needs ~%zu MiB (DAG %zu + light cache %zu), "
                        "more than this GPU's %zu MiB: this GPU cannot mine it\n",
                        name, seed_epoch, need / mib, dag_bytes / mib, light_bytes / mib, total_b / mib);
                s_refused_epoch = seed_epoch;
                return false;
            }
            fprintf(stderr, "ppmulti_dag: building the %s DAG for epoch %d: %zu MiB, %zu of %zu MiB free\n",
                name, seed_epoch, need / mib, free_b / mib, total_b / mib);
            if (need > free_b)
                fprintf(stderr, "ppmulti_dag: WARNING: the DAG is larger than the free GPU memory; the driver may "
                    "move it to system memory and the build can take many minutes or stall. Close other GPU programs.\n");
        } else {
            cudaGetLastError();
        }
    }

    // Host epoch context (light cache seeded with seed_epoch). Its l1_cache is
    // host-side only, used by the host reference hash -- the kernel stages its
    // L1 out of the DAG instead.
    ethash::epoch_context_ptr ctx{
        pp_create_epoch_context(seed_epoch, light_epoch, full_epoch, p), ethash_destroy_epoch_context};
    if (!ctx)
    {
        fprintf(stderr, "ppmulti_dag: create_epoch_context(seed %d light %d full %d) OOM\n",
            seed_epoch, light_epoch, full_epoch);
        return false;
    }

    cudaError_t e;
    if ((e = cudaMalloc(&d_light_, light_bytes)) != cudaSuccess) goto fail;
    if ((e = cudaMemcpy(d_light_, ctx->light_cache, light_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) goto fail;
    if ((e = cudaMalloc(&d_dag_, dag_bytes)) != cudaSuccess) goto fail;
    // DAG parents per item: ethash 512, Zano 256.
    if ((e = kawpow_generate_dag_cpu(d_light_, d_dag_, dag_nodes, light_nodes, zano ? 256 : 512)) != cudaSuccess) goto fail;

    // The light cache is only needed during DAG generation.
    cudaFree(d_light_);
    d_light_ = nullptr;

    epoch_ = seed_epoch;
    items_ = items;
    if (regenerated) *regenerated = true;
    return true;

fail:
    fprintf(stderr, "ppmulti_dag: epoch %d build failed: %s\n", seed_epoch, cudaGetErrorString(e));
    release();
    if (e == cudaErrorMemoryAllocation)
    {
        // Reported after the failure, not pre-checked: WDDM free memory is not a hard limit.
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        const bool known = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const size_t mib = 1024u * 1024u;
        fprintf(stderr, "ppmulti_dag: not enough GPU memory for the %s DAG: needs ~%zu MiB "
            "(DAG %zu + light cache %zu)",
            p.name ? p.name : "ProgPoW", (dag_bytes + light_bytes) / mib, dag_bytes / mib, light_bytes / mib);
        if (known)
            fprintf(stderr, ", %zu of %zu MiB free; close other GPU programs or use a card with more memory\n",
                free_b / mib, total_b / mib);
        else
            fprintf(stderr, "\n");
    }
    return false;
}
