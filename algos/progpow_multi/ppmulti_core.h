// SPDX-License-Identifier: GPL-3.0-or-later
//
// ProgPoW-family core C interface (all variants). Keeps the ethash/C++-STL side
// (DAG, NVRTC JIT, host re-verify) out of the bridge, whose miner.h macroizes
// `bool`. The variant is selected by the pp_params passed at create time.

#pragma once

#include <cstdint>
#include "pp_params.h"

// Launch shape, the same for every variant and arch. TPB must be a multiple
// of 16 (PROGPOW_LANES); the default throughput is -i 20.
#define PPMULTI_TPB                 256u
#define PPMULTI_DEFAULT_THROUGHPUT  (1u << 20)

#ifdef __cplusplus
extern "C" {
#endif

// Opaque per-GPU core handle. `p` is copied; the caller may pass a temporary.
void* ppmulti_core_create(int sm_arch, const pp_params* p);
void  ppmulti_core_destroy(void* h);

// Ensure the DAG for `height`'s epoch (height / p.epoch_length) is resident.
int ppmulti_core_ensure(void* h, int height, int* regenerated);

// One-time differential self-test on the resident DAG (GPU == host + negative).
int ppmulti_core_selftest(void* h, int height);

// Launch the search kernel over `throughput` nonces from start_nonce for the
// period of `height`. Returns 1 if a candidate meets the target AND passes host
// re-verification, filling *nonce_out, mix_out[32] and final_out[32].
int ppmulti_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput,
    uint64_t* nonce_out, unsigned char* mix_out, unsigned char* final_out);

#ifdef __cplusplus
}
#endif
