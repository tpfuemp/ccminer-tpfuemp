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
// `best` != 0 builds kernels with the debug best-hash record (see search).
void* ppmulti_core_create(int sm_arch, const pp_params* p, int best);
void  ppmulti_core_destroy(void* h);

// Ensure the DAG for `height`'s epoch (height / p.epoch_length) is resident.
int ppmulti_core_ensure(void* h, int height, int* regenerated);

// Self-test on the resident DAG: GPU == host, then a flipped header bit must
// change the GPU hash. Returns one of:
#define PPMULTI_SELFTEST_PASS   1
#define PPMULTI_SELFTEST_KAT    0   // GPU != host, or the kernel faulted
#define PPMULTI_SELFTEST_NEG   -2   // flipped header did not reach the GPU hash
#define PPMULTI_SELFTEST_NORUN -1   // could not run (JIT build or out of memory)
int ppmulti_core_selftest(void* h, int height);

// Launch the search kernel over `throughput` nonces from start_nonce for the
// period of `height`. Returns 1 if a candidate meets the target AND passes host
// re-verification, filling *nonce_out, mix_out[32] and final_out[32]. With a
// `best` core, *best_hi_out (if not NULL) gets the launch's lowest hash >> 32.
int ppmulti_core_search(void* h, const unsigned char* header32, uint64_t start_nonce,
    const unsigned char* target32, int height, uint32_t throughput,
    uint64_t* nonce_out, unsigned char* mix_out, unsigned char* final_out,
    uint32_t* best_hi_out);

#ifdef __cplusplus
}
#endif
