// SPDX-License-Identifier: GPL-3.0-or-later
//
// emberpow expressed as a pp_params instance.
//
// A header rather than a file-static in ppmulti_bridge.cpp so the miner and the
// host KAT share one definition.

#pragma once

#include "pp_params.h"

// Nember (NEMB). KawPoW maths and periods with Nember's own seal words, a DAG
// and light cache fixed at ethash epoch 192 (2.5 GiB / 40 MiB at every height)
// and a seed chain that starts at keccak256("Nember"). Constants from the
// official miner (nember-coin/nember-miner, ethash/lib/ethash/{ethash,progpow}.cpp).
static const pp_params PP_EMBERPOW = {
    /*epoch_length */ 7500,
    /*period_length*/ 3,
    /*num_regs     */ 32,
    /*cnt_cache    */ 11,
    /*cnt_math     */ 18,
    /*cnt_dag      */ 64,
    /*seal_mode    */ PP_SEAL_SEEDWORDS,
    /*seed_words   */ { 0x4E, 0x45, 0x4D, 0x42, 0x45, 0x52, 0x2D, 0x45,   // NEMBER-E
                        0x4D, 0x42, 0x45, 0x52, 0x50, 0x4F, 0x57 },       // MBERPOW
    /*name         */ "emberpow",
    /*dagchange    */ 0,
    /*dag_epoch_mul*/ 1,
    /*dag_full_off */ 0,
    /*dag_fixed    */ 192,
    /*seed_init    */ "Nember",
};
