/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared by dual.cpp and dual_stratum.cpp only. */
#ifndef DUAL_INTERNAL_H
#define DUAL_INTERNAL_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <string>
#include "core/dual/dual.h"

struct dual_secondary {
	int algo;
	/* Upload the per-job constants, ordered on `s`. `data` = work->data words 0..18. */
	void (*set_job)(cudaStream_t s, const uint32_t *data);
	/* Screen n nonces from `start`; d_res[0..1] keep the two lowest finds. */
	void (*launch)(cudaStream_t s, uint32_t start, uint32_t n, uint32_t *d_res, uint64_t target_q3);
	void (*hash)(void *out, const void *in80);
};
const struct dual_secondary *dual_find_secondary(int algo);

struct dual_work {
	uint32_t data[20];
	uint32_t target[8];
	std::string job_id, xnonce2, ntime;
	uint64_t gen;                          /* job generation it was built from */
};

/* ---- dual_stratum.cpp ---- */
void dual_stratum_start(void);             /* once; the thread follows the config */
uint64_t dual_job_gen(void);               /* 0 = no job; changes with every job */
bool dual_get_work(struct dual_work *w);   /* fresh extranonce2 on every call */
void dual_submit(const struct dual_work &w, uint32_t nonce, double sharediff);
void dual_stratum_status(struct dual_status *s);

/* ---- dual.cpp ---- */
uint64_t dual_config_gen(void);
bool dual_wants_pool(void);                /* a GPU can use it, or could until just now */
double dual_total_hashrate(void);
void dual_block_signals(void);             /* Ctrl+C belongs to the main thread */

#endif
