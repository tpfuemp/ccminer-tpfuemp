/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * What a dual-capable primary's scanhash uses (see core/dual/README.md):
 *
 *   dual_attach(thr_id);              after init, self-test and tuning
 *   per batch:
 *     dual_split split;
 *     if (dual_batch_begin(thr_id, &split))
 *        ... launches of split.blocks blocks, round robin over split.stream[] ...
 *        ... synchronize split.stream[], never the whole device ...
 *     else
 *        ... the normal launcher ...
 *     dual_batch_end(thr_id);
 */
#ifndef DUAL_PRIMARY_H
#define DUAL_PRIMARY_H

#include <cuda_runtime.h>
#include "core/dual/dual.h"

#define DUAL_MAX_STREAMS 8

struct dual_split {
	int nstreams;
	uint32_t blocks;                       /* grid of one launch */
	cudaStream_t stream[DUAL_MAX_STREAMS]; /* highest priority */
};

void dual_attach(int thr_id);
bool dual_batch_begin(int thr_id, struct dual_split *split);
void dual_batch_end(int thr_id);

#endif
