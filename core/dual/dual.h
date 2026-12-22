/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Dual mining: a memory-bound primary algo plus a compute-bound secondary one
 * on the same GPU. Design, criteria and how to add an algo: core/dual/README.md.
 *
 * The primary is the miner's normal algo (opt_algo, pools[], stratum). The
 * secondary has its own worker thread per GPU, pool connection and counters,
 * and shares no state with the primary.
 */
#ifndef DUAL_H
#define DUAL_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DUAL_DEFAULT_INTENSITY 100

extern bool opt_dual_force;  /* --dual-force: also pairs that missed the criteria */

/* ---- configuration (command line at startup, control API at runtime) ---- */

struct dual_config {
	int  algo;             /* enum sha_algos, -1 = off */
	int  intensity;        /* 1..100: percent of the time the secondary may launch */
	char url[512];
	char user[256];
	char pass[128];
};

/* False + err when the secondary algo, url or intensity is not usable. */
bool dual_config_check(const struct dual_config *c, char *err, size_t errlen);
void dual_config_get(struct dual_config *c);
/* Replace the secondary; algo -1 turns it off. The primary keeps mining. */
void dual_configure(const struct dual_config *c);
bool dual_configured(void);

/* Can `algo` be a primary on at least one GPU in use? A reason when not. */
bool dual_primary_allowed(int algo, char *err, size_t errlen);
/* "primary", "secondary" or NULL */
const char *dual_role(int algo);

/* ---- hooks for the miner ---- */

/* Stop the secondary on this GPU and wait until it has freed everything. */
void dual_detach(int thr_id);
void dual_shutdown(void);

/* ---- reporting ---- */

struct dual_status {
	bool configured;
	const char *algo;
	const char *state;     /* "running", "waiting", "suspended" */
	char reason[128];      /* empty while running */
	int  intensity;
	double hashrate_hs;
	uint32_t accepted, rejected, stale, hw_errors;
	double pool_difficulty, best_share;
	bool connected;
	char url[512];
};
void dual_get_status(struct dual_status *s);
double dual_gpu_hashrate(int thr_id);

#ifdef __cplusplus
}
#endif
#endif
