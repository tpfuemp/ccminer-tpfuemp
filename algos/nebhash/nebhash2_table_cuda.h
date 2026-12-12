#ifndef NEB_NEBHASH2_TABLE_CUDA_H
#define NEB_NEBHASH2_TABLE_CUDA_H
// Nonce scan of nebhash v2 (spec/nebhash-v2.md) on a CUDA device from a table of per-sample gradients, giving the same
// tickets as nebhash2.c bit for bit (the miner re-checks every hit against it). Per model the host evaluates every
// sample once and uploads one row per sample; an attempt reads its 16 rows, adds them, clips the sum and hashes it.
// Status values are cudaError_t codes, 0 is success. A handle belongs to one device and one thread at a time.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct neb2t_scan neb2t_scan;

// Values contains n x nin entries in 0..7, labels contains n entries in 0..1, and weights are in model order.
// Values and labels are copied (one copy shared by all handles opened on the same data); the model table is built.
int neb2t_scan_open(int device, int arch, const uint8_t *values, const uint8_t *labels, uint32_t n, const int8_t *weights,
                    uint32_t capacity, uint32_t max_hits, neb2t_scan **out);
// Builds and uploads the table of another model. The host table is shared by all handles on the same data and model,
// so k devices switching to one model build it once.
int neb2t_scan_set_model(neb2t_scan *s, const int8_t *weights);
// Scans count nonces from start and reports hits whose ticket is at most bound (*nhits <= the handle's max_hits).
int neb2t_scan_run(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                   uint32_t *hits, uint32_t *nhits);
// Evaluates both models in slot order and compares the combined ticket.
int neb2t_scan_combined(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                        uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits);

// Combined sparse scan: of the nonces start .. start + count - 1 (no capacity limit), evaluates the attempts whose
// draws hold at most one active sample for at least one of the two models (that model's digest is precomputed; the
// other model is walked unless it is sparse too, and only with at most kmax active draws) and reports those whose combined ticket is not above bound. *nhits
// gets the number of hits (only the first max_hits are stored), *evaluated the number of attempts evaluated.
int neb2t_scan_combined_sparse(neb2t_scan *first, neb2t_scan *second, const uint8_t *header, uint32_t start,
                               uint32_t count, const uint8_t *bound, uint32_t *hits, uint32_t *nhits, uint32_t *evaluated);
// Caps of the combined sparse scan on the walked model's active draws (first = model 0 handle): a key is walked only
// when the walked model has at most kmax active draws. set_kmax(first, k > 0) pins both caps (tests), 0 = automatic.
void neb2t_scan_combined_kmax(const neb2t_scan *first, const neb2t_scan *second, int *kmax0, int *kmax1);
void neb2t_scan_combined_set_kmax(neb2t_scan *first, int kmax);
// Least share of the nonces the combined sparse scan evaluates (caps are raised to reach it): a caller whose nonce
// space per job is limited sets it so the space lasts the job; 0 = caps by cost alone.
void neb2t_scan_combined_set_min_frac(neb2t_scan *first, double frac);
// Builds the pair digests of both models if not yet built (the first combined sparse scan of a model does it too).
#define NEB2T_PAIRS 1
int neb2t_scan_combined_prepare(neb2t_scan *first, neb2t_scan *second);
// Active draws up to which the model's digest is precomputed: 2 once its pair digests are built, else 1.
int neb2t_scan_direct_draws(const neb2t_scan *s);
// The active flags of the current model: bit s % 32 of word s / 32 is set when sample s has a non-zero gradient.
const uint32_t *neb2t_scan_flags(const neb2t_scan *s);

// Sparse scan: of the nonces start .. start + count - 1 (no capacity limit), evaluates only the attempts whose
// 16 draws hold at most one sample with a non-zero gradient (their digest is precomputed), and reports those whose
// ticket is not above bound (*nhits <= the handle's max_hits). *evaluated gets the number of attempts evaluated: the
// work done, for the hash rate.
int neb2t_scan_run_sparse(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, const uint8_t *bound,
                          uint32_t *hits, uint32_t *nhits, uint32_t *evaluated);
// Self-test of the sparse scan: the nonce and the ticket (32 bytes, little-endian words) of up to max attempts the
// sparse scan evaluates in that range, in no particular order; *ndump gets their number.
int neb2t_scan_sparse_dump(neb2t_scan *s, const uint8_t *header, uint32_t start, uint32_t count, uint32_t max,
                           uint32_t *nonces, uint8_t *tickets, uint32_t *ndump);
// Samples of the current model with a non-zero gradient.
uint32_t neb2t_scan_active(const neb2t_scan *s);
// Threads per attempt the scan uses for the current model; 0 while it is still timing both shapes (after each
// model build; the timed launches are ordinary scans).
int neb2t_scan_threads(const neb2t_scan *s);
// Launch shapes the scan may choose between (2: THREADS and 32 threads per attempt), and pinning one of them
// (i = -1: automatic again) so a self-test can check each; a pinned scan does not time its launches.
int neb2t_scan_shapes(const neb2t_scan *s);
void neb2t_scan_pin_shape(neb2t_scan *s, int i);
void neb2t_scan_close(neb2t_scan *s);

#ifdef __cplusplus
}
#endif
#endif
