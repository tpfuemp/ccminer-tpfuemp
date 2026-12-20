/* Host glue for nebhash v2 (NEB mainnet, KEP1) mining.  The consensus code and
 * the CUDA scan are the Apache-2.0 reference from SilasEigen/neb, see
 * LICENSE.NEB.  This file owns the dataset, the per-job models and one scan
 * handle per (mining thread, dataset slot). */
#include "algos/nebhash/nebhash.h"

#include "miner.h"
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
/* The copied reference files are compiled as C; their public headers do not
 * all carry extern "C" guards, so include them under C linkage here. */
extern "C" {
#include "algos/nebhash/shares.h"
#include "algos/nebhash/chacha8.h"
#include "algos/nebhash/nebhash2.h"
#include "algos/nebhash/nebhash2_table_cuda.h"
}
#include "cuda/blake3_device.cuh"
#include "cuda/selftest_gate.cuh"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <unistd.h>   /* usleep; Windows gets it from compat via miner.h */
#endif

#include <vector>
#include <memory>
#include <mutex>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <array>
#include <string>
#include <thread>

#define NEB_MAX_SLOTS   16
#define NEB_SCAN_SLOTS  (2 * NEB_MAX_SLOTS)
/* Nonces per table-scan call. Each call pays a few uploads and a synchronisation, and
 * can report at most MAX_NONCES shares, so the window adapts to the target: about
 * targetdiff / 8 attempts (an expected 1/8 share per call), clamped to
 * [NEB_SCAN_MIN, NEB_SCAN_CAP]. */
#define NEB_SCAN_MIN    8192
#define NEB_SCAN_CAP    65536
#define NEB_MAX_HITS    (MAX_NONCES + 1)
/* In-miner self-test: CPU tickets of this many nonces of a fixed header. */
#define NEB_ST_N        32
/* and the nonce range whose sparse-scan attempts it dumps */
#define NEB_ST_SPARSE   8192
/* combined sparse scan self-test: nonces classified on the CPU, per class this many checked, and the range
 * of the selected-set count leg */
#define NEB_ST_CSCAN    (1u << 16)
#define NEB_ST_CSRANGE  8192
/* Sparse scan: nonces per call (only a fraction of them is evaluated), sized like the table
 * window through the measured fraction, clamped to this range. */
#define NEB_SPARSE_MIN  (1u << 20)
#define NEB_SPARSE_CAP  (1u << 27)
/* Nonce budget of the NEB work protocol: shares count only on the job's reference header, so a thread has its
 * 2^32 / threads nonces per header. The combined sparse scan evaluates only the attempts it walks cheaply; its caps
 * are raised so that a thread's slice lasts a header's life at the measured rate. A slice used up earlier is
 * rescanned on the same header and re-finds its shares (duplicates). The life is measured per thread (average
 * interval between header changes) times NEB_NATIVE_JOB_MARGIN, clamped to the range below; NEB_NATIVE_JOB_SECS
 * until the first interval is seen. */
#define NEB_NATIVE_JOB_SECS   60.0
#define NEB_NATIVE_JOB_MARGIN 1.25
#define NEB_NATIVE_JOB_MIN    20.0
#define NEB_NATIVE_JOB_MAX    120.0

/* NEB work protocol client (core/util.cpp): true while the pool speaks it */
extern bool nebwork_active(void);
/* --benchmark: one share per 2^22 attempts (a few per second), each re-verified on the CPU. */
#define NEB_BENCH_BITS  22

namespace {

struct Dataset {
	uint32_t n = 0;
	uint32_t nin = 0;
	int arch = 0;
	std::vector<uint8_t> values;   /* n * nin, values 0..7 */
	std::vector<uint8_t> labels;   /* n, values 0..1 */
};

struct Model {
	uint8_t hash[32];
	int slot = 0;
	int arch = 0;
	std::vector<int8_t> weights;
	std::shared_ptr<neb2_model> ref;   /* 130 KB; keep off the stack */
};

struct ScanHandle {
	neb2t_scan *h = nullptr;
	int arch = 0;
	uint8_t model_hash[32];
	int combined_test_slot = -1;
	uint8_t combined_test_hash[32];
	int logged_threads = 0;  /* launch shape last reported for this model (-D) */
	/* Per model, the first full-window calls alternate the table and the sparse scan (rates from
	 * calls 2 and 3), then the faster in evaluated attempts per second is kept. */
	bool sparse_ok = false;  /* the self-test passed the sparse scan on this model */
	int calls = 0;           /* scan calls since the model build, up to the decision */
	int mode = 0;            /* 0 measuring, 1 table, 2 sparse */
	double rate_table = 0, rate_sparse = 0, frac = 0;  /* frac: evaluated / scanned on the sparse path */
	/* the same for the combined-ticket scan of the model pair last self-tested (state on the first slot's handle) */
	bool csparse_ok = false;
	int ccalls = 0, cmode = 0;
	double crate_table = 0, crate_sparse = 0, cfrac = 0;
	double crate_ev = 0;     /* evaluated attempts per second of the last sparse calls (nonce budget) */
	double cbudget = 0;      /* least evaluated share applied: rises at once, falls only below 80 % of it, since
	                          * higher caps lower crate_ev and would lower the budget again (flapping caps) */
	int ckmax0 = 0, ckmax1 = 0;  /* caps last logged */
	uint8_t chdr[76] = {0};      /* header (without the nonce) of the last combined call, its first sight, and */
	double chdr_t = 0, cjob = 0; /* the average interval between header changes (nonce budget) */
};

std::vector<Dataset> g_datasets;
/* Mining threads read the current model while the stratum thread installs the
 * next one. Publish whole shared_ptrs so an in-flight verification keeps its
 * model alive instead of racing with a vector reallocation. */
std::mutex g_state_lock;
std::vector<std::shared_ptr<Model>> g_models;
uint8_t g_dataset_hash[32] = { 0 };
ScanHandle *g_scans[MAX_GPUS][NEB_SCAN_SLOTS];
char g_dataset_path[512] = { 0 };

/* --benchmark: a synthetic job per mining thread (seeded model of slot 0, own header and target)
 * with a private cursor, because the benchmark loop rewrites the work and its nonce on every call. */
struct BenchJob {
	bool ready = false;
	uint8_t header[80];
	uint32_t cursor = 0;
	uint64_t hits = 0, verified = 0;
	time_t last_log = 0;
};
BenchJob g_bench[MAX_GPUS];
uint8_t g_bench_model[32];
bool g_bench_ready = false;
/* NEBHASH_BENCH_COMBINED=1: benchmark the NEB 1.1.0 combined ticket instead, with a second seeded model
 * on dataset slot 1 (slot 0 again when the file has one dataset) */
bool g_bench_combined = false;
uint8_t g_bench_model2[32];
uint8_t g_bench_slot2 = 0;

uint32_t read_le32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

void write_le32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)v;
	p[1] = (uint8_t)(v >> 8);
	p[2] = (uint8_t)(v >> 16);
	p[3] = (uint8_t)(v >> 24);
}

void append_bytes(std::vector<uint8_t> &v, const void *p, size_t n)
{
	const uint8_t *b = (const uint8_t *)p;
	if (n)
		v.insert(v.end(), b, b + n);
}

/* H(tag, parts...) is BLAKE3 over the tag bytes followed by the parts, with no
 * separators (spec/node.md section 3). */
void hash_parts(const char *tag, size_t taglen,
                const uint8_t *a, size_t alen,
                const uint8_t *b, size_t blen,
                const uint8_t *c, size_t clen, uint8_t out[32])
{
	std::vector<uint8_t> buf;
	buf.reserve(taglen + alen + blen + clen);
	append_bytes(buf, tag, taglen);
	append_bytes(buf, a, alen);
	append_bytes(buf, b, blen);
	append_bytes(buf, c, clen);
	blake3_hash(buf.data(), buf.size(), NULL, out);
}

int dataset_get(void *ctx, uint32_t index, uint8_t *x)
{
	Dataset *ds = (Dataset *)ctx;
	if (index >= ds->n)
		return 0;
	memcpy(x, ds->values.data() + (size_t)index * ds->nin, ds->nin);
	return ds->labels[index];
}

std::shared_ptr<Model> find_model(const uint8_t hash[32])
{
	std::lock_guard<std::mutex> lock(g_state_lock);
	for (auto it = g_models.begin(); it != g_models.end(); ++it) {
		if (!memcmp((*it)->hash, hash, 32)) {
			// A combined job can keep using one model while the other changes.
			std::rotate(it, it + 1, g_models.end());
			return g_models.back();
		}
	}
	return std::shared_ptr<Model>();
}

/* Compare two 256-bit little-endian integers: return true when a <= b. */
bool le_le(const uint8_t a[32], const uint8_t b[32])
{
	for (int i = 31; i >= 0; i--) {
		if (a[i] != b[i])
			return a[i] < b[i];
	}
	return true;
}

/* Re-check a GPU hit with the portable reference before submitting it. */
int verify_ticket(const Model &m, int slot, const uint8_t header[80], uint8_t ticket[32])
{
	if (slot < 0 || slot >= (int)g_datasets.size() || !m.ref)
		return -1;
	Dataset &ds = g_datasets[slot];
	const neb2_arch *a = neb2_arch_get(ds.arch);
	if (!a || a->id != m.arch)
		return -1;

	uint8_t key[32];
	blake3_hash(header, 80, NULL, key);

	neb2_dataset nd;
	nd.n = ds.n;
	nd.get = dataset_get;
	nd.ctx = &ds;

	std::vector<int32_t> grad((size_t)a->nweights);
	uint8_t digest[32];
	return neb2_share_eval(m.ref.get(), &nd, key, grad.data(), digest, ticket,
	                       NULL, NULL);
}

/* Little-endian 256-bit compare, strict. */
bool le_lt(const uint8_t a[32], const uint8_t b[32])
{
	return le_le(a, b) && memcmp(a, b, 32) != 0;
}

/* In-miner check of every table this thread uploads: the CPU reference
 * tickets of NEB_ST_N nonces of a fixed header, then the GPU hit set through the shipping
 * launcher at bound = the 2nd lowest ticket (exactly the two lowest nonces) and at that
 * ticket - 1 (exactly the lowest). A mismatch refuses to mine (selftest_gate); a failure to
 * run (CUDA resource, host memory) only warns. NEBHASH_SELFTEST_FAULT=1 gives the GPU the
 * 3rd lowest ticket for the first leg, =2 the 2nd lowest for the second leg: both must fail. */
bool scan_selftest(int thr_id, neb2t_scan *h, const Model &m, int slot, bool *sparse_ok)
{
	static bool logged[MAX_GPUS];
	const char *fenv = getenv("NEBHASH_SELFTEST_FAULT");
	const int fault = fenv ? atoi(fenv) : 0;
	if (fault)
		gpulog(LOG_WARNING, thr_id, "nebhash: SELF-TEST FAULT INJECTION ACTIVE (%d) -- for testing only", fault);
	struct timeval t0, t1;
	gettimeofday(&t0, NULL);

	uint8_t header[80];
	for (int i = 0; i < 80; i++)
		header[i] = (uint8_t)(i * 37 + 11);
	const uint32_t start = 0x104d;   /* not aligned to anything */
	struct Tk { uint8_t t[32]; uint32_t nonce; } v[NEB_ST_N];
	std::vector<std::thread> th;
	int bad = 0;
	std::mutex bad_lock;
	unsigned nt = std::thread::hardware_concurrency();
	if (nt == 0) nt = 4;
	if (nt > NEB_ST_N) nt = NEB_ST_N;
	for (unsigned t = 0; t < nt; t++)
		th.emplace_back([&, t] {
			uint8_t hd[80];
			memcpy(hd, header, 80);
			for (unsigned i = t; i < NEB_ST_N; i += nt) {
				v[i].nonce = start + i;
				write_le32(hd + 76, v[i].nonce);
				if (verify_ticket(m, slot, hd, v[i].t) != 0) {
					std::lock_guard<std::mutex> lock(bad_lock);
					bad++;
				}
			}
		});
	for (auto &x : th) x.join();
	if (bad) {
		gpulog(LOG_WARNING, thr_id, "nebhash self-test could not run (CPU reference failed), continuing");
		return true;
	}
	std::sort(v, v + NEB_ST_N, [](const Tk &a, const Tk &b) { return le_lt(a.t, b.t); });

	uint8_t bound[32];
	uint32_t hits[NEB_MAX_HITS + 1], nh = 0;
	bool ran = true, leg_a = true, leg_b = true;
	/* every launch shape the scan may pick for this model (128 and 32 threads), each pinned in turn */
	const int shapes = neb2t_scan_shapes(h);
	int bad_shape = -1;

	for (int sh = 0; sh < shapes && ran && leg_a && leg_b; sh++) {
		neb2t_scan_pin_shape(h, sh);
		memcpy(bound, v[fault == 1 ? 2 : 1].t, 32);
		if (neb2t_scan_run(h, header, start, NEB_ST_N, bound, hits, &nh) != 0)
			ran = leg_a = leg_b = selftest_cuda_fault();   /* false: neither leg ran */
		else
			leg_a = nh == 2 && ((hits[0] == v[0].nonce && hits[1] == v[1].nonce) ||
			                    (hits[0] == v[1].nonce && hits[1] == v[0].nonce));

		memcpy(bound, v[1].t, 32);
		if (fault != 2)
			for (int i = 0; i < 32 && bound[i]-- == 0; i++) {}   /* bound - 1 */
		if (ran) {
			if (neb2t_scan_run(h, header, start, NEB_ST_N, bound, hits, &nh) != 0)
				ran = leg_b = selftest_cuda_fault();
			else
				leg_b = nh == 1 && hits[0] == v[0].nonce;
		}
		if (!ran || !leg_a || !leg_b)
			bad_shape = sh;
	}
	neb2t_scan_pin_shape(h, -1);

	/* Sparse scan: the attempts it evaluates in NEB_ST_SPARSE nonces (GPU dump with tickets), the first NEB_ST_N by
	 * nonce checked against the CPU reference, then the sparse scan over the sub-range holding exactly those, at
	 * the 2nd lowest ticket and at that - 1. NEBHASH_SELFTEST_FAULT=3 / 4 break those legs as 1 / 2 do above, =5 one
	 * dumped ticket. A model with fewer than 2 selected nonces there is not tested and never uses the sparse scan. */
	bool sp_ran = true, sp_dump = true, sp_a = true, sp_b = true;
	int sp_k = 0;
	if (ran && leg_a && leg_b) {
		std::vector<uint32_t> dn(NEB_ST_SPARSE);
		std::vector<uint8_t> dt((size_t)32 * NEB_ST_SPARSE);
		uint32_t nd = 0;
		if (neb2t_scan_sparse_dump(h, header, start, NEB_ST_SPARSE, NEB_ST_SPARSE, dn.data(), dt.data(), &nd) != 0)
			sp_ran = selftest_cuda_fault();
		else if (nd >= 2) {
			std::vector<uint32_t> o(nd);
			for (uint32_t i = 0; i < nd; i++) o[i] = i;
			std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return dn[a] < dn[b]; });
			if (fault == 5)
				dt[(size_t)32 * o[nd > 2 ? 2 : 0] + 7] ^= 1;   /* one checked ticket off by a bit */
			sp_k = (int)std::min<uint32_t>(nd, NEB_ST_N);
			struct St { uint8_t t[32]; uint32_t nonce; bool ok; } w[NEB_ST_N];
			std::vector<std::thread> th2;
			for (unsigned t = 0; t < nt; t++)
				th2.emplace_back([&, t] {
					uint8_t hd[80];
					memcpy(hd, header, 80);
					for (int i = (int)t; i < sp_k; i += (int)nt) {
						w[i].nonce = dn[o[i]];
						write_le32(hd + 76, w[i].nonce);
						w[i].ok = verify_ticket(m, slot, hd, w[i].t) == 0 &&
						          memcmp(w[i].t, &dt[(size_t)32 * o[i]], 32) == 0;
					}
				});
			for (auto &x : th2) x.join();
			for (int i = 0; i < sp_k; i++) sp_dump = sp_dump && w[i].ok;
			const uint32_t cnt = w[sp_k - 1].nonce - start + 1;
			std::sort(w, w + sp_k, [](const St &a, const St &b) { return le_lt(a.t, b.t); });
			uint32_t ev = 0;
			memcpy(bound, w[fault == 3 && sp_k > 2 ? 2 : 1].t, 32);
			if (neb2t_scan_run_sparse(h, header, start, cnt, bound, hits, &nh, &ev) != 0)
				sp_ran = sp_a = sp_b = selftest_cuda_fault();
			else
				sp_a = ev == (uint32_t)sp_k && nh == 2 &&
				       ((hits[0] == w[0].nonce && hits[1] == w[1].nonce) || (hits[0] == w[1].nonce && hits[1] == w[0].nonce));
			memcpy(bound, w[1].t, 32);
			if (fault != 4)
				for (int i = 0; i < 32 && bound[i]-- == 0; i++) {}
			if (sp_ran) {
				if (neb2t_scan_run_sparse(h, header, start, cnt, bound, hits, &nh, &ev) != 0)
					sp_ran = sp_b = selftest_cuda_fault();
				else
					sp_b = ev == (uint32_t)sp_k && nh == 1 && hits[0] == w[0].nonce;
			}
		}
	}
	if (sparse_ok)
		*sparse_ok = sp_ran && sp_k >= 2 && sp_dump && sp_a && sp_b;

	gettimeofday(&t1, NULL);
	const double ms = 1e3 * (t1.tv_sec - t0.tv_sec) + 1e-3 * (t1.tv_usec - t0.tv_usec);
	const bool passed = ran && leg_a && leg_b && sp_dump && sp_a && sp_b;
	if (!(ran && leg_a && leg_b))
		gpulog(LOG_ERR, thr_id, "nebhash self-test FAILED (slot %d, launch shape %d of %d: GPU hits at rank 2 %s, at rank 2 - 1 %s)",
			slot, bad_shape + 1, shapes,
			leg_a ? "ok" : (ran ? "WRONG" : "not run"), leg_b ? "ok" : (ran ? "WRONG" : "not run"));
	else if (!passed)
		gpulog(LOG_ERR, thr_id, "nebhash self-test FAILED (slot %d, sparse scan: tickets %s, hits at rank 2 %s, at rank 2 - 1 %s)",
			slot, sp_dump ? "ok" : "WRONG", sp_a ? "ok" : "WRONG", sp_b ? "ok" : "WRONG");
	else if (!logged[thr_id] || opt_debug) {
		gpulog(logged[thr_id] ? LOG_DEBUG : LOG_INFO, thr_id,
			"nebhash self-test passed (slot %d, %d launch shape%s, GPU == CPU hit sets at rank 2 and rank 2 - 1 of %d nonces; "
			"sparse scan %s, %.0f ms)",
			slot, shapes, shapes > 1 ? "s" : "", NEB_ST_N,
			sp_k >= 2 ? "tickets and hit sets ok" : (sp_ran ? "not tested (model has too few zero-gradient samples)" : "not run"), ms);
		logged[thr_id] = true;
	}
	return selftest_gate(thr_id, "nebhash", passed);
}

bool ensure_scan(int thr_id, int slot, const uint8_t model_hash[32], int handle_slot = -1)
{
	if (thr_id < 0 || thr_id >= MAX_GPUS || slot < 0 || slot >= NEB_MAX_SLOTS)
		return false;
	int dev = device_map[thr_id];
	if (dev < 0 || slot >= (int)g_datasets.size())
		return false;

	std::shared_ptr<Model> m = find_model(model_hash);
	if (!m)
		return false;
	Dataset &ds = g_datasets[slot];
	const neb2_arch *a = neb2_arch_get(ds.arch);
	if (!a || a->id != m->arch)
		return false;

	ScanHandle *&ref = g_scans[thr_id][handle_slot < 0 ? slot : handle_slot];
	if (!ref)
		ref = new ScanHandle();

	if (!ref->h) {
		int rc = neb2t_scan_open(dev, a->id, ds.values.data(), ds.labels.data(),
		                        ds.n, m->weights.data(), NEB_SCAN_CAP,
		                        NEB_MAX_HITS, &ref->h);
		if (rc != 0) {
			applog(LOG_ERR, "nebhash: neb2t_scan_open failed on GPU %d (%d)", dev, rc);
			return false;
		}
		ref->arch = a->id;
		/* opening the handle already built and uploaded this model */
		memcpy(ref->model_hash, model_hash, 32);
		ref->combined_test_slot = -1;
		ref->calls = ref->mode = 0;
		ref->rate_table = ref->rate_sparse = ref->frac = 0;
		scan_selftest(thr_id, ref->h, *m, slot, &ref->sparse_ok);
	} else if (ref->arch != a->id) {
		neb2t_scan_close(ref->h);
		ref->h = NULL;
		return ensure_scan(thr_id, slot, model_hash, handle_slot);
	}

	if (memcmp(ref->model_hash, model_hash, 32)) {
		int rc = neb2t_scan_set_model(ref->h, m->weights.data());
		if (rc != 0) {
			applog(LOG_ERR, "nebhash: model upload failed on GPU %d (%d)", dev, rc);
			return false;
		}
		memcpy(ref->model_hash, model_hash, 32);
		ref->combined_test_slot = -1;
		ref->logged_threads = 0;
		ref->calls = ref->mode = 0;
		ref->rate_table = ref->rate_sparse = ref->frac = 0;
		scan_selftest(thr_id, ref->h, *m, slot, &ref->sparse_ok);
	}
	return true;
}

void close_all_scans()
{
	for (int t = 0; t < MAX_GPUS; t++) {
		for (int s = 0; s < NEB_SCAN_SLOTS; s++) {
			if (g_scans[t][s]) {
				neb2t_scan_close(g_scans[t][s]->h);
				delete g_scans[t][s];
				g_scans[t][s] = NULL;
			}
		}
	}
}

} /* namespace */

void nebhash_set_dataset_option(const char *path)
{
	if (!path)
		return;
	snprintf(g_dataset_path, sizeof(g_dataset_path), "%s", path);
}

const char *nebhash_dataset_option(void)
{
	return g_dataset_path[0] ? g_dataset_path : NULL;
}

int nebhash_dataset_loaded(void)
{
	return !g_datasets.empty();
}

void nebhash_dataset_hash(uint8_t out[32])
{
	memcpy(out, g_dataset_hash, 32);
}

int nebhash_load_dataset_file(const char *path)
{
	FILE *f = fopen(path, "rb");
	if (!f) {
		applog(LOG_ERR, "nebhash: cannot open dataset %s", path);
		return -1;
	}
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return -1;
	}
	long filelen = ftell(f);
	if (filelen <= 8 || fseek(f, 0, SEEK_SET) != 0) {
		fclose(f);
		return -1;
	}
	std::vector<uint8_t> bytes((size_t)filelen);
	if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) {
		fclose(f);
		applog(LOG_ERR, "nebhash: short read on dataset %s", path);
		return -1;
	}
	fclose(f);

	if (memcmp(bytes.data(), "NMDS", 4)) {
		applog(LOG_ERR, "nebhash: %s has no NMDS header", path);
		return -1;
	}
	uint32_t count = read_le32(bytes.data() + 4);
	if (!count || count > NEB_MAX_SLOTS) {
		applog(LOG_ERR, "nebhash: dataset count %u out of range", count);
		return -1;
	}

	size_t pos = 8;
	std::vector<Dataset> loaded;
	for (uint32_t i = 0; i < count; i++) {
		if (pos + 12 > bytes.size() || memcmp(bytes.data() + pos, "NMD2", 4)) {
			applog(LOG_ERR, "nebhash: dataset %u has no NMD2 header", i);
			return -1;
		}
		uint32_t arch_id = read_le32(bytes.data() + pos + 4);
		uint32_t n = read_le32(bytes.data() + pos + 8);
		const neb2_arch *a = neb2_arch_get((int)arch_id);
		if (!a || !n) {
			applog(LOG_ERR, "nebhash: dataset %u has unsupported arch %u", i, arch_id);
			return -1;
		}
		size_t need = (size_t)a->nin + 1;
		size_t total = 12 + (size_t)n * need;
		if (pos + total > bytes.size()) {
			applog(LOG_ERR, "nebhash: dataset %u is truncated", i);
			return -1;
		}

		Dataset ds;
		ds.arch = (int)arch_id;
		ds.nin = (uint32_t)a->nin;
		ds.n = n;
		ds.values.resize((size_t)n * a->nin);
		ds.labels.resize(n);
		for (uint32_t j = 0; j < n; j++) {
			const uint8_t *rec = bytes.data() + pos + 12 + (size_t)j * need;
			memcpy(ds.values.data() + (size_t)j * a->nin, rec, a->nin);
			ds.labels[j] = rec[a->nin];
			if (ds.labels[j] >= NEB2_NOUT) {
				applog(LOG_ERR, "nebhash: dataset %u sample %u has bad label", i, j);
				return -1;
			}
		}
		pos += total;
		loaded.push_back(std::move(ds));
	}
	if (pos != bytes.size()) {
		applog(LOG_ERR, "nebhash: trailing bytes in dataset file");
		return -1;
	}

	close_all_scans();
	g_models.clear();
	g_datasets = std::move(loaded);
	blake3_hash(bytes.data(), bytes.size(), NULL, g_dataset_hash);
	return 0;
}

int nebhash_have_model(const uint8_t hash[32])
{
	return find_model(hash) != NULL;
}

int nebhash_set_model(int slot, const uint8_t hash[32],
                      const uint8_t *packed, size_t packed_len)
{
	if (slot < 0 || slot >= (int)g_datasets.size())
		return -1;
	const Dataset &ds = g_datasets[slot];
	const neb2_arch *a = neb2_arch_get(ds.arch);
	if (!a || !packed || packed_len != (size_t)a->nweights / 2)
		return -1;

	Model m;
	memcpy(m.hash, hash, 32);
	m.slot = slot;
	m.arch = a->id;
	m.weights.resize((size_t)a->nweights);
	for (int i = 0; i < a->nweights; i++) {
		uint8_t nibble = (i & 1) ? (packed[i / 2] >> 4) : (packed[i / 2] & 15);
		m.weights[i] = (int8_t)((int8_t)(nibble << 4) >> 4);
	}

	m.ref.reset(new neb2_model);
	memset(m.ref.get(), 0, sizeof(neb2_model));
	m.ref->arch = a->id;
	memcpy(m.ref->w, m.weights.data(), (size_t)a->nweights);

	uint8_t wh[32], rh[32];
	neb2_model_hashes(m.ref.get(), wh, rh);
	if (memcmp(wh, hash, 32)) {
		applog(LOG_ERR, "nebhash: set_model weights_hash mismatch");
		return -1;
	}

	std::lock_guard<std::mutex> lock(g_state_lock);
	std::shared_ptr<Model> published = std::make_shared<Model>(std::move(m));
	for (size_t i = 0; i < g_models.size(); i++) {
		if (!memcmp(g_models[i]->hash, hash, 32)) {
			g_models[i] = published;
			return 0;
		}
	}
	/* Models arrive every block; only a few are needed for hit verification. */
	if (g_models.size() >= 4)
		g_models.erase(g_models.begin());
	g_models.push_back(published);
	return 0;
}

double nebhash_target_to_diff(const uint8_t le[32])
{
	/* Match yiimp's nebhash_le_to_diff(): 2^256 / (target + 1). The inverse
	 * nebhash_diff_to_target() there uses 2^256 / diff - 1, so dropping the
	 * +1 here would report a slightly different difficulty than the pool. */
	long double t = 0.0L;
	for (int i = 31; i >= 0; i--)
		t = t * 256.0L + le[i];
	return (double)(ldexpl(1.0L, 256) / (t + 1.0L));
}

int nebhash_build_header(uint32_t version, const uint8_t parent[32],
                         const uint8_t *cb_prefix, size_t cb_prefix_len,
                         const uint8_t *xn1, size_t xn1_len,
                         const uint8_t *xn2, size_t xn2_len,
                         const uint8_t *cb_suffix, size_t cb_suffix_len,
                         const uint8_t *branch, size_t branch_count,
                         uint32_t tx_count, const uint8_t shares_root[32],
                         uint32_t ntime, uint32_t bits, uint8_t header[80])
{
	std::vector<uint8_t> coinbase;
	coinbase.reserve(cb_prefix_len + xn1_len + xn2_len + cb_suffix_len);
	append_bytes(coinbase, cb_prefix, cb_prefix_len);
	append_bytes(coinbase, xn1, xn1_len);
	append_bytes(coinbase, xn2, xn2_len);
	append_bytes(coinbase, cb_suffix, cb_suffix_len);
	if (coinbase.empty())
		return -1;

	uint8_t coinhash[32], root[32], le[4];
	blake3_hash(coinbase.data(), coinbase.size(), NULL, coinhash);
	hash_parts("leaf", 4, coinhash, 32, NULL, 0, NULL, 0, root);
	for (size_t i = 0; i < branch_count; i++)
		hash_parts("node", 4, root, 32, branch + i * 32, 32, NULL, 0, root);
	write_le32(le, tx_count);
	hash_parts("body", 4, le, 4, root, 32, shares_root, 32, root);

	write_le32(header, version);
	memcpy(header + 4, parent, 32);
	memcpy(header + 36, root, 32);
	write_le32(header + 68, ntime);
	write_le32(header + 72, bits);
	write_le32(header + 76, 0);   /* nonce, rolled by the scan */
	return 0;
}

/* NEBHASH_BENCH_MODELS=file[,file]: models captured from mining.set_model, one per file as
 * "slot weights_hash packed_hex" (hex as on the wire), installed through nebhash_set_model (weights hash
 * checked). Lets --benchmark run real, trained models, which the sparse scans need. */
static bool bench_load_models(const char *list, std::vector<std::shared_ptr<Model>> &made)
{
	std::string all(list);
	size_t at = 0;
	while (at <= all.size() && made.size() < 2) {
		const size_t comma = all.find(',', at);
		const std::string path = all.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
		at = comma == std::string::npos ? all.size() + 1 : comma + 1;
		FILE *f = fopen(path.c_str(), "rb");
		if (!f) {
			applog(LOG_ERR, "nebhash benchmark: cannot open model file %s", path.c_str());
			return false;
		}
		std::string text;
		char buf[65536];
		size_t got;
		while ((got = fread(buf, 1, sizeof(buf), f)) > 0)
			text.append(buf, got);
		fclose(f);
		int slot = -1;
		char hhex[65] = { 0 };
		int used = 0;
		if (sscanf(text.c_str(), "%d %64s %n", &slot, hhex, &used) < 2 || strlen(hhex) != 64) {
			applog(LOG_ERR, "nebhash benchmark: %s is not \"slot weights_hash packed_hex\"", path.c_str());
			return false;
		}
		auto unhex = [](const char *h, size_t n, std::vector<uint8_t> &out) {
			out.clear();
			for (size_t i = 0; i + 1 < n; i += 2) {
				unsigned v;
				if (sscanf(h + i, "%2x", &v) != 1)
					return false;
				out.push_back((uint8_t)v);
			}
			return true;
		};
		std::vector<uint8_t> hash, packed;
		const char *p = text.c_str() + used;
		size_t plen = strspn(p, "0123456789abcdefABCDEF");
		if (!unhex(hhex, 64, hash) || !unhex(p, plen, packed) ||
		    nebhash_set_model(slot, hash.data(), packed.data(), packed.size()) != 0) {
			applog(LOG_ERR, "nebhash benchmark: model file %s rejected (slot %d)", path.c_str(), slot);
			return false;
		}
		made.push_back(find_model(hash.data()));
	}
	return !made.empty();
}

int nebhash_benchmark_init(void)
{
	if (g_datasets.empty())
		return -1;
	const char *cenv = getenv("NEBHASH_BENCH_COMBINED");
	const bool combined = cenv && atoi(cenv) != 0;
	int slot2 = g_datasets.size() > 1 ? 1 : 0;
	static const uint8_t seeds[2][33] = { "ccminer-nebhash-benchmark-seed-0", "ccminer-nebhash-benchmark-seed-1" };
	std::vector<std::shared_ptr<Model>> made;
	if (const char *menv = getenv("NEBHASH_BENCH_MODELS")) {
		if (!bench_load_models(menv, made) || made[0]->slot != 0 || (combined && made.size() < 2)) {
			applog(LOG_ERR, "nebhash benchmark: NEBHASH_BENCH_MODELS needs a slot-0 model file first%s",
				combined ? " and a second model file" : "");
			return -1;
		}
		if (combined)
			slot2 = made[1]->slot;
		applog(LOG_INFO, "nebhash benchmark: model%s from NEBHASH_BENCH_MODELS (slot%s 0%s)", made.size() > 1 ? "s" : "",
			combined ? "s" : "", combined ? (slot2 ? " + 1" : " + 0") : "");
	}
	for (int k = (int)made.size(); k < (combined ? 2 : 1); k++) {
		const int slot = k ? slot2 : 0;
		const neb2_arch *a = neb2_arch_get(g_datasets[slot].arch);
		if (!a)
			return -1;
		auto m = std::make_shared<Model>();
		m->slot = slot;
		m->arch = a->id;
		m->ref.reset(new neb2_model);
		memset(m->ref.get(), 0, sizeof(neb2_model));
		if (neb2_model_init(a->id, seeds[k], m->ref.get()) != 0)
			return -1;
		m->weights.assign(m->ref->w, m->ref->w + a->nweights);
		uint8_t rh[32];
		neb2_model_hashes(m->ref.get(), m->hash, rh);
		made.push_back(m);
	}
	memcpy(g_bench_model, made[0]->hash, 32);
	if (combined) {
		memcpy(g_bench_model2, made[1]->hash, 32);
		g_bench_slot2 = (uint8_t)slot2;
		applog(LOG_INFO, "nebhash benchmark: combined ticket (NEB 1.1.0), %s models on slots 0 + %d",
			getenv("NEBHASH_BENCH_MODELS") ? "loaded" : "seeded", slot2);
	}
	std::lock_guard<std::mutex> lock(g_state_lock);
	g_models = made;
	g_bench_combined = combined;
	g_bench_ready = true;
	return 0;
}

/* --benchmark: the seeded model of slot 0 (an untrained model: its rate is not a live rate,
 * compare benchmarks only with each other), a per-thread header, one share per 2^NEB_BENCH_BITS
 * attempts. Every GPU hit is re-verified on the CPU exactly as in the pool path. */
static int bench_scan(int thr_id, struct work *work, unsigned long *hashes_done)
{
	BenchJob &b = g_bench[thr_id];
	if (!b.ready) {
		for (int i = 0; i < 80; i++)
			b.header[i] = (uint8_t)(i * 13 + 5 + thr_id);
		b.cursor = 0;
		b.ready = true;
	}
	if (!g_bench_ready || !ensure_scan(thr_id, 0, g_bench_model)) {
		usleep(1000 * 1000);
		return -1;
	}
	uint8_t target[32];
	memset(target, 0xff, 32);
	target[31] = target[30] = 0;
	target[29] = (uint8_t)((1u << (256 - NEB_BENCH_BITS - 232)) - 1);   /* 2^(256 - bits) - 1 */
	const uint32_t start = b.cursor, count = NEB_SCAN_CAP;
	uint32_t hits[NEB_MAX_HITS + 1], nhits = 0;
	int rc = neb2t_scan_run(g_scans[thr_id][0]->h, b.header, start, count, target, hits, &nhits);
	if (rc != 0) {
		applog(LOG_ERR, "nebhash: scan failed on GPU %d (%d)", device_map[thr_id], rc);
		usleep(1000 * 1000);
		return -1;
	}
	b.cursor = start + count;
	if (b.cursor < start) {   /* range exhausted: next header */
		b.header[0]++;
		b.cursor = 0;
	}
	*hashes_done = count;
	std::shared_ptr<Model> m = find_model(g_bench_model);
	uint8_t header[80];
	memcpy(header, b.header, 80);
	int found = 0;
	for (uint32_t i = 0; i < nhits && i < NEB_MAX_HITS; i++) {
		write_le32(header + 76, hits[i]);
		uint8_t ticket[32];
		b.hits++;
		if (!m || verify_ticket(*m, 0, header, ticket) != 0 || !le_le(ticket, target)) {
			gpulog(LOG_WARNING, thr_id, "nebhash benchmark: GPU hit %08x does not validate on the CPU", hits[i]);
			continue;
		}
		b.verified++;
		if (found < MAX_NONCES) {
			work->nonces[found] = hits[i];
			work->sharediff[found] = nebhash_target_to_diff(ticket);
			found++;
		}
	}
	if (time(NULL) - b.last_log >= 30 && b.hits) {
		gpulog(LOG_INFO, thr_id, "nebhash benchmark: %llu GPU hits, %llu CPU-verified",
			(unsigned long long)b.hits, (unsigned long long)b.verified);
		b.last_log = time(NULL);
	}
	work->valid_nonces = found;
	return found;
}

static int verify_combined_ticket(const Model &first, const Model &second, const struct work *work,
                                  const uint8_t header[80], uint8_t ticket[32])
{
	const Model *models[] = {&first, &second};
	const uint8_t slots[] = {work->neb_slot, work->neb_second_slot};
	uint8_t input[96], stream[128];
	uint8_t *key = input + 64;
	blake3_hash(header, 80, NULL, key);
	chacha8_stream(key, stream, sizeof(stream));
	for (int i = 0; i < 2; ++i) {
		Dataset &ds = g_datasets[slots[i]];
		const neb2_arch *a = neb2_arch_get(ds.arch);
		if (!a || a->id != models[i]->arch || !models[i]->ref)
			return -1;
		uint32_t indices[NEB_NB];
		for (int j = 0; j < NEB_NB; ++j)
			indices[j] = (uint32_t)(((uint64_t)le32dec(stream + 64 * i + 4 * j) * ds.n) >> 32);
		neb2_dataset nd = {ds.n, dataset_get, &ds};
		std::vector<int32_t> grad((size_t)a->nweights);
		if (neb2_share_digest(models[i]->ref.get(), &nd, indices, grad.data(), input + 32 * i, NULL))
			return -1;
	}
	blake3_hash(input, sizeof(input), NULL, ticket);
	return 0;
}

/* Combined-ticket check (NEB 1.1.0), per model pair: run on the first combined job and again whenever
 * either model changes. CPU combined tickets (verify_combined_ticket) of NEB_ST_N nonces of the job's
 * header, then the GPU hit set through neb2t_scan_combined at bound = the lowest ticket (exactly that
 * nonce), the 2nd lowest (exactly the two lowest) and the 2nd lowest - 1 (exactly the lowest), for every
 * pair of launch shapes the scan may pick (four on sm_6x). A mismatch refuses to mine (selftest_gate); a
 * failure to run (CUDA resource, CPU reference) only warns. NEBHASH_SELFTEST_FAULT=6 gives the GPU the
 * 3rd lowest ticket for the rank-2 leg, =7 leaves the rank-2 - 1 bound undecremented: both must fail. */
static bool combined_selftest(int thr_id, neb2t_scan *first, neb2t_scan *second,
                              const Model &m0, const Model &m1, const struct work *work, bool *csparse_ok)
{
	*csparse_ok = false;
	static bool logged[MAX_GPUS];
	const char *fenv = getenv("NEBHASH_SELFTEST_FAULT");
	const int fault = fenv ? atoi(fenv) : 0;
	struct timeval t0, t1;
	gettimeofday(&t0, NULL);

	constexpr uint32_t start = 0x104d;   /* not aligned to anything */
	struct Ticket { uint8_t hash[32]; uint32_t nonce; } v[NEB_ST_N];
	uint8_t header[80];
	memcpy(header, work->neb_header, sizeof(header));
	int bad = 0;
	std::mutex bad_lock;
	unsigned nt = std::thread::hardware_concurrency();
	if (nt == 0) nt = 4;
	if (nt > NEB_ST_N) nt = NEB_ST_N;
	std::vector<std::thread> th;
	for (unsigned t = 0; t < nt; t++)
		th.emplace_back([&, t] {
			uint8_t hd[80];
			memcpy(hd, header, 80);
			for (unsigned i = t; i < NEB_ST_N; i += nt) {
				v[i].nonce = start + i;
				write_le32(hd + 76, v[i].nonce);
				if (verify_combined_ticket(m0, m1, work, hd, v[i].hash) != 0) {
					std::lock_guard<std::mutex> lock(bad_lock);
					bad++;
				}
			}
		});
	for (auto &x : th) x.join();
	if (bad) {
		gpulog(LOG_WARNING, thr_id, "nebhash combined self-test could not run (CPU reference failed), continuing");
		return true;
	}
	std::sort(v, v + NEB_ST_N, [](const Ticket &a, const Ticket &b) { return le_lt(a.hash, b.hash); });

	/* the GPU hit set at `bound` must be exactly {v[0]} (want 1) or {v[0], v[1]} (want 2) */
	auto leg = [&](const uint8_t *bound, uint32_t want, bool *ran) {
		uint32_t hits[NEB_MAX_HITS + 1], nh = 0;
		if (neb2t_scan_combined(first, second, header, start, NEB_ST_N, bound, hits, &nh) != 0) {
			*ran = selftest_cuda_fault();
			return false;
		}
		if (nh != want)
			return false;
		const bool has0 = std::find(hits, hits + nh, v[0].nonce) != hits + nh;
		const bool has1 = std::find(hits, hits + nh, v[1].nonce) != hits + nh;
		return want == 1 ? has0 : (has0 && has1);
	};
	const int na = neb2t_scan_shapes(first), nb = neb2t_scan_shapes(second);
	bool ran = true, leg1 = true, leg2 = true, leg3 = true;
	int bad_a = -1, bad_b = -1;
	for (int sa = 0; sa < na && ran && leg1 && leg2 && leg3; sa++)
		for (int sb = 0; sb < nb && ran && leg1 && leg2 && leg3; sb++) {
			neb2t_scan_pin_shape(first, sa);
			neb2t_scan_pin_shape(second, sb);
			uint8_t bound[32];
			leg1 = leg(v[0].hash, 1, &ran);
			if (ran)
				leg2 = leg(v[fault == 6 ? 2 : 1].hash, 2, &ran);
			memcpy(bound, v[1].hash, 32);
			if (fault != 7)
				for (int i = 0; i < 32 && bound[i]-- == 0; i++) {}   /* bound - 1 */
			if (ran)
				leg3 = leg(bound, 1, &ran);
			if (!ran || !leg1 || !leg2 || !leg3) {
				bad_a = sa;
				bad_b = sb;
			}
		}
	neb2t_scan_pin_shape(first, -1);
	neb2t_scan_pin_shape(second, -1);

	/* Combined sparse scan. Nonces are classified on the CPU with the handles' active flags.
	 * Walk pass: caps pinned to 16, so every one-slot-sparse key is walked (a superset of any cap; with the model's own
	 * caps a sample may hold no key to walk); classes no walk / pair digest / walk model 0 / walk model 1 / skipped,
	 * digests counted up to 2 active draws. No-walk pass (cdirect_kernel, triple digests if built): caps pinned to the
	 * direct-draw count, up to 4 triple-digest keys + 4 others, 2 keys it must skip.
	 * Per pass: tested keys hit at their CPU ticket and not at ticket - 1, skipped keys evaluate nothing, and over
	 * NEB_ST_CSRANGE nonces at an all-ones bound hits and evaluated equal the CPU count. Every launch shape pair.
	 * NEBHASH_SELFTEST_FAULT=8 / 9 break the walk pass's ticket - 1 and count legs, =10 the no-walk pass's count leg.
	 * A pair with nothing to walk keeps the table scan. cs_ran: CUDA ran (a failure goes to the gate); cs_cpu: the
	 * CPU reference ran (a failure only keeps the table scan). */
	bool cs_ran = true, cs_cpu = true, cs_tickets = true, cs_skip = true, cs_range = true;
	std::vector<uint32_t> cls[5];
	std::vector<uint32_t> dsel, dskip;
	uint32_t in_range_d = 0, dother = 0;
	int DT0 = 1, DT1 = 1;
	neb2t_scan_combined_set_kmax(first, NEB_NB);
	uint32_t in_range = 0;
	if (ran && leg1 && leg2 && leg3 && neb2t_scan_combined_prepare(first, second) != 0) {
		cs_ran = false;
		selftest_cuda_fault();
	}
	if (ran && leg1 && leg2 && leg3 && cs_ran) {
		DT0 = neb2t_scan_direct_draws(first);
		DT1 = neb2t_scan_direct_draws(second);
		const int D0 = DT0 > 2 ? 2 : DT0, D1 = DT1 > 2 ? 2 : DT1;
		const uint32_t cs0 = start + NEB_ST_N;
		const uint32_t *f0 = neb2t_scan_flags(first), *f1 = neb2t_scan_flags(second);
		const uint32_t n0 = g_datasets[work->neb_slot].n, n1 = g_datasets[work->neb_second_slot].n;
		uint8_t hd[80], key[32], stream[128];
		memcpy(hd, header, 80);
		for (uint32_t i = 0; i < NEB_ST_CSCAN; i++) {
			write_le32(hd + 76, cs0 + i);
			blake3_hash(hd, 80, NULL, key);
			chacha8_stream(key, stream, sizeof(stream));
			int k0 = 0, k1 = 0;
			for (int j = 0; j < NEB_NB; j++) {
				const uint32_t s0 = (uint32_t)(((uint64_t)le32dec(stream + 4 * j) * n0) >> 32);
				const uint32_t s1 = (uint32_t)(((uint64_t)le32dec(stream + 64 + 4 * j) * n1) >> 32);
				k0 += (f0[s0 >> 5] >> (s0 & 31)) & 1;
				k1 += (f1[s1 >> 5] >> (s1 & 31)) & 1;
			}
			int c = k0 <= D0 && k1 <= D1 ? 1 : k1 <= D1 ? 2 : k0 <= D0 ? 3 : 0;
			if (c == 1 && (k0 == 2 || k1 == 2))
				c = 4;
			if (c && i < NEB_ST_CSRANGE)
				in_range++;
			if (cls[c].size() < (c == 1 || c == 4 ? 4u : c == 0 ? 2u : 8u))
				cls[c].push_back(cs0 + i);
			const bool d = k0 <= DT0 && k1 <= DT1;
			if (d && i < NEB_ST_CSRANGE)
				in_range_d++;
			if (d && ((DT0 == 3 && k0 == 3) || (DT1 == 3 && k1 == 3))) {
				if (dsel.size() - dother < 4) dsel.push_back(cs0 + i);
			} else if (d) {
				if (dother < 4) { dsel.push_back(cs0 + i); dother++; }
			} else if (dskip.size() < 2)
				dskip.push_back(cs0 + i);
		}
	}
	const bool cs_tested = !cls[2].empty() || !cls[3].empty();
	if (cs_tested) {
		std::vector<uint32_t> sel;
		for (int c = 1; c < 5; c++)
			sel.insert(sel.end(), cls[c].begin(), cls[c].end());
		const size_t nwalk = sel.size();   /* sel[nwalk..]: no-walk pass */
		sel.insert(sel.end(), dsel.begin(), dsel.end());
		std::vector<std::array<uint8_t, 32>> tk(sel.size());
		int cbad = 0;
		std::vector<std::thread> th3;
		for (unsigned t = 0; t < nt; t++)
			th3.emplace_back([&, t] {
				uint8_t hd[80];
				memcpy(hd, header, 80);
				for (size_t i = t; i < sel.size(); i += nt) {
					write_le32(hd + 76, sel[i]);
					if (verify_combined_ticket(m0, m1, work, hd, tk[i].data()) != 0) {
						std::lock_guard<std::mutex> lock(bad_lock);
						cbad++;
					}
				}
			});
		for (auto &x : th3) x.join();
		if (cbad) {
			gpulog(LOG_WARNING, thr_id, "nebhash combined sparse self-test could not run (CPU reference failed), "
				"using the table scan");
			cs_cpu = false;
		}
		uint8_t ff[32];
		memset(ff, 0xff, sizeof(ff));
		auto run = [&](uint32_t st, uint32_t cnt, const uint8_t *bound, uint32_t *nh, uint32_t *ev, uint32_t *hits) {
			if (neb2t_scan_combined_sparse(first, second, header, st, cnt, bound, hits, nh, ev) != 0) {
				cs_ran = false;
				selftest_cuda_fault();
				return false;
			}
			return true;
		};
		for (int sa = 0; sa < na && cs_cpu && cs_ran && cs_tickets && cs_skip && cs_range; sa++)
			for (int sb = 0; sb < nb && cs_cpu && cs_ran && cs_tickets && cs_skip && cs_range; sb++) {
				neb2t_scan_pin_shape(first, sa);
				neb2t_scan_pin_shape(second, sb);
				uint32_t hits[NEB_MAX_HITS + 1], nh = 0, ev = 0;
				for (size_t i = 0; i < nwalk && cs_ran && cs_tickets; i++) {
					uint8_t bound[32];
					memcpy(bound, tk[i].data(), 32);
					if (run(sel[i], 1, bound, &nh, &ev, hits))
						cs_tickets = nh == 1 && ev == 1 && hits[0] == sel[i];
					if (fault != 8)
						for (int k = 0; k < 32 && bound[k]-- == 0; k++) {}
					if (cs_ran && cs_tickets && run(sel[i], 1, bound, &nh, &ev, hits))
						cs_tickets = nh == 0;
				}
				for (size_t i = 0; i < cls[0].size() && cs_ran && cs_tickets && cs_skip; i++)
					if (run(cls[0][i], 1, ff, &nh, &ev, hits))
						cs_skip = nh == 0 && ev == 0;
				if (cs_ran && cs_tickets && cs_skip && run(start + NEB_ST_N, NEB_ST_CSRANGE, ff, &nh, &ev, hits)) {
					const uint32_t want = in_range + (fault == 9 ? 1 : 0);
					cs_range = nh == want && ev == want;
				}
				if (!cs_ran || !cs_tickets || !cs_skip || !cs_range) {
					bad_a = sa;
					bad_b = sb;
				}
			}
		neb2t_scan_pin_shape(first, -1);
		neb2t_scan_pin_shape(second, -1);
		/* no-walk pass: both caps pinned to the smaller direct-draw count, which selects cdirect_kernel */
		if (cs_cpu && cs_ran && cs_tickets && cs_skip && cs_range && !dsel.empty()) {
			neb2t_scan_combined_set_kmax(first, DT0 < DT1 ? DT0 : DT1);
			uint32_t hits[NEB_MAX_HITS + 1], nh = 0, ev = 0;
			for (size_t i = nwalk; i < sel.size() && cs_ran && cs_tickets; i++) {
				uint8_t bound[32];
				memcpy(bound, tk[i].data(), 32);
				if (run(sel[i], 1, bound, &nh, &ev, hits))
					cs_tickets = nh == 1 && ev == 1 && hits[0] == sel[i];
				if (fault != 8)
					for (int k = 0; k < 32 && bound[k]-- == 0; k++) {}
				if (cs_ran && cs_tickets && run(sel[i], 1, bound, &nh, &ev, hits))
					cs_tickets = nh == 0;
			}
			for (size_t i = 0; i < dskip.size() && cs_ran && cs_tickets && cs_skip; i++)
				if (run(dskip[i], 1, ff, &nh, &ev, hits))
					cs_skip = nh == 0 && ev == 0;
			if (cs_ran && cs_tickets && cs_skip && run(start + NEB_ST_N, NEB_ST_CSRANGE, ff, &nh, &ev, hits))
				cs_range = nh == in_range_d + (fault == 10 ? 1u : 0u) && ev == in_range_d + (fault == 10 ? 1u : 0u);
			if (!cs_ran || !cs_tickets || !cs_skip || !cs_range)
				bad_a = bad_b = -2;   /* logged as launch shapes -1+-1 */
		}
		*csparse_ok = cs_cpu && cs_ran && cs_tickets && cs_skip && cs_range;
	}
	neb2t_scan_combined_set_kmax(first, 0);

	gettimeofday(&t1, NULL);
	const double ms = 1e3 * (t1.tv_sec - t0.tv_sec) + 1e-3 * (t1.tv_usec - t0.tv_usec);
	const bool passed = ran && leg1 && leg2 && leg3 && cs_ran && cs_tickets && cs_skip && cs_range;
	if (!(ran && leg1 && leg2 && leg3))
		gpulog(LOG_ERR, thr_id, "nebhash combined self-test FAILED (slots %u+%u, launch shapes %d+%d: GPU hits at rank 1 %s, "
			"rank 2 %s, rank 2 - 1 %s)", work->neb_slot, work->neb_second_slot, bad_a + 1, bad_b + 1,
			leg1 ? "ok" : (ran ? "WRONG" : "not run"), leg2 ? "ok" : (ran ? "WRONG" : "not run"),
			leg3 ? "ok" : (ran ? "WRONG" : "not run"));
	else if (!passed)
		gpulog(LOG_ERR, thr_id, "nebhash combined self-test FAILED (slots %u+%u, sparse scan, launch shapes %d+%d: tickets %s, "
			"skipped nonces %s, selected count %s)", work->neb_slot, work->neb_second_slot, bad_a + 1, bad_b + 1,
			!cs_ran ? "not run" : cs_tickets ? "ok" : "WRONG", !cs_ran ? "not run" : cs_skip ? "ok" : "WRONG",
			!cs_ran ? "not run" : cs_range ? "ok" : "WRONG");
	else if (!logged[thr_id] || opt_debug) {
		gpulog(logged[thr_id] ? LOG_DEBUG : LOG_INFO, thr_id,
			"nebhash combined self-test passed (slots %u+%u, %d shape pairs; sparse scan %s; %.0f ms)",
			work->neb_slot, work->neb_second_slot, na * nb,
			*csparse_ok ? "ok" : (cs_tested ? "not run" : "not tested, no nonce to walk"), ms);
		logged[thr_id] = true;
	}
	return selftest_gate(thr_id, "nebhash", passed);
}

/* gpu_hits (optional) gets the GPU hit count before the CPU re-check, for the benchmark's hit / verified count */
static int scan_combined(int thr_id, struct work *work, uint32_t end, unsigned long *hashes_done,
                         uint32_t *gpu_hits = nullptr)
{
	const uint32_t start = work->data[19];
	if (start >= end)
		return 0;
	const int first_slot = work->neb_slot, second_slot = work->neb_second_slot;
	// Two models can refer to the same dataset without sharing a model table.
	const int second_handle = first_slot == second_slot ? NEB_MAX_SLOTS + second_slot : second_slot;
	const auto first = find_model(work->neb_model_hash);
	const auto second = find_model(work->neb_second_model_hash);
	if (!first || !second ||
	    !ensure_scan(thr_id, first_slot, work->neb_model_hash) ||
	    !ensure_scan(thr_id, second_slot, work->neb_second_model_hash, second_handle)) {
		usleep(1000 * 1000);
		return -1;
	}

	ScanHandle *first_scan = g_scans[thr_id][first_slot];
	ScanHandle *second_scan = g_scans[thr_id][second_handle];
	if (first_scan->combined_test_slot != second_slot ||
	    memcmp(first_scan->combined_test_hash, work->neb_second_model_hash, 32)) {
		if (!combined_selftest(thr_id, first_scan->h, second_scan->h, *first, *second, work, &first_scan->csparse_ok)) {
			usleep(1000 * 1000);
			return -1;
		}
		first_scan->ccalls = first_scan->cmode = 0;
		first_scan->crate_table = first_scan->crate_sparse = first_scan->cfrac = 0;
		first_scan->crate_ev = first_scan->cbudget = 0;
		first_scan->ckmax0 = first_scan->ckmax1 = 0;
		first_scan->combined_test_slot = second_slot;
		memcpy(first_scan->combined_test_hash, work->neb_second_model_hash, 32);
	}

	/* table or sparse per model pair, chosen as for one model (ScanHandle) */
	ScanHandle *cs = first_scan;
	const bool sparse = cs->csparse_ok && (cs->cmode == 2 || (cs->cmode == 0 && (cs->ccalls & 1)));
	/* windows as on the single-model path (an expected 1/8 share per call) */
	uint32_t window;
	if (sparse) {
		const double f = cs->cfrac > 0 ? cs->cfrac : 0.01;
		const double want = work->targetdiff / 8.0 / f;
		window = want <= (double)NEB_SPARSE_MIN ? NEB_SPARSE_MIN
		       : want >= (double)NEB_SPARSE_CAP ? NEB_SPARSE_CAP : (uint32_t)want;
	} else {
		window = NEB_SCAN_MIN;
		if (work->targetdiff / 8.0 > (double)NEB_SCAN_MIN)
			window = work->targetdiff / 8.0 >= (double)NEB_SCAN_CAP ? NEB_SCAN_CAP
			                                                       : (uint32_t)(work->targetdiff / 8.0);
	}
	const bool full = end - start >= window;   /* a call cut short by the slice end is not timed */
	const uint32_t count = std::min<uint32_t>(end - start, window);
	uint32_t hits[NEB_MAX_HITS + 1], nhits = 0, evaluated = count;
	if (nebwork_active()) {
		struct timeval tn;
		gettimeofday(&tn, NULL);
		const double now = tn.tv_sec + 1e-6 * tn.tv_usec;
		if (memcmp(cs->chdr, work->neb_header, sizeof(cs->chdr)) != 0) {
			if (cs->chdr_t > 0) {
				const double iv = now - cs->chdr_t;
				cs->cjob = cs->cjob > 0 ? 0.75 * cs->cjob + 0.25 * iv : iv;
			}
			memcpy(cs->chdr, work->neb_header, sizeof(cs->chdr));
			cs->chdr_t = now;
		}
	}
	if (sparse) {
		double budget = 0;
		if (nebwork_active() && cs->crate_ev > 0) {
			const double life = cs->cjob > 0 ? std::min(NEB_NATIVE_JOB_MAX, std::max(NEB_NATIVE_JOB_MIN,
				NEB_NATIVE_JOB_MARGIN * cs->cjob)) : NEB_NATIVE_JOB_SECS;
			budget = std::min(1.0, cs->crate_ev * life / (4294967296.0 / std::max(opt_n_threads, 1)));
		}
		if (budget > cs->cbudget || budget < 0.8 * cs->cbudget)
			cs->cbudget = budget;
		budget = cs->cbudget;
		neb2t_scan_combined_set_min_frac(first_scan->h, budget);
		int k0, k1;
		neb2t_scan_combined_kmax(first_scan->h, second_scan->h, &k0, &k1);
		if (cs->cmode == 2 && (k0 != cs->ckmax0 || k1 != cs->ckmax1)) {
			if (cs->ckmax0)
				gpulog(LOG_INFO, thr_id, "nebhash: walks up to %d / %d draws, nonce budget >= %.1f %%, job %.0f s",
					k0, k1, 100.0 * budget, cs->cjob);
			cs->ckmax0 = k0;
			cs->ckmax1 = k1;
		}
	}
	uint8_t header[80];
	memcpy(header, work->neb_header, sizeof(header));
	struct timeval c0, c1;
	gettimeofday(&c0, NULL);
	const int rc = sparse
		? neb2t_scan_combined_sparse(first_scan->h, second_scan->h, header, start, count,
		                             (const uint8_t *)work->target, hits, &nhits, &evaluated)
		: neb2t_scan_combined(first_scan->h, second_scan->h, header, start, count,
		                      (const uint8_t *)work->target, hits, &nhits);
	if (rc) {
		applog(LOG_ERR, "nebhash: combined scan failed on GPU %d (%d)", device_map[thr_id], rc);
		usleep(1000 * 1000);
		return -1;
	}

	if (sparse && count >= NEB_SPARSE_MIN / 4)
		cs->cfrac = (double)evaluated / count;
	gettimeofday(&c1, NULL);
	if (sparse && full) {
		const double sec = (c1.tv_sec - c0.tv_sec) + 1e-6 * (c1.tv_usec - c0.tv_usec);
		if (sec > 0)
			cs->crate_ev = cs->crate_ev > 0 ? 0.75 * cs->crate_ev + 0.25 * (evaluated / sec) : evaluated / sec;
	}
	if (cs->cmode == 0) {
		const double sec = (c1.tv_sec - c0.tv_sec) + 1e-6 * (c1.tv_usec - c0.tv_usec);
		if (!cs->csparse_ok)
			cs->cmode = 1;
		else if (full && sec > 0 && cs->ccalls >= 2)
			(sparse ? cs->crate_sparse : cs->crate_table) = evaluated / sec;
		if (cs->cmode == 0 && full && sec > 0 && ++cs->ccalls >= 4) {
			cs->cmode = cs->crate_sparse > cs->crate_table ? 2 : 1;
			int kmax0, kmax1;
			neb2t_scan_combined_kmax(first_scan->h, second_scan->h, &kmax0, &kmax1);
			gpulog(LOG_INFO, thr_id, "nebhash slots %d+%d: combined sparse scan %.2f MH/s (%.3f %% of nonces evaluated, "
				"walks up to %d / %d active draws), table %.2f MH/s: using the %s scan", first_slot, second_slot,
				cs->crate_sparse / 1e6, 100.0 * cs->cfrac, kmax0, kmax1, cs->crate_table / 1e6,
				cs->cmode == 2 ? "sparse" : "table");
		}
	}
	/* the work done: on the sparse path only the evaluated attempts count, as for the pool */
	*hashes_done = evaluated;
	work->data[19] = start + count - 1;
	if (gpu_hits)
		*gpu_hits = nhits;
	if (nhits > NEB_MAX_HITS)   /* the sparse scan reports every hit, stores NEB_MAX_HITS */
		nhits = NEB_MAX_HITS;
	int found = 0;
	for (uint32_t i = 0; i < nhits && found < MAX_NONCES; ++i) {
		uint8_t ticket[32];
		write_le32(header + 76, hits[i]);
		if (verify_combined_ticket(*first, *second, work, header, ticket) != 0 ||
		    !le_le(ticket, (const uint8_t *)work->target)) {
			gpulog(LOG_WARNING, thr_id, "nebhash: combined GPU hit %08x does not validate on the CPU", hits[i]);
			continue;
		}
		work->nonces[found] = hits[i];
		bn_set_target_ratio(work, (uint32_t *)ticket, found++);
	}
	work->valid_nonces = found;
	return found;
}

/* --benchmark with NEBHASH_BENCH_COMBINED=1: the shipping combined path (scan_combined, its self-test and
 * CPU re-check) on a synthetic combined job of the two seeded models, private header and cursor per thread,
 * one share per 2^NEB_BENCH_BITS attempts. Seeded models: not a live rate. */
static int bench_combined(int thr_id, struct work *work, unsigned long *hashes_done)
{
	BenchJob &b = g_bench[thr_id];
	if (!b.ready) {
		for (int i = 0; i < 80; i++)
			b.header[i] = (uint8_t)(i * 13 + 5 + thr_id);
		b.cursor = 0;
		b.ready = true;
	}
	if (!g_bench_ready) {
		usleep(1000 * 1000);
		return -1;
	}
	std::unique_ptr<struct work> w(new struct work);
	memset(w.get(), 0, sizeof(struct work));
	memcpy(w->neb_header, b.header, 80);
	w->is_nebhash = true;
	w->neb_combined = true;
	w->neb_slot = 0;
	w->neb_second_slot = g_bench_slot2;
	memcpy(w->neb_model_hash, g_bench_model, 32);
	memcpy(w->neb_second_model_hash, g_bench_model2, 32);
	uint8_t target[32];
	memset(target, 0xff, 32);
	target[31] = target[30] = 0;
	target[29] = (uint8_t)((1u << (256 - NEB_BENCH_BITS - 232)) - 1);   /* 2^(256 - bits) - 1 */
	memcpy(w->target, target, 32);
	w->targetdiff = (double)(1u << NEB_BENCH_BITS);
	w->data[19] = b.cursor;

	uint32_t gpu_hits = 0;
	const int found = scan_combined(thr_id, w.get(), UINT32_MAX, hashes_done, &gpu_hits);
	if (found < 0)
		return found;
	b.cursor = w->data[19] + 1;
	if (b.cursor == 0 || b.cursor == UINT32_MAX) {   /* range exhausted: next header */
		b.header[0]++;
		b.cursor = 0;
	}
	b.hits += gpu_hits;
	b.verified += (uint64_t)found;
	for (int i = 0; i < found; i++) {
		work->nonces[i] = w->nonces[i];
		work->sharediff[i] = w->sharediff[i];
	}
	work->valid_nonces = found;
	if (time(NULL) - b.last_log >= 30 && b.hits) {
		gpulog(LOG_INFO, thr_id, "nebhash combined benchmark: %llu GPU hits, %llu CPU-verified",
			(unsigned long long)b.hits, (unsigned long long)b.verified);
		b.last_log = time(NULL);
	}
	return found;
}

int nebhash_scanhash(int thr_id, struct work *work, uint32_t max_nonce,
                     unsigned long *hashes_done)
{
	*hashes_done = 0;
	work->valid_nonces = 0;
	if (opt_benchmark)
		return g_bench_combined ? bench_combined(thr_id, work, hashes_done) : bench_scan(thr_id, work, hashes_done);
	if (!work->is_nebhash || !nebhash_dataset_loaded())
		return -1;
	if (work->neb_combined)
		return scan_combined(thr_id, work, max_nonce, hashes_done);

	/* miner_thread retries a -1 at once: back off so a missing model or a
	 * failing GPU does not turn into a busy loop flooding the log */
	int slot = (int)work->neb_slot;
	if (!ensure_scan(thr_id, slot, work->neb_model_hash)) {
		usleep(1000 * 1000);
		return -1;
	}

	/* max_nonce is the END of this thread's nonce slice (miner_thread splits
	 * [0, 2^32) between GPUs that hash the same header), not a count: scanning
	 * past it would duplicate the next GPU's nonces. */
	uint32_t start = work->data[19];
	if (start >= max_nonce)
		return 0;
	ScanHandle *sh = g_scans[thr_id][slot];
	/* sparse only after a passed self-test; while measuring, the odd calls are sparse */
	const bool sparse = sh->sparse_ok && (sh->mode == 2 || (sh->mode == 0 && (sh->calls & 1)));
	uint32_t count = max_nonce - start, window;
	if (sparse) {
		/* keys per call: an expected 1/8 share per call as below, through the evaluated fraction */
		double f = sh->frac > 0 ? sh->frac : 0.01;
		double want = work->targetdiff / 8.0 / f;
		window = want <= (double)NEB_SPARSE_MIN ? NEB_SPARSE_MIN
		       : want >= (double)NEB_SPARSE_CAP ? NEB_SPARSE_CAP : (uint32_t)want;
	} else {
		window = NEB_SCAN_MIN;
		if (work->targetdiff / 8.0 > (double)NEB_SCAN_MIN)
			window = work->targetdiff / 8.0 >= (double)NEB_SCAN_CAP ? NEB_SCAN_CAP
			                                                       : (uint32_t)(work->targetdiff / 8.0);
	}
	/* a call cut short by the end of the nonce slice is not timed for the decision below */
	const bool full = count >= window;
	if (count > window)
		count = window;

	uint8_t header[80];
	memcpy(header, work->neb_header, 80);
	uint32_t hits[NEB_MAX_HITS + 1];
	uint32_t nhits = 0, evaluated = count;
	struct timeval c0, c1;
	gettimeofday(&c0, NULL);
	int rc = sparse ? neb2t_scan_run_sparse(sh->h, header, start, count, (const uint8_t *)work->target, hits, &nhits, &evaluated)
	                : neb2t_scan_run(sh->h, header, start, count, (const uint8_t *)work->target, hits, &nhits);
	if (rc != 0) {
		applog(LOG_ERR, "nebhash: scan failed on GPU %d (%d)", device_map[thr_id], rc);
		usleep(1000 * 1000);
		return -1;
	}
	if (sparse && count >= NEB_SPARSE_MIN / 4)
		sh->frac = (double)evaluated / count;
	if (sh->mode == 0) {
		gettimeofday(&c1, NULL);
		const double sec = (c1.tv_sec - c0.tv_sec) + 1e-6 * (c1.tv_usec - c0.tv_usec);
		if (!sh->sparse_ok)
			sh->mode = 1;
		else if (!full || sec <= 0)
			;   /* same call parity again */
		else if (sh->calls >= 2)
			(sparse ? sh->rate_sparse : sh->rate_table) = evaluated / sec;
		if (sh->mode == 0 && full && sec > 0 && ++sh->calls >= 4) {
			sh->mode = sh->rate_sparse > sh->rate_table ? 2 : 1;
			gpulog(LOG_INFO, thr_id, "nebhash slot %d: sparse scan %.2f MH/s (%.3f %% of nonces evaluated), table %.2f MH/s: using the %s scan",
				slot, sh->rate_sparse / 1e6, 100.0 * sh->frac, sh->rate_table / 1e6, sh->mode == 2 ? "sparse" : "table");
		}
	}

	if (opt_debug && !sparse) {
		const int nt = neb2t_scan_threads(sh->h);
		if (nt && nt != sh->logged_threads) {
			applog(LOG_DEBUG, "GPU #%d: nebhash slot %d launch shape %d threads per attempt", device_map[thr_id], slot, nt);
			sh->logged_threads = nt;
		}
	}

	/* the work done: on the sparse path only the evaluated attempts count, as for the pool */
	*hashes_done = evaluated;
	/* Leave the last scanned nonce: on unchanged work the miner loop adds 1 before the
	 * next call. start + count - 1 < max_nonce, no wrap (count >= 1). */
	work->data[19] = start + count - 1;

	std::shared_ptr<Model> m = find_model(work->neb_model_hash);
	int found = 0;
	for (uint32_t i = 0; i < nhits && i < NEB_MAX_HITS && found < MAX_NONCES; i++) {
		uint32_t nonce = hits[i];
		write_le32(header + 76, nonce);
		uint8_t ticket[32];
		if (!m || verify_ticket(*m, slot, header, ticket) != 0)
			continue;
		if (!le_le(ticket, (const uint8_t *)work->target))
			continue;
		work->nonces[found] = nonce;
		bn_set_target_ratio(work, (uint32_t *)ticket, found);
		found++;
	}
	work->valid_nonces = found;
	return found;
}

void nebhash_free(int thr_id)
{
	if (thr_id < 0 || thr_id >= MAX_GPUS)
		return;
	for (int s = 0; s < NEB_SCAN_SLOTS; s++) {
		if (g_scans[thr_id][s]) {
			neb2t_scan_close(g_scans[thr_id][s]->h);
			delete g_scans[thr_id][s];
			g_scans[thr_id][s] = NULL;
		}
	}
}
