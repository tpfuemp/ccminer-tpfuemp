// SPDX-License-Identifier: GPL-3.0-or-later
/* Dual mining: capability tables, attach/detach, worker threads. See core/dual/README.md. */

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <stdio.h>
#include <string.h>
#ifndef WIN32
#include <signal.h>
#endif

#include <cuda_runtime.h>

#include "miner.h"
#include "algos.h"
#include "core/api/api_control.h"
#include "core/dual/dual_internal.h"
#include "core/dual/dual_primary.h"

// ---------------------------------------------------------------------------
// Capability tables.

extern int opt_maxlograte;
bool opt_dual_force = false;

extern void sha3t_dual_set_job(cudaStream_t s, const uint32_t *data);
extern void sha3t_dual_launch(cudaStream_t s, uint32_t start, uint32_t n, uint32_t *d_res, uint64_t target);
extern void sha512256d_dual_set_job(cudaStream_t s, const uint32_t *data);
extern void sha512256d_dual_launch(cudaStream_t s, uint32_t start, uint32_t n, uint32_t *d_res, uint64_t target);
extern "C" void sha512256d_hash(void *output, const void *input);

static const dual_secondary secondaries[] = {
	{ ALGO_SHA512256D, sha512256d_dual_set_job, sha512256d_dual_launch, sha512256d_hash },
	{ ALGO_SHA3T,      sha3t_dual_set_job,      sha3t_dual_launch,      sha3t256_hash },
};

/* Per GPU generation. All `streams` launches (`blocks_per_sm` in total) must be resident. */
struct dual_primary {
	int algo;
	int sm_min, sm_max;        /* device_sm[]: 610 = sm_61 */
	int streams, blocks_per_sm;
	const char *gpus;
	bool qualified;            /* false: only with --dual-force */
};

static const dual_primary primaries[] = {
	{ ALGO_VERTHASH, 600, 619, 4, 6, "Pascal", true },
	{ ALGO_VERTHASH, 800, 899, 7, 7, "Ampere", false },
};

static const dual_primary *find_primary(int algo, int dev_id)
{
	for (const dual_primary &p : primaries)
		if (p.algo == algo && device_sm[dev_id] >= p.sm_min && device_sm[dev_id] <= p.sm_max &&
		    (p.qualified || opt_dual_force))
			return &p;
	return NULL;
}

const dual_secondary *dual_find_secondary(int algo)
{
	for (const dual_secondary &s : secondaries)
		if (s.algo == algo) return &s;
	return NULL;
}

const char *dual_role(int algo)
{
	if (dual_find_secondary(algo)) return "secondary";
	for (const dual_primary &p : primaries)
		if (p.algo == algo) return "primary";
	return NULL;
}

bool dual_primary_allowed(int algo, char *err, size_t errlen)
{
	const char *gpus = NULL;
	for (const dual_primary &p : primaries)
		if (p.algo == algo && p.qualified) gpus = p.gpus;
	const char *name = algo >= 0 && algo < ALGO_COUNT ? algo_names[algo] : "?";
	if (!gpus) {
		snprintf(err, errlen, "%s cannot be mined together with a second algo", name);
		return false;
	}
	for (int i = 0; i < opt_n_threads; i++)
		if (find_primary(algo, device_map[i])) return true;
	snprintf(err, errlen, "dual mining with %s needs a %s GPU", name, gpus);
	return false;
}

// ---------------------------------------------------------------------------
// State. Never destroyed: detached threads may still use it during exit().

typedef std::chrono::steady_clock Clock;

static double now_s()
{
	return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct dual_gpu {
	std::mutex m;
	std::condition_variable cv;
	bool thread_started = false;
	const dual_primary *attached = NULL; /* set by the primary's thread */
	const dual_primary *attached_once = NULL;
	bool held = false;                   /* the worker holds device resources */
	bool want = false, running = false;  /* the worker wants to launch / may launch */
	bool solo = false;                   /* a normal, device-synchronizing batch runs */
	std::atomic<bool> is_attached{ false };
	std::atomic<double> rate{ 0. };
	std::string error;                   /* why this GPU gave up on the current config */
	cudaStream_t streams[DUAL_MAX_STREAMS] = { 0 };
};

struct dual_state {
	std::mutex m;
	dual_config cfg;
	std::atomic<uint64_t> gen{ 1 };
	std::atomic<bool> on{ false }, quit{ false };
	std::atomic<double> last_attached{ -1e9 };
	std::atomic<uint32_t> hw_errors{ 0 };
	dual_gpu gpu[MAX_GPUS];
	dual_state() { memset(&cfg, 0, sizeof(cfg)); cfg.algo = -1; cfg.intensity = DUAL_DEFAULT_INTENSITY; }
};
static dual_state &D = *new dual_state;

static bool stopping() { return abort_flag || D.quit; }

uint64_t dual_config_gen(void) { return D.gen; }
bool dual_configured(void) { return D.on; }

void dual_config_get(dual_config *c)
{
	std::lock_guard<std::mutex> l(D.m);
	*c = D.cfg;
}

bool dual_config_check(const dual_config *c, char *err, size_t errlen)
{
	if (!dual_find_secondary(c->algo)) {
		std::string names;
		for (const dual_secondary &s : secondaries)
			names += std::string(names.empty() ? "" : ", ") + algo_names[s.algo];
		snprintf(err, errlen, "the second algo must be one of: %s", names.c_str());
		return false;
	}
	if (c->intensity < 1 || c->intensity > 100) {
		snprintf(err, errlen, "dual intensity must be 1..100");
		return false;
	}
	if (opt_benchmark) return true;
	if (strncasecmp(c->url, "stratum+tcp://", 14) && strncasecmp(c->url, "stratum+ssl://", 14) &&
	    strncasecmp(c->url, "stratum+tcps://", 15)) {
		snprintf(err, errlen, "the second algo needs a stratum+tcp:// or stratum+ssl:// pool");
		return false;
	}
	if (!c->user[0]) {
		snprintf(err, errlen, "the second algo needs a pool user");
		return false;
	}
	return true;
}

void dual_configure(const dual_config *c)
{
	{
		std::lock_guard<std::mutex> l(D.m);
		D.cfg = *c;
		D.on = c->algo >= 0;
		D.hw_errors = 0;
		D.gen++;
	}
	for (int i = 0; i < opt_n_threads; i++) {
		std::lock_guard<std::mutex> l(D.gpu[i].m);
		D.gpu[i].error.clear();
		D.gpu[i].cv.notify_all();
	}
	if (c->algo < 0) {
		applog(LOG_NOTICE, "dual: second algo off");
		return;
	}
	applog(LOG_NOTICE, "dual: second algo %s, intensity %d%%", algo_names[c->algo], c->intensity);
	char why[128];
	if (opt_algo != ALGO_AUTO && !dual_primary_allowed(opt_algo, why, sizeof(why)))
		applog(LOG_WARNING, "dual: suspended, %s", why);
	if (!opt_benchmark) dual_stratum_start();
}

bool dual_wants_pool(void)
{
	if (!D.on || stopping() || api_ctl_hold_connection()) return false;
	for (int i = 0; i < opt_n_threads; i++)
		if (D.gpu[i].is_attached) {
			D.last_attached = now_s();
			return true;
		}
	/* keep the session across a pause or a switch and back */
	return now_s() - D.last_attached < 60.;
}

// ---------------------------------------------------------------------------
// The secondary's worker.

/* Two-nonce result slot of one launch. */
struct chunk {
	std::shared_ptr<dual_work> w;
	uint32_t start, n;
};
struct range { std::shared_ptr<dual_work> w; uint32_t start, n; };

enum { DEPTH = 3, CHUNK = 1 << 22 };

struct worker {
	const int thr_id;
	dual_gpu &g;
	const dual_secondary *algo;
	dual_config cfg;
	uint64_t cfg_gen;
	cudaStream_t s = NULL;
	uint32_t *dev = NULL, *host = NULL;
	cudaEvent_t ev[DEPTH] = { 0 };
	chunk slot[DEPTH];
	std::shared_ptr<dual_work> uploaded;
	cudaError_t err = cudaSuccess;

	worker(int id) : thr_id(id), g(D.gpu[id]) {}

	bool ok(cudaError_t e) { if (e != cudaSuccess && err == cudaSuccess) err = e; return err == cudaSuccess; }

	bool leave() { return stopping() || !g.is_attached || cfg_gen != D.gen; }

	bool open()
	{
		int least = 0, greatest = 0;
		cudaGetLastError();
		ok(cudaDeviceGetStreamPriorityRange(&least, &greatest));
		/* non-blocking: the primary's default-stream work must not wait for it */
		ok(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, least));
		ok(cudaMalloc(&dev, DEPTH * 2 * sizeof(uint32_t)));
		ok(cudaMallocHost(&host, DEPTH * 2 * sizeof(uint32_t)));
		for (cudaEvent_t &e : ev)
			ok(cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming));
		return err == cudaSuccess;
	}

	void close()
	{
		if (s) { cudaStreamSynchronize(s); cudaStreamDestroy(s); }
		for (cudaEvent_t &e : ev) if (e) cudaEventDestroy(e);
		if (dev) cudaFree(dev);
		if (host) cudaFreeHost(host);
		cudaGetLastError();
	}

	void launch(int i, const std::shared_ptr<dual_work> &w, uint32_t start, uint32_t n)
	{
		if (uploaded != w) {
			algo->set_job(s, w->data);     /* ordered behind the launches of the old job */
			uploaded = w;
		}
		slot[i].w = w; slot[i].start = start; slot[i].n = n;
		ok(cudaMemsetAsync(dev + 2 * i, 0xff, 8, s));
		algo->launch(s, start, n, dev + 2 * i, *(uint64_t *) &w->target[6]);
		ok(cudaMemcpyAsync(host + 2 * i, dev + 2 * i, 8, cudaMemcpyDeviceToHost, s));
		ok(cudaEventRecord(ev[i], s));
		ok(cudaGetLastError());
	}

	void cpu_hash(const dual_work &w, uint32_t nonce, uint32_t *vhash)
	{
		uint32_t _ALIGN(64) endian[20];
		for (int k = 0; k < 19; k++) be32enc(&endian[k], w.data[k]);
		be32enc(&endian[19], nonce);
		algo->hash(vhash, endian);
	}

	/* fulltest() without its debug output for every miss */
	static bool meets(const uint32_t *hash, const uint32_t *target)
	{
		for (int i = 7; i >= 0; i--)
			if (hash[i] != target[i]) return hash[i] < target[i];
		return true;
	}

	/* The kernel's two lowest finds against the CPU's, over a range with a partial block. */
	bool selftest()
	{
		std::shared_ptr<dual_work> w = std::make_shared<dual_work>();
		const uint32_t n = 4096 + 37;
		for (int pass = 0; pass < 2; pass++) {
			for (int k = 0; k < 20; k++) w->data[k] = 0x9E3779B9u * (k + 1 + 32 * pass);
			memset(w->target, 0xff, sizeof(w->target));
			w->target[7] = 0x007fffffu;
			const uint32_t start = 0xfffffff0u - 2 * n * (1 + pass);
			uint32_t want[2] = { UINT32_MAX, UINT32_MAX }, found = 0;
			for (uint32_t i = 0; i < n && found < 2; i++) {
				uint32_t _ALIGN(64) vhash[8];
				cpu_hash(*w, start + i, vhash);
				if (meets(vhash, w->target)) want[found++] = start + i;
			}
			uploaded.reset();
			launch(0, w, start, n);
			if (!ok(cudaEventSynchronize(ev[0]))) return false;
			if (found < 2 || host[0] != want[0] || host[1] != want[1]) return false;
		}
		uploaded.reset();
		return true;
	}

	/* Returns the range left to rescan (n = 0: none) when both result slots are used. */
	range collect(int i)
	{
		range rest = { NULL, 0, 0 };
		const chunk c = slot[i];
		uint32_t r[2] = { host[2 * i], host[2 * i + 1] };
		slot[i].w.reset();
		for (int k = 0; k < 2; k++) {
			if (r[k] == UINT32_MAX || (k && r[1] == r[0])) continue;
			uint32_t _ALIGN(64) vhash[8];
			cpu_hash(*c.w, r[k], vhash);
			if (fulltest(vhash, c.w->target)) {
				if (!opt_benchmark) dual_submit(*c.w, r[k], target_to_diff(vhash));
			} else if (vhash[7] > c.w->target[7]) {
				D.hw_errors++;
				gpulog(LOG_WARNING, thr_id, "dual: %s result for %08x does not validate on CPU!",
				       algo_names[algo->algo], r[k]);
			}
		}
		if (r[1] != UINT32_MAX && r[1] != r[0]) {
			const uint32_t next = r[1] - c.start + 1;
			if (next < c.n) { rest.w = c.w; rest.start = r[1] + 1; rest.n = c.n - next; }
		}
		return rest;
	}

	std::shared_ptr<dual_work> new_work()
	{
		std::shared_ptr<dual_work> w = std::make_shared<dual_work>();
		if (opt_benchmark) {
			static std::atomic<uint32_t> n{ 0 };
			for (int k = 0; k < 20; k++) w->data[k] = 0x01234567u * (k + 1);
			w->data[0] = ++n;
			memset(w->target, 0xff, sizeof(w->target));
			w->target[7] = 0x000000ff;
			w->gen = 1;
			return w;
		}
		return dual_get_work(w.get()) ? w : NULL;
	}

	static uint64_t job_gen() { return opt_benchmark ? 1 : dual_job_gen(); }

	/* Waits for a running solo batch: those synchronize the whole device. */
	bool gate_open()
	{
		std::unique_lock<std::mutex> l(g.m);
		g.want = true;
		while (g.solo && !leave())
			g.cv.wait_for(l, std::chrono::milliseconds(100));
		g.want = false;
		return g.running = !leave();
	}

	void gate_close()
	{
		std::lock_guard<std::mutex> l(g.m);
		g.running = g.want = false;
		g.rate = 0.;
	}

	/* Until there is no job or it must leave. */
	void mine()
	{
		std::shared_ptr<dual_work> w = new_work();
		if (!w || !gate_open()) return;

		std::deque<range> rescan;
		uint64_t cursor = 0;
		/* below 100 %: one launch at a time, then a pause */
		const int depth = cfg.intensity < 100 ? 1 : DEPTH;
		int head = 0, inflight = 0;
		double t_rate = now_s(), t_log = t_rate, t_launch = t_rate;
		uint64_t hashes = 0;

		while (err == cudaSuccess) {
			const uint64_t gen = job_gen();
			bool more = !leave() && gen;
			if (more && (w->gen != gen || cursor >= (1ull << 32))) {
				std::shared_ptr<dual_work> next = new_work();
				if (next) { w = next; cursor = 0; rescan.clear(); }
				else more = false;
			}
			while (more && inflight < depth && err == cudaSuccess) {
				const int i = (head + inflight++) % depth;
				t_launch = now_s();
				if (!rescan.empty()) {
					const range r = rescan.front(); rescan.pop_front();
					launch(i, r.w, r.start, r.n);
				} else {
					if (cursor >= (1ull << 32)) { inflight--; break; }
					launch(i, w, (uint32_t) cursor, CHUNK);
					cursor += CHUNK;
				}
			}
			if (!inflight) {
				if (!more) break;
				continue;
			}
			if (!ok(cudaEventSynchronize(ev[head]))) break;
			const uint32_t n = slot[head].n;
			const range rest = collect(head);
			/* a rescanned tail was counted with its first launch */
			hashes += n - rest.n;
			if (rest.n && rest.w == w) rescan.push_back(rest);
			head = (head + 1) % depth; inflight--;

			const double t = now_s();
			if (t - t_rate >= 3.) {
				const double r = hashes / (t - t_rate), old = g.rate;
				g.rate = old > 0. ? 0.6 * old + 0.4 * r : r;
				t_rate = t; hashes = 0;
				if (!opt_quiet && t - t_log >= max(10, opt_maxlograte)) {
					char rate[32];
					format_hashrate(g.rate, rate);
					gpulog(LOG_INFO, thr_id, "dual %s, %s", algo_names[algo->algo], rate);
					t_log = t;
				}
			}
			if (cfg.intensity < 100) {
				const double pause = (t - t_launch) * (100 - cfg.intensity) / cfg.intensity;
				std::this_thread::sleep_for(std::chrono::duration<double>(pause < 1. ? pause : 1.));
			}
		}
		cudaStreamSynchronize(s);
		for (chunk &c : slot) c.w.reset();
		gate_close();
	}

	void run()
	{
		dual_config_get(&cfg);
		algo = dual_find_secondary(cfg.algo);
		if (!algo) return;
		std::string why;
		if (!open()) why = "could not allocate device resources";
		else if (!selftest()) why = err == cudaSuccess ? "GPU self-test failed" : "GPU self-test could not run";
		else {
			gpulog(LOG_INFO, thr_id, "dual: %s ready, self-test OK", algo_names[algo->algo]);
			while (!leave() && err == cudaSuccess) {
				mine();
				if (leave() || err != cudaSuccess) break;
				std::unique_lock<std::mutex> l(g.m);
				g.cv.wait_for(l, std::chrono::milliseconds(100));
			}
			if (err != cudaSuccess) why = "CUDA error";
		}
		if (!why.empty() && !stopping()) {
			if (err != cudaSuccess) why += std::string(": ") + cudaGetErrorString(err);
			gpulog(LOG_ERR, thr_id, "dual: %s stopped, %s", algo_names[algo->algo], why.c_str());
			std::lock_guard<std::mutex> l(g.m);
			if (cfg_gen == D.gen) g.error = why;
		}
		gate_close();
		close();
	}
};

/* The exit handler waits for these threads, so it must not run on one of them. */
void dual_block_signals(void)
{
#ifndef WIN32
	sigset_t all;
	sigfillset(&all);
	pthread_sigmask(SIG_BLOCK, &all, NULL);
#endif
}

static void worker_thread(int thr_id)
{
	dual_block_signals();
	dual_gpu &g = D.gpu[thr_id];
	cudaSetDevice(device_map[thr_id]);
	while (!stopping()) {
		uint64_t gen;
		{
			std::unique_lock<std::mutex> l(g.m);
			while (!stopping() && !(g.attached && D.on && g.error.empty()))
				g.cv.wait_for(l, std::chrono::milliseconds(500));
			if (stopping()) break;
			g.held = true;
			gen = D.gen;
		}
		{
			worker w(thr_id);
			w.cfg_gen = gen;
			w.run();
		}
		std::lock_guard<std::mutex> l(g.m);
		g.held = false;
		g.cv.notify_all();
	}
}

// ---------------------------------------------------------------------------
// The primary's side, on its miner thread.

void dual_attach(int thr_id)
{
	dual_gpu &g = D.gpu[thr_id];
	if (g.is_attached || !D.on || stopping() || gpu_threads > 1 || bench_algo >= 0) return;
	const int dev_id = device_map[thr_id];
	const dual_primary *p = find_primary(opt_algo, dev_id);
	if (!p) return;

	int least = 0, greatest = 0;
	cudaError_t e = cudaDeviceGetStreamPriorityRange(&least, &greatest);
	for (int i = 0; i < p->streams && e == cudaSuccess; i++)
		e = cudaStreamCreateWithPriority(&g.streams[i], cudaStreamNonBlocking, greatest);

	std::lock_guard<std::mutex> l(g.m);
	if (e != cudaSuccess) {
		for (cudaStream_t &s : g.streams) if (s) { cudaStreamDestroy(s); s = NULL; }
		cudaGetLastError();
		if (g.error.empty())
			gpulog(LOG_ERR, thr_id, "dual: cannot create streams: %s", cudaGetErrorString(e));
		g.error = "cannot create streams";
		return;
	}
	if (!p->qualified && g.attached_once != p)
		gpulog(LOG_WARNING, thr_id, "dual: forced, %s loses more than 3%% of its rate on this GPU", algo_names[p->algo]);
	g.attached_once = p;
	g.solo = false;
	g.attached = p;
	g.is_attached = true;
	if (!g.thread_started) {
		g.thread_started = true;
		std::thread(worker_thread, thr_id).detach();
	}
	g.cv.notify_all();
}

bool dual_batch_begin(int thr_id, dual_split *split)
{
	dual_gpu &g = D.gpu[thr_id];
	if (!g.is_attached) return false;
	std::lock_guard<std::mutex> l(g.m);
	if (!g.running && !g.want) {
		g.solo = true;
		return false;
	}
	split->nstreams = g.attached->streams;
	split->blocks = (uint32_t)(g.attached->blocks_per_sm * device_mpcount[device_map[thr_id]] / g.attached->streams);
	memcpy(split->stream, g.streams, sizeof(split->stream));
	return true;
}

void dual_batch_end(int thr_id)
{
	dual_gpu &g = D.gpu[thr_id];
	if (!g.is_attached) return;
	std::lock_guard<std::mutex> l(g.m);
	if (g.solo) {
		g.solo = false;
		g.cv.notify_all();
	}
}

void dual_detach(int thr_id)
{
	dual_gpu &g = D.gpu[thr_id];
	if (!g.is_attached) return;
	std::unique_lock<std::mutex> l(g.m);
	g.is_attached = false;
	g.attached = NULL;
	g.solo = false;
	g.cv.notify_all();
	while (g.held && !stopping())
		g.cv.wait_for(l, std::chrono::milliseconds(100));
	if (stopping()) return;             /* dual_shutdown() waits, the reset frees */
	for (cudaStream_t &s : g.streams) if (s) { cudaStreamDestroy(s); s = NULL; }
	cudaGetLastError();
}

void dual_shutdown(void)
{
	D.quit = true;
	for (int i = 0; i < MAX_GPUS; i++) D.gpu[i].cv.notify_all();
	for (int waited = 0; waited < 3000; waited += 20) {
		bool held = false;
		for (int i = 0; i < MAX_GPUS; i++) {
			/* try: this can run in a signal handler on top of a lock holder */
			std::unique_lock<std::mutex> l(D.gpu[i].m, std::try_to_lock);
			held |= !l.owns_lock() || D.gpu[i].held;
		}
		if (!held) return;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
}

// ---------------------------------------------------------------------------

double dual_gpu_hashrate(int thr_id) { return D.gpu[thr_id].rate; }

double dual_total_hashrate(void)
{
	double sum = 0.;
	for (int i = 0; i < opt_n_threads; i++) sum += D.gpu[i].rate;
	return sum;
}

void dual_get_status(dual_status *s)
{
	memset(s, 0, sizeof(*s));
	dual_config c;
	dual_config_get(&c);
	s->configured = c.algo >= 0;
	if (!s->configured) return;
	s->algo = algo_names[c.algo];
	s->intensity = c.intensity;
	snprintf(s->url, sizeof(s->url), "%s", c.url);
	s->hashrate_hs = dual_total_hashrate();
	s->hw_errors = D.hw_errors;
	dual_stratum_status(s);

	bool attached = false, running = false;
	std::string error;
	for (int i = 0; i < opt_n_threads; i++) {
		std::lock_guard<std::mutex> l(D.gpu[i].m);
		attached |= D.gpu[i].attached != NULL;
		running |= D.gpu[i].running;
		if (error.empty()) error = D.gpu[i].error;
	}
	char why[128] = { 0 };
	const ctl_state_t st = api_ctl_get_state();
	if (running) s->state = "running";
	else if (!dual_primary_allowed(opt_algo, why, sizeof(why))) s->state = "suspended";
	else if (gpu_threads > 1) {
		s->state = "suspended";
		snprintf(why, sizeof(why), "more than one miner thread per GPU");
	} else if (!error.empty()) {
		s->state = "suspended";
		snprintf(why, sizeof(why), "%s", error.c_str());
	} else {
		s->state = "waiting";
		snprintf(why, sizeof(why), "%s", st == CTL_PAUSED || st == CTL_STOPPED ? "mining is paused" :
		         !attached ? "the first algo is starting" :
		         !opt_benchmark && !s->connected ? "second pool not connected" :
		         !opt_benchmark && !dual_job_gen() ? "no job from the second pool" : "starting");
	}
	snprintf(s->reason, sizeof(s->reason), "%s", why);
}
