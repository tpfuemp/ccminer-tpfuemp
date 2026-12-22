// SPDX-License-Identifier: GPL-3.0-or-later
/* Stratum V1 client of the secondary. Independent of opt_algo, pools[] and the global job;
 * failures are logged and retried and never affect the primary. */

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "miner.h"
#include "algos.h"
#include "core/dual/dual_internal.h"

extern bool opt_extranonce;
extern int opt_fail_pause;
extern bool opt_submit_stale;
extern CURL *stratum_socket_open(const char *url, curl_socket_t *sock, char *errbuf);

typedef std::vector<uint8_t> bytes;

struct dual_job {
	std::string id, ntime;
	bytes prevhash, coinb1, coinb2, version, nbits;
	std::vector<bytes> merkle;
	bytes xnonce1;                /* a change applies from the next job on */
	size_t xnonce2_size;
	double diff;
};

struct pending { uint32_t id; double diff; };

struct client {
	std::mutex m;                 /* everything below */
	dual_job job;
	bytes xnonce1;
	size_t xnonce2_size = 0;
	uint64_t xnonce2 = 0;
	uint64_t clean_gen = 0;       /* works older than this are stale */
	uint64_t session_gen = 0;     /* works older than this belong to another session */
	uint64_t last_gen = 0;
	double next_diff = 1.;
	uint32_t next_id = 10;
	std::deque<pending> sent;
	uint32_t accepted = 0, rejected = 0, stale = 0;
	double best = 0.;
	std::string user;

	std::mutex io;                /* the curl handle: a TLS session is not thread safe */
	CURL *curl = NULL;
	curl_socket_t sock = 0;

	std::atomic<uint64_t> gen{ 0 };
	std::atomic<bool> up{ false };
	std::string rx;
};
static client &C = *new client;   /* never destroyed, see dual.cpp */

uint64_t dual_job_gen(void) { return C.gen; }

// ---------------------------------------------------------------------------
// Socket

static bool wait_socket(curl_socket_t sock, bool write, int ms)
{
	fd_set set;
	struct timeval tv;
	tv.tv_sec = ms / 1000;
	tv.tv_usec = (ms % 1000) * 1000;
	FD_ZERO(&set);
	FD_SET(sock, &set);
	return select((int) sock + 1, write ? NULL : &set, write ? &set : NULL, NULL, &tv) > 0;
}

/* Bounded at about 2 s: an algo switch waits for the worker that sends shares. */
static bool send_json(json_t *j)
{
	char *s = json_dumps(j, JSON_PRESERVE_ORDER);
	json_decref(j);
	if (!s) return false;
	if (opt_protocol) applog(LOG_DEBUG, "dual > %s", s);
	std::string line = std::string(s) + "\n";
	free(s);

	std::lock_guard<std::mutex> l(C.io);
	size_t off = 0;
	for (int tries = 0; C.curl && off < line.size() && tries < 20; ) {
		size_t n = 0;
		const CURLcode rc = curl_easy_send(C.curl, line.data() + off, line.size() - off, &n);
		if (rc != CURLE_OK && rc != CURLE_AGAIN) return false;
		off += n;
		if (!n) { tries++; wait_socket(C.sock, true, 100); }
	}
	return off == line.size();
}

/* 1 = a line, 0 = nothing within a second, -1 = closed */
static int recv_line(std::string &line)
{
	for (int pass = 0; pass < 2; pass++) {
		const size_t nl = C.rx.find('\n');
		if (nl != std::string::npos) {
			line = C.rx.substr(0, nl);
			C.rx.erase(0, nl + 1);
			return 1;
		}
		if (C.rx.size() > (4u << 20)) return -1;
		/* read before select(): the TLS layer may already hold decrypted data */
		for (int sub = 0; sub < 2; sub++) {
			bool got = false;
			{
				std::lock_guard<std::mutex> l(C.io);
				for (;;) {
					char buf[4096];
					size_t n = 0;
					const CURLcode rc = curl_easy_recv(C.curl, buf, sizeof(buf), &n);
					if (rc == CURLE_AGAIN) break;
					if (rc != CURLE_OK || !n) return -1;
					C.rx.append(buf, n);
					got = true;
				}
			}
			if (got || !wait_socket(C.sock, false, 1000)) break;
		}
	}
	return 0;
}

static void drop_job()
{
	std::lock_guard<std::mutex> l(C.m);
	C.gen = 0;
	C.clean_gen = C.session_gen = ++C.last_gen;
	C.job = dual_job();
	C.sent.clear();
}

static void disconnect()
{
	C.up = false;
	drop_job();
	std::lock_guard<std::mutex> l(C.io);
	if (C.curl) curl_easy_cleanup(C.curl);
	C.curl = NULL;
	C.rx.clear();
}

// ---------------------------------------------------------------------------
// Protocol

static bool unhex(const char *s, bytes &out, size_t want = 0)
{
	const size_t n = s ? strlen(s) : 1;
	if (n & 1) return false;
	for (size_t i = 0; i < n; i++) if (!isxdigit((unsigned char) s[i])) return false;
	if (want && n != 2 * want) return false;
	out.assign(n / 2, 0);
	return !n || hex2bin(out.data(), s, n / 2);
}

static std::string hex(const uint8_t *p, size_t n)
{
	char *s = bin2hex(p, n);
	const std::string r = s ? s : "";
	free(s);
	return r;
}

static bool set_extranonce(const char *xn1, json_int_t size)
{
	bytes b;
	if (!unhex(xn1, b) || b.size() > 64 || size < 2 || size > 16) {
		applog(LOG_ERR, "dual: unsupported extranonce from the pool");
		return false;
	}
	std::lock_guard<std::mutex> l(C.m);
	C.xnonce1 = b;
	C.xnonce2_size = (size_t) size;
	C.xnonce2 = 0;
	return true;
}

static bool notify(json_t *p)
{
	dual_job j;
	const char *id = json_string_value(json_array_get(p, 0));
	const char *ntime = json_string_value(json_array_get(p, 7));
	json_t *arr = json_array_get(p, 4);
	bytes t;
	bool good = id && json_is_array(arr) && unhex(ntime, t, 4) &&
		unhex(json_string_value(json_array_get(p, 1)), j.prevhash, 32) &&
		unhex(json_string_value(json_array_get(p, 2)), j.coinb1) &&
		unhex(json_string_value(json_array_get(p, 3)), j.coinb2) &&
		unhex(json_string_value(json_array_get(p, 5)), j.version, 4) &&
		unhex(json_string_value(json_array_get(p, 6)), j.nbits, 4);
	for (size_t i = 0; good && i < json_array_size(arr); i++) {
		bytes b;
		good = unhex(json_string_value(json_array_get(arr, i)), b, 32);
		j.merkle.push_back(b);
	}
	if (!good) {
		applog(LOG_ERR, "dual: invalid job from the pool");
		return false;
	}
	j.id = id;
	j.ntime = ntime;
	const bool clean = json_is_true(json_array_get(p, 8));

	std::lock_guard<std::mutex> l(C.m);
	if (!C.xnonce2_size) return false;
	const bool first = !C.gen;
	j.diff = C.next_diff;
	j.xnonce1 = C.xnonce1;
	j.xnonce2_size = C.xnonce2_size;
	if (first || j.diff != C.job.diff)
		applog(LOG_BLUE, "dual: %s difficulty %g", first ? "first job," : "pool", j.diff);
	C.job = j;
	const uint64_t g = ++C.last_gen;
	if (clean) C.clean_gen = g;
	C.gen = g;
	return true;
}

static void share_answer(uint32_t id, bool ok, const char *reason)
{
	uint32_t acc, all;
	double diff = 0.;
	{
		std::lock_guard<std::mutex> l(C.m);
		size_t i = 0;
		while (i < C.sent.size() && C.sent[i].id != id) i++;
		if (i == C.sent.size()) return;
		diff = C.sent[i].diff;
		C.sent.erase(C.sent.begin() + i);
		ok ? C.accepted++ : C.rejected++;
		if (ok && diff > C.best) C.best = diff;
		acc = C.accepted;
		all = C.accepted + C.rejected;
	}
	char rate[32];
	format_hashrate(dual_total_hashrate(), rate);
	const char *flag = use_colors ? (ok ? CL_GRN "yes!" : CL_RED "booooo") : (ok ? "(yes!)" : "(booooo)");
	applog(LOG_NOTICE, "dual accepted: %u/%u (diff %.3f), %s %s", acc, all, diff, rate, flag);
	if (!ok) applog(LOG_WARNING, "dual reject reason: %s", reason ? reason : "none given");
}

/* false = the session cannot go on */
static bool handle(const std::string &line, const dual_config &cfg, bool &authorized)
{
	json_error_t e;
	if (opt_protocol) applog(LOG_DEBUG, "dual < %s", line.c_str());
	json_t *v = JSON_LOADS(line.c_str(), &e);
	if (!v) {
		applog(LOG_WARNING, "dual: unreadable line from the pool");
		return true;
	}
	bool ret = true;
	json_t *id = json_object_get(v, "id"), *res = json_object_get(v, "result");
	json_t *err = json_object_get(v, "error"), *p = json_object_get(v, "params");
	const char *method = json_string_value(json_object_get(v, "method"));

	if (method) {
		json_t *answer = NULL;
		if (!strcasecmp(method, "mining.notify")) notify(p);
		else if (!strcasecmp(method, "mining.set_difficulty")) {
			const double d = json_number_value(json_array_get(p, 0));
			std::lock_guard<std::mutex> l(C.m);
			if (d > 0.) C.next_diff = d;
		} else if (!strcasecmp(method, "mining.set_extranonce"))
			ret = set_extranonce(json_string_value(json_array_get(p, 0)),
			                     json_integer_value(json_array_get(p, 1)));
		else if (!strcasecmp(method, "client.reconnect")) {
			applog(LOG_NOTICE, "dual: the pool asked for a reconnection");
			ret = false;
		} else if (!strcasecmp(method, "client.show_message")) {
			const char *msg = json_string_value(json_array_get(p, 0));
			if (msg) applog(LOG_NOTICE, "dual: message from the pool: %s", msg);
			answer = json_true();
		} else if (!strcasecmp(method, "mining.ping")) answer = json_string("pong");
		else if (!strcasecmp(method, "client.get_version")) answer = json_string(USER_AGENT);
		else if (!strcasecmp(method, "client.get_algo")) answer = json_string(algo_names[cfg.algo]);
		else answer = json_false();
		if (answer && id && !json_is_null(id)) {
			json_t *o = json_object();
			json_object_set(o, "id", id);
			json_object_set_new(o, "result", answer);
			json_object_set_new(o, "error", json_null());
			send_json(o);
		} else if (answer) json_decref(answer);
	} else if (json_is_integer(id)) {
		const json_int_t n = json_integer_value(id);
		const char *why = json_string_value(json_array_get(err, 1));
		if (!why) why = json_string_value(json_object_get(err, "message"));
		if (n == 1) {
			ret = json_is_array(res) &&
				set_extranonce(json_string_value(json_array_get(res, 1)),
				               json_integer_value(json_array_get(res, 2)));
			if (!ret) applog(LOG_ERR, "dual: subscribe failed: %s", why ? why : "unexpected answer");
			else {
				ret = send_json(json_pack("{s:i,s:s,s:[s,s]}", "id", 2, "method", "mining.authorize",
				                          "params", cfg.user, cfg.pass));
			}
		} else if (n == 2) {
			ret = authorized = json_is_true(res);
			if (!ret) applog(LOG_ERR, "dual: login refused by the pool: %s", why ? why : "no reason given");
			else if (opt_extranonce)
				ret = send_json(json_pack("{s:i,s:s,s:[]}", "id", 3, "method",
				                          "mining.extranonce.subscribe", "params"));
		} else if (n >= 10) share_answer((uint32_t) n, json_is_true(res), why);
	}
	json_decref(v);
	return ret;
}

static void session(const dual_config &cfg, uint64_t gen)
{
	char errbuf[CURL_ERROR_SIZE] = { 0 };
	curl_socket_t sock = 0;
	applog(LOG_BLUE, "dual: connecting to %s", cfg.url);
	CURL *curl = stratum_socket_open(cfg.url, &sock, errbuf);
	if (!curl) {
		applog(LOG_ERR, "dual: connection failed: %s", errbuf);
		return;
	}
	{
		std::lock_guard<std::mutex> l(C.io);
		C.curl = curl;
		C.sock = sock;
	}
	{
		std::lock_guard<std::mutex> l(C.m);
		C.user = cfg.user;
		C.next_diff = 1.;
		C.xnonce2_size = 0;
	}
	bool authorized = false;
	const time_t t0 = time(NULL);
	time_t last = t0;
	if (send_json(json_pack("{s:i,s:s,s:[s]}", "id", 1, "method", "mining.subscribe",
	                        "params", opt_user_agent ? opt_user_agent : USER_AGENT))) {
		while (dual_wants_pool() && gen == dual_config_gen()) {
			std::string line;
			const int r = recv_line(line);
			if (r < 0) {
				applog(LOG_WARNING, "dual: pool connection lost");
				break;
			}
			if (r > 0) {
				last = time(NULL);
				if (!line.empty() && !handle(line, cfg, authorized)) break;
				C.up = authorized;
			} else if (time(NULL) - last > opt_timeout || (!authorized && time(NULL) - t0 > 30)) {
				applog(LOG_WARNING, "dual: pool timed out");
				break;
			}
		}
	}
	disconnect();
}

static void stratum_loop()
{
	dual_block_signals();
	uint64_t stats_gen = 0;
	while (!abort_flag) {
		const uint64_t gen = dual_config_gen();
		dual_config cfg;
		dual_config_get(&cfg);
		if (stats_gen != gen) {
			stats_gen = gen;
			std::lock_guard<std::mutex> l(C.m);
			C.accepted = C.rejected = C.stale = 0;
			C.best = 0.;
		}
		if (dual_wants_pool()) {
			session(cfg, gen);
			for (int i = 0; i < opt_fail_pause * 5 && !abort_flag && gen == dual_config_gen() && dual_wants_pool(); i++)
				std::this_thread::sleep_for(std::chrono::milliseconds(200));
		} else
			std::this_thread::sleep_for(std::chrono::milliseconds(200));
	}
}

void dual_stratum_start(void)
{
	static std::once_flag once;
	std::call_once(once, [] { std::thread(stratum_loop).detach(); });
}

// ---------------------------------------------------------------------------
// Work

bool dual_get_work(dual_work *w)
{
	std::lock_guard<std::mutex> l(C.m);
	if (!C.gen) return false;
	const dual_job &j = C.job;
	bytes xn2(j.xnonce2_size, 0);
	for (size_t i = 0; i < xn2.size() && i < 8; i++) xn2[i] = (uint8_t)(C.xnonce2 >> (8 * i));
	C.xnonce2++;

	bytes cb = j.coinb1;
	cb.insert(cb.end(), j.xnonce1.begin(), j.xnonce1.end());
	cb.insert(cb.end(), xn2.begin(), xn2.end());
	cb.insert(cb.end(), j.coinb2.begin(), j.coinb2.end());
	uint8_t root[64];
	sha256d(root, cb.data(), (int) cb.size());
	for (const bytes &b : j.merkle) {
		memcpy(root + 32, b.data(), 32);
		sha256d(root, root, 64);
	}

	w->data[0] = le32dec(j.version.data());
	for (int i = 0; i < 8; i++) w->data[1 + i] = le32dec(&j.prevhash[4 * i]);
	for (int i = 0; i < 8; i++) w->data[9 + i] = be32dec(root + 4 * i);
	uint8_t t[4];
	hex2bin(t, j.ntime.c_str(), 4);
	w->data[17] = le32dec(t);
	w->data[18] = le32dec(j.nbits.data());
	w->data[19] = 0;
	diff_to_target(w->target, j.diff);
	w->job_id = j.id;
	w->ntime = j.ntime;
	w->xnonce2 = hex(xn2.data(), xn2.size());
	w->gen = C.gen;
	return true;
}

void dual_submit(const dual_work &w, uint32_t nonce, double sharediff)
{
	uint8_t n[4];
	le32enc(n, nonce);
	const std::string ns = hex(n, 4);
	json_t *j;
	{
		std::lock_guard<std::mutex> l(C.m);
		if (!C.gen || w.gen < C.session_gen || (w.gen < C.clean_gen && !opt_submit_stale)) {
			C.stale++;
			if (opt_debug) applog(LOG_DEBUG, "dual: stale share dropped (job %s replaced)", w.job_id.c_str());
			return;
		}
		const uint32_t id = C.next_id++;
		C.sent.push_back({ id, sharediff });
		if (C.sent.size() > 256) C.sent.pop_front();
		j = json_pack("{s:s,s:[s,s,s,s,s],s:i}", "method", "mining.submit", "params", C.user.c_str(),
		              w.job_id.c_str(), w.xnonce2.c_str(), w.ntime.c_str(), ns.c_str(), "id", (int) id);
	}
	if (!send_json(j)) applog(LOG_ERR, "dual: share could not be sent");
}

void dual_stratum_status(dual_status *s)
{
	std::lock_guard<std::mutex> l(C.m);
	s->connected = C.up;
	s->accepted = C.accepted;
	s->rejected = C.rejected;
	s->stale = C.stale;
	s->best_share = C.best;
	s->pool_difficulty = C.gen ? C.job.diff : 0.;
}
