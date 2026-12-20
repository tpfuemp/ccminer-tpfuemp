# Nebhash (NEB, `neb-pool/1`) - `-a nebhash` / `-a neb`

Integer-only proof of work used by NEB. One attempt derives a key from an
80-byte header with BLAKE3, draws 16 samples from a fixed dataset with ChaCha8,
sums the training gradients of a convolutional model on those samples, clips
the sum, hashes it into a digest and then, with the key, into a 256-bit
little-endian ticket that is compared with the pool's share target. No floating
point, no DAG and no epoch regeneration.

`-a neb` is an alias for `-a nebhash`. Both plaintext `stratum+tcp://` and TLS
`stratum+ssl://` / `stratum+tcps://` are supported for `neb-pool/1` pools, and
`stratum+neb://` / `stratum+nebs://` for pools that serve the node's binary work
protocol (see below).

## NEB 1.1.0

Mainnet jobs starting at block **30420** name both Kepler and TESS under
`slots` and `weights_hashes`. The miner uses the same dataset file, evaluates
each model with its own ChaCha8 block, and hashes the ordered digests and
attempt key into a combined ticket. GPU hits are rechecked on the CPU before
submission. Earlier jobs still use the single-model scan.

The combined path has a table scan (both models walked per attempt) and a
sparse scan. A model's digest is precomputed for every set of up to two active
draws (pair digests), and for the sparser model of the pair also up to three
(triple digests, when they fit in 1 GiB). When one model's draws are covered,
only the other model is walked; when both are, no walk is needed. A cost model
picks how many active draws a walk may take; when no walks are needed, a
warp-compacted kernel evaluates only the attempts whose first model passes. As
for one model, the miner times both scans on the first calls for each model
pair and keeps the faster; the hash rate counts evaluated combined attempts.

## Dataset

The dataset is consensus-pinned. Download `neb-datasets.bin` from the NEB
release page and pass it with `--neb-dataset=PATH` (default: `neb-datasets.bin`
in the working directory). The official file is 16,087,037 bytes:

```text
SHA256  57e22a4b8aacecb2ebae62f76307ddccb04198ed5c4ba15c1dee90ca7a7c2174
BLAKE3  790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72
```

The miner computes the BLAKE3 digest of the whole file at startup and compares
it with the `dataset_hash` sent in `mining.subscribe`. A mismatch aborts mining
with `Nebhash: pool dataset hash does not match the local file`. The file is a
user asset and is not part of this repository. It holds two model slots, both
of architecture KEP1 (784 inputs, 26,000 weights; 13,404 and 7,089 samples).

## Layout

| File | Role |
| :-- | :-- |
| `nebhash.cpp` / `nebhash.h` | ccminer bridge: dataset load, header build, scan selection, self-test, host re-verify and submit. |
| `nebhash2.c` / `nebhash2.h` | Portable C reference for nebhash v2 (KEP1/RET2): model init, sample gradient, share evaluation, ticket, model step and state hashes. |
| `nebhash2_table_cuda.cu` / `.h` | CUDA scans: the table scan and the sparse scan (below). |
| `shares.c` / `shares.h` | Portable reference for the v1 training-share PoW and the shared constants (`NEB_NB=16`, `NEB_CLIP=256`, ...). |
| `chacha8.c` | Portable ChaCha8 used by both references. BLAKE3 is the tree's shared `cuda/blake3_device.cuh`. |
| `LICENSE.NEB` | Apache-2.0 licence of the vendored reference code. |

## How the GPU scans

For each model the host evaluates every sample once with the C reference and
uploads one row per sample: the convolution gradients (int8, int16 or int32,
the narrowest width that holds the layer) and, per linear layer, the error and
input factors whose outer product is the gradient.

**Table scan.** One thread block per attempt gathers the rows of its 16
samples, sums, clips and hashes. Samples whose output channel or linear output
is inactive are skipped, since they add exact zeros. On Pascal the launch shape
(128 or 32 threads per attempt) is timed per model.

**Sparse scan.** A sample whose gradient is all zero adds only a constant to
the digest, and on trained models most samples are like that. An attempt with
no active draw therefore has one fixed digest, and an attempt with exactly one
active draw has the digest of that sample alone; both are precomputed with the
table. Every evaluated attempt has the same chance to be a share (the ticket is
a BLAKE3 of digest and key), so the sparse scan derives the key and the 16
draws of every nonce and fully evaluates only the attempts with at most one
active draw. The reported hash rate counts evaluated attempts only, which is
what the pool sees.

After each model change the miner times both scans on its first calls and keeps
the faster one; the sparse scan is used only after it has passed the self-test.
An untrained model (for example the `--benchmark` model) has few all-zero
samples and stays on the table scan.

The scan window adapts to the share target so that a call expects about 1/8
share, and a scan never crosses `max_nonce`, the end of the thread's nonce
slice (GPUs share one header).

## Stratum (`neb-pool/1`)

| Message | Shape |
| :-- | :-- |
| `mining.subscribe` | `["<user agent>", "neb-pool/1"]` -> object with `session`, `extranonce1`, `extranonce2_size`, `chain_id`, `dataset_hash`. |
| `mining.set_target` | `["<32-byte LE hex>"]` - the share threshold. |
| `mining.set_model` | `[slot, "<weights_hash hex>", "<packed weights hex>"]`. |
| `mining.notify` | One job object: `job_id`, `version`, `parent`, `time_start`, `bits`, `target`, `share_target`, `coinbase_prefix/suffix`, `branch`, `tx_count`, `shares_root`, `height`, `expiry`, and either `slot` / `weights_hash` or `slots` / `weights_hashes` in combined jobs. |
| `mining.submit` | `[login, job_id, extranonce2_hex, ntime(number), nonce(number)]`. |
| `mining.block` | Optional pool extension, sent only after the node accepted a candidate. Params are either `["<job_id>", "<nonce>"]` or an object with `job_id`, `extranonce2`, `ntime`, `nonce`, `blockhash`, `height`. ccminer then logs `yay!!! ... solved: N`. |

The notify target fields describe chain/block state; the value that gates shares
is `mining.set_target`. Target-to-difficulty uses yiimp's
`2^256 / (target + 1)`. The `sd=` password option is interpreted by the pool
(yiimp scale `sd * 1e10`); the miner never parses it.

## Correctness

- Every GPU hit is recomputed on the host with `neb2_share_eval()` before a
  `mining.submit`; a kernel bug can only cause a local miss, never a bad share.
- Every model a mining thread uploads is self-tested before use. Table scan:
  the C reference tickets of 32 nonces of a fixed header, then the GPU hit set
  at a bound equal to the second-lowest ticket (exactly the two lowest nonces)
  and at that ticket minus one (exactly the lowest), for every launch shape.
  Sparse scan: the tickets of the first 32 attempts it evaluates are compared
  with the C reference, then the same two hit-set checks. A mismatch stops the
  miner; a CUDA resource failure only warns.
- Every model pair of a combined job is self-tested the same way: CPU combined
  tickets against the GPU hit sets of the table scan, and for the sparse scan
  exact tickets per class (no walk, pair digest, walk on either model), skipped
  nonces and the evaluated count for every launch-shape pair, then the same
  checks on the no-walk kernel including keys that use a triple digest.
- `NEBHASH_SELFTEST_FAULT=1`..`10` breaks one of these checks on purpose and
  must stop the miner (testing only).
- `NEB_NEGATIVE_CONTROL_TABLE_CLIP` builds a kernel that clips one below
  `NEB_CLIP`, for checking that a differential test detects a wrong gradient.

## Work protocol (`stratum+neb://`)

Some pools (AriaPool) serve the NEB node's own work service instead of JSON
stratum: binary frames `LE32(length) || type || payload` (NEB `spec/node.md`
section 7.1, `spec/combined-ticket.md` section 6). `stratum+neb://` selects it
over TCP and `stratum+nebs://` over TLS.

| Frame | Direction | Use |
| :-- | :-- | :-- |
| Hello (1) | miner -> pool | `version 1`, name `<neb-address>.<worker>`; sent instead of authorize. |
| Model (7) | pool -> miner | dataset index, weights hash, packed weights; one per slot. |
| Job (2) | pool -> miner | the job fields of `mining.notify`, plus the extranonce size. |
| Share (6) | miner -> pool | `job id, nonce` of a share. No answer. |
| Submit (4) | miner -> pool | `job id, extranonce, time, nonce` of a block solution. |
| Result (5) | pool -> miner | the answer to a Submit. |

The miner translates each received frame into the matching `neb-pool/1`
message, so jobs, models and scans are the same as over JSON stratum. A job
uses the Model frames received since the job before it; a job without any
keeps the previous models (the pool sends models only when they change). The
job's `share_target` is the pool's share threshold. A share is valid only on
the job's reference header (extranonce all zero, time `time_start`), so the
miner keeps the extranonce at zero for each job and every job brings a new
`time_start`. Because the protocol does not answer shares, the log shows
`share N sent` instead of `accepted`; the pool's own statistics show what was
credited. A thread has only its slice of the 2^32 nonces per header, so the
sparse scan walks more attempts there to make the slice last a header's life,
and its rate is lower than on a `neb-pool/1` pool.

## Usage

```bash
ccminer -a nebhash \
  -o stratum+ssl://pool.example.org:3645 \
  -u <neb-address>.<worker> -p c=NEB \
  --neb-dataset=/path/to/neb-datasets.bin
```

Work-protocol pool (no password is used):

```bash
ccminer -a nebhash -o stratum+neb://neb.ariabrain.com:3370 \
  -u <neb-address>.<worker> --neb-dataset=/path/to/neb-datasets.bin
```

`stratum+tcps://` is accepted as an alias for `stratum+ssl://`. TLS certificate
verification stays enabled unless `--no-strict-ssl` is given; use `--cert` to
supply a custom CA bundle.

`--benchmark -a nebhash --neb-dataset=...` mines a synthetic job: a model of
slot 0 drawn from a fixed seed (an untrained model, so its rate is only
comparable with other benchmark runs, not with a live pool), a header per
thread and a target of one share per 2^22 attempts. Every hit is re-verified
on the CPU like a pool share, and the counts are logged every 30 s.
`NEBHASH_BENCH_COMBINED=1` benchmarks the combined ticket instead (a second
seeded model on slot 1). `NEBHASH_BENCH_MODELS=file0[,file1]` replaces the
seeded models with captured ones, one per file as `slot weights_hash
packed_hex`; trained models are what the sparse scans need.

## Rates

| GPU | Slot 0 | Slot 1 | Notes |
| :-- | :-- | :-- | :-- |
| GTX 1080 Ti (sm_61) | ~27-31 MH/s | ~180-220 MH/s | live pool, sparse scan, mainnet models of 2026-11-27 |
| GTX 1080 Ti (sm_61) | ~250-310 MH/s combined | | live `neb-pool/1` pool, mainnet models of 2026-12-20 (no walks needed), all shares accepted |
| GTX 1080 Ti (sm_61) | ~14 MH/s combined | | live AriaPool (`stratum+neb://`), same models; the nonce budget forces walks, 35 shares sent, 35 credited, 0 invalid |
| RTX 3060 (sm_86) | ~255 MH/s combined | | standalone scan of the same models (no pool run) |

Rates depend on the model state: the share of all-zero samples decides how many
nonces the sparse scan evaluates.

## Provenance

`nebhash2.{c,h}`, `shares.{c,h}`, `chacha8.{c,h}` and the reference-derived
table kernel are vendored from the NEB implementation under Apache-2.0
(`LICENSE.NEB`). The ccminer bridge, the sparse scan and the stratum glue follow
the project's GPLv2.
