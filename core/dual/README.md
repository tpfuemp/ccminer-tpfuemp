# Dual mining

Runs a compute-bound second algo beside a memory-bound first algo on the same GPU, each on its own pool.

```
ccminer -a verthash -o stratum+tcp://POOL:PORT -u WALLET -p x \
        --dual-algo sha512256d --dual-url stratum+tcp://POOL2:PORT --dual-user WALLET2 --dual-pass x
```

| Option | Meaning |
|---|---|
| `--dual-algo` | second algo: `sha512256d` or `sha3t` |
| `--dual-url`, `--dual-user`, `--dual-pass` | its pool |
| `--dual-intensity N` | 1-100, percent of the time the second algo may use (default 100) |
| `--dual-force` | also allow pairs that missed the criteria below, for tests |

The options also work as keys in the config file. `--benchmark` needs no pool. The control API can change the
second algo at runtime (`docs/api-rest.md`, section 7.7).

## Supported pairs

The first algo must be `verthash` on a Pascal GPU. With any other algo or GPU the second one is suspended, and it
resumes when a switch brings back a supported first algo.

A pair is supported only if the first algo keeps at least 97 % of its solo rate while the second reaches at least
15 % of its own. GTX 1080 Ti, automatic intensity:

| | verthash | second algo |
|---|---|---|
| alone | 503 kH/s | - |
| + sha512256d | 490 kH/s (97.3 %) | 135 MH/s (19 %) |
| + sha3t | 490 kH/s (97.4 %) | 68 MH/s (16.5 %) |

`--dual-force` adds verthash on Ampere GPUs; use `--dual-intensity 50` or less there. An RTX 3060 at 50 keeps
93.5 % of verthash and adds 176 MH/s of sha512256d.

## Design

- The second algo has its own worker thread per GPU, stratum client and counters. It never touches the first
  algo's pool or work.
- The first algo attaches it after its own init (`dual_attach()`); `algo_free_all()` detaches it before every algo
  switch, pause and stop.
- While both run, the first algo splits its batch into launches that are all resident, on high-priority streams.
  The second algo gets the slots left over.
- Each attach checks the kernel against the CPU, and every find is re-hashed on the CPU before it is submitted.

## Adding an algo

Second algo: 80-byte header with the nonce in word 19, sha256d merkle tree, difficulty 1 = 2^32 hashes, and a
kernel that keeps the two lowest finds. Export `<algo>_dual_set_job()` and `<algo>_dual_launch()` (see `sha3t`) and
add it to `secondaries[]` in `dual.cpp`.

First algo: measure it per GPU generation, follow `dual_primary.h` in its scanhash, add a split launcher (see
`verthash_cuda_hash_split()`) and an entry in `primaries[]`.
