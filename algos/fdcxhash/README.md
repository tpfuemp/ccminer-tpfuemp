# fdcxhash

FDCXHash, the proof of work of FearDC (FDCX): FishHash (Iron Fish) with its own
cache seed. Memory-hard, no epochs and no random programs.

| File | Role |
|---|---|
| `fdcxhash.cu` | `scanhash_fdcxhash`, dataset build, self-test, CPU re-check |
| `fdcxhash_kernel.cuh` | Search kernel (MPL-2.0) |
| `fdcxhash_ref.cpp`, `.h` | Host reference, computes dataset items from the light cache (MPL-2.0) |
| `fdcxhash_kat.h` | Three mainnet headers with their digests |

## Algorithm

1. `seed` = BLAKE3 of the 80-byte header, 64 bytes of output. `mix` = `seed || seed`.
2. 32 rounds: words 0, 4 and 8 of the mix, modulo 37,748,717, select three 128-byte
   items; `mix = f0 * fnv(mix, f1) + (mix ^ f2)` per 64-bit word.
3. The mix is folded to 32 bytes with FNV; the digest is BLAKE3 of `seed || fold`.

The dataset (4608 MiB) and its light cache (72 MiB) are standard ethash with fixed
sizes, so the GPU builds it with the DAG kernel in `algos/kawpow/cuda_kawpow.cu`.
It is built once per GPU and freed on an algo switch.

## Kernel

Eight threads share one hash and hold 16 bytes of the mix each. An item load of the
group is one full 128-byte line, and only the three indexes cross threads. The speed
equals that of a plain random 128-byte read loop on both cards tested, so memory is
the limit: about 21.6 MH/s on a GTX 1080 Ti and 26.3 MH/s on an RTX 3060. Block size
and hashes in flight make no difference.

## Checks

At startup 64 dataset items and the three mainnet headers are compared with the CPU,
with a negative and a report test; the miner stops on a mismatch. Every candidate is
hashed again on the CPU before it is submitted (6 to 8 ms, from the light cache).
`FDCXHASH_SELFTEST_FAULT=item|kat|neg|report` breaks one check, for testing.

## Stratum

Bitcoin-style, difficulty factor 1. The FearDC pool refreshes the job every 10 s without
the clean flag, so `ccminer.cpp` still submits a find on the replaced job when it builds
on the same block.
