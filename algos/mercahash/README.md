# MercaHash V2 (Mercatura, MCA)

`-a mercahash` mines Mercatura's MercaHash V2, the proof of work of every
mainnet block (V2 from genesis). It is a memory-hard function with a 16 MiB
scratchpad per hash.

## The function

`HashV2(header80) -> 32 bytes`, from Mercatura Core `src/crypto/mercahash_v2.cpp`:

| Phase | Work |
| --- | --- |
| Initial state | SHA3-512 of `"MercaHash-v2/state/0"` + header and of `".../state/1"` + header, giving 16 x u64 |
| Fill | 262144 lines of 64 B (16 MiB), alternating BLAKE2b-style ARX half rounds, each line fed back into the state |
| Bind | one pass over 4096 blocks of 4 KiB: every line mixes itself, the previous block and a data-dependent earlier block |
| Mix | 16384 steps reading and rewriting a random line; a secondary step every 16, a cross-lane round every 64, a SHA3-512 checkpoint every 1024 |
| Final sample | 256 random reads |
| Finalize | SHA3-256 of `"MercaHash-v2/final"` + header + the 16 state words |

The header is the standard 80-byte Bitcoin serialization. The 32 output bytes
are the little-endian PoW number (no byte reversal). SHA3 is FIPS 202 (padding
`0x06`).

## Layout

* `mercahash_ref.{h,cpp}` - host reference: a C++17 port of Core's
  `mercahash_v2.cpp` and `sha3.cpp` (MIT, notice in the file). The miner uses it
  for the init self-test and re-hashes every GPU candidate with it before
  submitting.
* `mercahash_kernels.cuh` - the CUDA kernels and the batch launcher. Every phase
  is a chain that is sequential inside one hash, so the GPU parallelism is the
  number of hashes in flight (free VRAM / 16 MiB). Fill, mix and final run one
  thread per hash; bind runs 32 threads per hash (8 state words x 4 lines), the
  structure of Core's `src/mining/cuda_backend.cu`, keeps the previous block in
  shared memory and loads a block's lines before computing it.
* `mercahash.cu` - `scanhash_mercahash`: batch sizing from free VRAM, a
  fail-closed init self-test (the 7 Core test vectors on the GPU and the host
  reference, a nonce-mode scan against the host, a flipped-header negative),
  the CPU re-check of each candidate, and the nonce cursor.

## Provenance

Mercatura-Official/Mercatura-Core at
`a2e485bfa85c621a9dbace3e6a587544ac3fafdd` (2026-12-09), MIT. The test vectors
are Core's `src/test/mercahash_v2_tests.cpp`. Kudaraidee's ccminer added
MercaHash in `0175d52` and `2d66246`. This port takes no code from those
commits: the kernels were written from the reference and checked against it
digest by digest.

## Usage

```
ccminer -a mercahash -o stratum+tcp://<pool>:<port> -u <mca1... address>.<worker> -p x
```

`-i N` sets the number of hashes in flight to 2^N (`-i 9` = 512), capped by
free VRAM. By default the miner fills free VRAM, less 512 MiB.
