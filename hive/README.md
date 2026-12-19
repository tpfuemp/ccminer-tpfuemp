# HiveOS custom miner

`hive/` contains the callbacks HiveOS expects from a custom miner. They use the
stock custom-miner variables (`CUSTOM_URL`, `CUSTOM_ALGO`, `CUSTOM_TEMPLATE`,
`CUSTOM_PASS`, `CUSTOM_USER_CONFIG`) and the binary/telnet API on port `4068`.

## Files

| File | Purpose |
| :-- | :-- |
| `h-manifest.conf` | Miner name, config/log paths and API port (`package.sh` adds the version). |
| `h-config.sh` | Writes `CUSTOM_CONFIG_FILENAME` from the wallet/rig settings. |
| `h-run.sh` | Starts `./ccminer -b 127.0.0.1:$MINER_API_PORT <config>`. |
| `h-stats.sh` | Publishes `$khs` and `$stats` JSON for the HiveOS agent. |
| `package.sh` | Creates `ccminer-tpfuemp-<version>.tar.gz` (miner, scripts, `libgomp.so.1`). |

The `.sh` files are executable in git; HiveOS requires that.

## Build and install

On a Linux machine with the CUDA 11.8 toolkit:

```bash
./build.sh
./hive/package.sh
```

The archive `ccminer-tpfuemp-<version>.tar.gz` lands in the source directory;
the version is the one in `configure.ac`, with any `-` turned into `_`
(`2026.10-p1` -> `2026.10_p1`). Copy it to the rig (for example with
`hive-shell` or scp), or put it on a web server and install it with:

```bash
custom-get https://example.org/ccminer-tpfuemp-<version>.tar.gz
```

`custom-get` takes the last `-` field of the file name as the version and
installs the archive's single root folder as `/hive/miners/custom/ccminer-tpfuemp`;
do not rename the archive. It keeps a copy in `/hive/miners/custom/downloads/`,
so reinstalling a changed archive of the same version needs `custom-get -f`.

The archive also contains `libgomp.so.1` (Ubuntu 18.04 gcc-8 build, LGPL with
the GCC Runtime Library Exception); `h-run.sh` puts the miner directory first in
`LD_LIBRARY_PATH`, so images without the OpenMP runtime still start the miner.
`package.sh` downloads it once into `hive/` and checks its SHA-256.

Then select **Custom** as the miner in the Flight Sheet, choose
`ccminer-tpfuemp` and fill in:

| Field | Value |
| :-- | :-- |
| Coin | Any coin; the algo is taken from the Algo field |
| Algo | ccminer `-a` name, e.g. `kawpow`, `nebhash`, `x16r` |
| URL | Pool URL, including `stratum+ssl://` when needed |
| Wallet | Template passed to `-u`, e.g. `wallet.worker` |
| Password | Passed to `-p`, e.g. `c=NEB` or `x` |

Everything in **User config** is appended verbatim. For Nebhash the official
dataset must be present on the rig:

```text
--neb-dataset=/hive/miners/custom/ccminer-tpfuemp/neb-datasets.bin
```

Put `neb-datasets.bin` in the miner directory (or change the path above). The
pool's `dataset_hash` is checked at subscribe time; a mismatched file is
refused.

## Stats

`h-stats.sh` reads `summary` and `threads` from the binary API and emits:

- `$khs`: total hashrate in kH/s, summed from the per-GPU `KHS=`; the
  summary's total `KHS` when there is no per-GPU rate
- `$stats`: JSON with `hs`, `hs_units: "khs"`, `temp`, `fan`, `uptime`,
  `ar: [accepted, rejected]`, `bus_numbers`, `algo` and `ver`

The API is asked on `127.0.0.1` first, then `localhost`: some HiveOS images
resolve `localhost` to IPv6, and the API listens on IPv4 only.

The hashrate is taken as the miner reports it; a GPU without temperature
monitoring (`TEMP=0.0`) still counts. If the API cannot be reached, `$khs` is
`0` and `$stats` is an empty but valid JSON object, so the agent keeps
reporting instead of breaking.

The API port is fixed at `4068` in `h-manifest.conf`; do not pass a different
`-b` value in User config unless you edit the manifest too.
