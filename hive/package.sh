#!/usr/bin/env bash
# Build the HiveOS custom-miner archive expected by /hive/miners/custom/custom-get.
# The version comes from configure.ac and is written into the packaged manifest.
# custom-get takes the last "-" field of the archive name as the version and the
# rest as the install folder, so the version in the name must not contain "-".
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
srcdir="$(cd "$here/.." && pwd)"
version="$(sed -n 's/^AC_INIT(\[[^]]*\], *\[\([^]]*\)\].*/\1/p' "$srcdir/configure.ac" | head -n 1)"
[[ -n $version ]] || { echo "cannot read the version from configure.ac" >&2; exit 1; }
binary="$srcdir/build-linux/ccminer"
name=ccminer-tpfuemp

# HiveOS images do not always ship libgomp.so.1: bundle an old build (Ubuntu
# 18.04 gcc-8, needs glibc >= 2.17 only), fetched once and checksummed.
libgomp="$here/libgomp.so.1"
libgomp_deb_url="http://archive.ubuntu.com/ubuntu/pool/main/g/gcc-8/libgomp1_8.4.0-1ubuntu1~18.04_amd64.deb"
libgomp_deb_sha="2fb511a931d0510d22313fad065c951e04431d75d4e6160e1d80d29e88748c8a"
libgomp_sha="52f2fd740a867ec93bb8404372f6c6e06690be52933911517fd03f16ac5fd322"

if [[ ! -x $binary ]]; then
	"$srcdir/build.sh"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ ! -f $libgomp ]]; then
	echo "Downloading libgomp.so.1 (Ubuntu 18.04 gcc-8) ..." >&2
	curl -fsSL -o "$tmp/libgomp1.deb" "$libgomp_deb_url"
	echo "$libgomp_deb_sha  $tmp/libgomp1.deb" | sha256sum -c - >/dev/null
	dpkg-deb -x "$tmp/libgomp1.deb" "$tmp/root"
	install -m 0755 "$tmp/root/usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0" "$libgomp"
fi
echo "$libgomp_sha  $libgomp" | sha256sum -c - >/dev/null

stage="$tmp/stage"
minerdir="$stage/$name"
mkdir -p "$minerdir"

install -m 0755 "$binary" "$minerdir/ccminer"
install -m 0755 "$libgomp" "$minerdir/libgomp.so.1"
install -m 0755 "$here/h-config.sh" "$minerdir/h-config.sh"
install -m 0755 "$here/h-run.sh" "$minerdir/h-run.sh"
install -m 0755 "$here/h-stats.sh" "$minerdir/h-stats.sh"
install -m 0644 "$here/h-manifest.conf" "$minerdir/h-manifest.conf"
printf 'CUSTOM_VERSION=%s\n' "$version" >> "$minerdir/h-manifest.conf"
install -m 0644 "$here/README.md" "$minerdir/README.md"

# 2026.10-p1 -> 2026.10_p1, otherwise custom-get installs into "$name-2026.10"
archive="$srcdir/$name-${version//-/_}.tar.gz"
base="$(basename -s .tar.gz "$archive")"
[[ ${base%-*} == "$name" ]] || { echo "custom-get would install into ${base%-*}" >&2; exit 1; }
tar -czf "$archive" -C "$stage" "$name"
echo "$archive"
