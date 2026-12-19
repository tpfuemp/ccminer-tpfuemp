/*
 * MercaHash V2 (Mercatura, MCA) host reference.
 *
 * C++17 port of Mercatura Core src/crypto/mercahash_v2.cpp + src/crypto/sha3.cpp
 * at a2e485bfa85c621a9dbace3e6a587544ac3fafdd (MIT, see mercahash_ref.cpp).
 */
#ifndef MERCAHASH_REF_H
#define MERCAHASH_REF_H

#include <stddef.h>
#include <stdint.h>

#define MERCAHASH_V2_HEADER_BYTES     80
#define MERCAHASH_V2_OUTPUT_BYTES     32
#define MERCAHASH_V2_SCRATCHPAD_BYTES (16u * 1024u * 1024u)

#ifdef __cplusplus
extern "C" {
#endif

/* scratch must hold MERCAHASH_V2_SCRATCHPAD_BYTES bytes; any contents, any alignment.
 * The 32 output bytes are the little-endian PoW number (no reversal). */
void mercahash_v2_hash(const uint8_t *header80, uint8_t *scratch, uint8_t *out32);

/* FIPS-202 SHA3 one-shot helpers (padding 0x06), exposed for the tests. */
void mercahash_sha3_256(const uint8_t *in, size_t len, uint8_t *out32);
void mercahash_sha3_512(const uint8_t *in, size_t len, uint8_t *out64);

#ifdef __cplusplus
}
#endif

#endif
