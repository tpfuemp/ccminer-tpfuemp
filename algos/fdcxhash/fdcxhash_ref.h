/* FDCXHash (FearDC) host reference */
#ifndef FDCXHASH_REF_H
#define FDCXHASH_REF_H

#include <stddef.h>
#include <stdint.h>

#define FDCX_CACHE_ITEMS    1179641u   /* 64 bytes each */
#define FDCX_DATASET_ITEMS  37748717u  /* 128 bytes each */
#define FDCX_ITEM_PARENTS   512u
#define FDCX_ACCESSES       32
#define FDCX_FNV_PRIME      0x01000193u

#define FDCX_CACHE_BYTES    ((size_t)FDCX_CACHE_ITEMS * 64)
#define FDCX_DATASET_BYTES  ((size_t)FDCX_DATASET_ITEMS * 128)

#ifdef __cplusplus
extern "C" {
#endif

/* built on first use, shared by all threads; NULL if out of memory */
const void *fdcx_light_cache(void);

void fdcx_dataset_item(const void *cache, uint32_t index, uint32_t out[32]);

/* output: little-endian PoW number */
void fdcxhash_hash(const void *cache, const uint8_t *header80, uint8_t *out32);

#ifdef __cplusplus
}
#endif

#endif
