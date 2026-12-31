#ifndef TN_GGUF_READER_H
#define TN_GGUF_READER_H

/*
 * gguf_reader.h — Phase 34.2: GGUF Format Reader
 *
 * Parses the GGUF binary format used by llama.cpp and the broader
 * open-source LLM ecosystem. Supports little-endian GGUF v2 and v3.
 *
 * Scope: header parsing + tensor metadata only. Weight data is accessed
 * via the returned tensor descriptors (zero-copy pointer into the mmap).
 * Architecture-specific weight loading is handled by the caller.
 */

#include "core/error.h"
#include <stddef.h>
#include <stdint.h>

/* ── GGUF constants ─────────────────────────────────────────────────────── */
/* The file starts with the four bytes "GGUF"; compare bytes with
 * gguf_magic_ok(), not a host-order u32. */
#define GGUF_DEFAULT_ALIGNMENT 32
#define GGUF_MAX_TENSORS   4096
#define GGUF_MAX_KEY_LEN   256
#define GGUF_MAX_META_KEYS 512

/* GGUF quantization types (matches ggml_type enum) */
typedef enum {
    GGUF_TYPE_F32    = 0,
    GGUF_TYPE_F16    = 1,
    GGUF_TYPE_Q4_0   = 2,
    GGUF_TYPE_Q4_1   = 3,
    GGUF_TYPE_Q5_0   = 6,
    GGUF_TYPE_Q5_1   = 7,
    GGUF_TYPE_Q8_0   = 8,
    GGUF_TYPE_Q8_1   = 9,
    GGUF_TYPE_Q2_K   = 10,
    GGUF_TYPE_Q3_K   = 11,
    GGUF_TYPE_Q4_K   = 12,
    GGUF_TYPE_Q5_K   = 13,
    GGUF_TYPE_Q6_K   = 14,
    GGUF_TYPE_Q8_K   = 15,
    GGUF_TYPE_IQ2_XXS = 16,
    GGUF_TYPE_IQ2_XS  = 17,
    GGUF_TYPE_IQ3_XXS = 18,
    GGUF_TYPE_IQ1_S   = 19,
    GGUF_TYPE_IQ4_NL  = 20,
    GGUF_TYPE_IQ3_S   = 21,
    GGUF_TYPE_IQ2_S   = 22,
    GGUF_TYPE_IQ4_XS  = 23,
    GGUF_TYPE_I8     = 24,
    GGUF_TYPE_I16    = 25,
    GGUF_TYPE_I32    = 26,
    GGUF_TYPE_I64    = 27,
    GGUF_TYPE_F64    = 28,
    GGUF_TYPE_IQ1_M   = 29,
    GGUF_TYPE_BF16   = 30,
    GGUF_TYPE_TQ1_0  = 34, /* 256 weights / 54 B: ternary, 5 a byte base 3 (48 B), 4 a byte
                               (4 B), an f16 d (llama.cpp block_tq1_0) */
    GGUF_TYPE_MXFP4  = 39, /* 32 weights / 17 B: one E8M0 scale + 16 B E2M1 codes (GPT-OSS
                               experts; transformer/mxfp4_dot.h) */
    GGUF_TYPE_I2_S   = 36, /* Microsoft BitNet (bitnet.cpp) ternary: 4 weights/byte, 128-weight
                               interleaved blocks, one F32 scale per tensor after the codes */
    GGUF_TYPE_NVFP4  = 40, /* 64 weights / 36 B: 4 UE4M3 sub-block scales + 32 B E2M1 codes,
                               plus a per-tensor F32 "<name>.scale" (math/matmul_nvfp4.h) */
    GGUF_TYPE_Q2_0   = 42, /* 2-bit block quant. Two layouts share this id: PrismML's
                               "Bonsai" releases use 128-element blocks (34 B), mainline ggml's
                               block_q2_0 uses 64-element blocks (18 B); see q2_0_group */
    GGUF_TYPE_COUNT,
    /* davros's private types, numbered above every llama.cpp type so other
     * readers refuse them rather than misread them. */
    GGUF_TYPE_DV_TRELLIS = 1000, /* LookAtMyQuant row trellis codes, one matrix as a
                                    self-describing record (quant/trellis.h) */
} GGUFType;

/* GGUF metadata value types */
typedef enum {
    GGUF_VAL_UINT8   = 0,
    GGUF_VAL_INT8    = 1,
    GGUF_VAL_UINT16  = 2,
    GGUF_VAL_INT16   = 3,
    GGUF_VAL_UINT32  = 4,
    GGUF_VAL_INT32   = 5,
    GGUF_VAL_FLOAT32 = 6,
    GGUF_VAL_BOOL    = 7,
    GGUF_VAL_STRING  = 8,
    GGUF_VAL_ARRAY   = 9,
    GGUF_VAL_UINT64  = 10,
    GGUF_VAL_INT64   = 11,
    GGUF_VAL_FLOAT64 = 12,
} GGUFValType;

/* ── Tensor descriptor (zero-copy into mmap) ────────────────────────────── */
typedef struct {
    char     name[GGUF_MAX_KEY_LEN];
    uint32_t n_dims;
    uint64_t dims[4];          /* up to 4 dimensions, dims[0] = innermost */
    GGUFType type;
    uint64_t offset;           /* byte offset from data region start */
    const void *data;          /* pointer into mmap — valid while file mapped */
    size_t   size_bytes;       /* total bytes including padding */
    int      q2_0_group;       /* Q2_0 only: 128 (PrismML) or 64 (mainline ggml), detected
                                  from the bytes the tensor spans in the file; 0 otherwise */
    int      owned;            /* 1: data is a heap buffer of a Hugging Face SrcModel (a
                                  converted tensor), not file bytes; the loader leaves its
                                  pages alone (mapped_file_release would zero them) */
} GGUFTensor;

/* ── Metadata key-value entry ───────────────────────────────────────────── */
typedef struct {
    char        key[GGUF_MAX_KEY_LEN];
    GGUFValType val_type;
    union {
        uint8_t  u8;
        int8_t   i8;
        uint16_t u16;
        int16_t  i16;
        uint32_t u32;
        int32_t  i32;
        float    f32;
        uint64_t u64;
        int64_t  i64;
        double   f64;
        uint8_t  boolean;
        struct { char *str; uint64_t len; } string; /* heap-allocated, NUL-terminated */
        /* Array: zero-copy pointer into mmap pointing at first element.
         * For string arrays, elements are variable-length [len:u64][bytes].
         * For numeric arrays, elements are packed scalars at any alignment:
         * keep the pointer void * or char * and memcpy each element. A memcpy from a
         * typed pointer is not enough: the cast already promises its alignment. */
        struct {
            GGUFValType elem_type;
            uint64_t    count;
            const void *data;   /* points into mmap — valid while file mapped */
        } array;
    } val;
} GGUFMeta;

/* ── Parsed GGUF header ─────────────────────────────────────────────────── */
typedef struct {
    uint32_t    version;           /* GGUF version (2 or 3) */
    uint64_t    n_tensors;
    uint64_t    n_meta;

    GGUFMeta    meta[GGUF_MAX_META_KEYS];
    GGUFTensor  tensors[GGUF_MAX_TENSORS];

    size_t      alignment;         /* general.alignment (default 32) */
    const void *data_region;       /* pointer to start of tensor data */
    size_t      data_region_size;

    /* Convenience fields extracted from metadata */
    char   arch[64];               /* llama.arch value, e.g. "llama", "phi2" */
    int    is_multimodal;          /* 1 if vision tower tensors detected */
} GGUFHeader;

/* ── Public API ─────────────────────────────────────────────────────────── */

/**
 * NULL on a little-endian host; on a big-endian host, the message to print
 * before refusing to run (tensor data is used in host order, so davros
 * supports only little-endian hosts).
 */
const char *tn_big_endian_host_error(void);

/** 1 if the 4 bytes at buf are the GGUF magic "GGUF". */
int gguf_magic_ok(const void *buf);

/**
 * Parse a GGUF file from a memory-mapped buffer.
 * hdr is populated in-place. O(n_tensors + n_meta).
 * Every header field is read as little-endian. Fails with TN_ERR_UNSUPPORTED
 * (and a message on stderr) on a big-endian host or for a big-endian GGUF,
 * TN_ERR_INVALID_MAGIC if the file does not start with "GGUF".
 */
TernaryError gguf_read_header(GGUFHeader *hdr, const void *mapped_ptr, size_t mapped_size);

/**
 * Frees the heap-allocated NUL-terminated copies made for GGUF_VAL_STRING
 * metadata entries (parse_meta_entry allocates these since on-disk GGUF
 * strings aren't NUL-terminated). Array/tensor data are zero-copy pointers
 * into the caller's mmap and are not touched here — callers still need
 * mapped_file_close (or equivalent) for those. Safe to call on a
 * zero-initialized or already-freed GGUFHeader (n_meta == 0 is a no-op).
 * Must be called once gguf_read_header succeeds, alongside the caller's
 * other cleanup (see src/cli/main.c) — previously omitted, which leaked
 * every string-typed metadata value for the life of the process.
 */
void gguf_header_free(GGUFHeader *hdr);

/**
 * Find a tensor by name. Returns NULL if not found.
 */
const GGUFTensor *gguf_find_tensor(const GGUFHeader *hdr, const char *name);

/**
 * Look up a metadata string value by key. Returns NULL if not found or wrong type.
 */
const char *gguf_meta_str(const GGUFHeader *hdr, const char *key);

/**
 * Look up a metadata uint32 value by key. Returns default_val if not found.
 */
uint32_t gguf_meta_u32(const GGUFHeader *hdr, const char *key, uint32_t default_val);

/**
 * Look up a metadata int32 value by key. Returns default_val if not found.
 */
int32_t gguf_meta_i32(const GGUFHeader *hdr, const char *key, int32_t default_val);

/**
 * Look up a metadata float32 value by key. Returns default_val if not found.
 * Also accepts FLOAT64 and casts to float.
 */
float gguf_meta_f32(const GGUFHeader *hdr, const char *key, float default_val);

/**
 * Find a metadata entry by key. Returns NULL if not found.
 */
const GGUFMeta *gguf_meta_find(const GGUFHeader *hdr, const char *key);

/**
 * Return element count for an array metadata key.
 * Returns 0 if key not found or not an array.
 */
uint64_t gguf_meta_array_count(const GGUFHeader *hdr, const char *key);

/**
 * Return pointer to first element of an array metadata key (zero-copy into mmap).
 * For string arrays, elements are variable-length [len:u64][bytes].
 * For numeric arrays, elements are packed scalars at any alignment: keep the
 * pointer void * or char * and memcpy each element. A memcpy from a typed pointer is
 * not enough: the cast already promises its alignment.
 * Optionally writes element type to *elem_type_out.
 * Returns NULL if key not found or not an array.
 */
const void *gguf_meta_array_data(const GGUFHeader *hdr, const char *key,
                                  GGUFValType *elem_type_out);

/**
 * Return human-readable name for a GGUF quantization type.
 */
const char *gguf_type_name(GGUFType t);

/**
 * Return bytes-per-element for a GGUF type (approximate for block-quantized types).
 */
float gguf_type_bpe(GGUFType t);

/* The block tables every reader of a GGUF file sizes its data with. They
 * sit in this header so that a backend module, which links nothing of
 * davros (backend/backend.h), sizes rows with the same tables as the
 * binary. */

/* Bytes per block of type t; 0 for a type with no block table. */
static inline size_t gguf_block_size(GGUFType t) {
    switch (t) {
        case GGUF_TYPE_F32:  return 4;
        case GGUF_TYPE_F16:  return 2;
        case GGUF_TYPE_BF16: return 2;
        case GGUF_TYPE_Q4_0: return 2 + 16;   /* scale(f16) + 16 bytes = 32 weights */
        case GGUF_TYPE_Q4_1: return 4 + 16;
        case GGUF_TYPE_Q5_0: return 2 + 4 + 16;
        case GGUF_TYPE_Q5_1: return 4 + 4 + 16;
        case GGUF_TYPE_Q8_0: return 2 + 32;   /* scale(f16) + 32 bytes */
        case GGUF_TYPE_Q8_1: return 4 + 32;   /* d+s as fp16 pair (2+2=4) + 32 bytes int8 —
                                                   bug fix 2026-09-17: was 4+4+32=40, but
                                                   ggml's block_q8_1 has no qh field like
                                                   Q5_1 does; correct size is 36, verified
                                                   against llama.cpp's block_q8_1 struct */
        case GGUF_TYPE_Q2_K: return 84;   /* scales[16]+qs[64]+d(fp16)+dmin(fp16) */
        case GGUF_TYPE_Q3_K: return 110;
        case GGUF_TYPE_Q4_K: return 144;
        case GGUF_TYPE_Q5_K: return 176;
        case GGUF_TYPE_Q6_K: return 210;
        case GGUF_TYPE_Q8_K: return 292;
        case GGUF_TYPE_IQ4_NL: return 18; /* d(fp16) + qs[16] nibbles = 32 weights */
        /* Byte counts below verified 2026-09-17 against llama.cpp's real block_iq*
         * structs in ggml-common.h (Phase 37 enum-completeness pass) — the plan
         * doc's own byte counts for IQ1_S (said 26) and IQ1_M (said 37) were wrong;
         * corrected here to the real 50 and 56. */
        case GGUF_TYPE_IQ2_XXS: return 66;  /* d(2) + qs[32]*u16(64) */
        case GGUF_TYPE_IQ2_XS:  return 74;  /* d(2) + qs[32]*u16(64) + scales[8] */
        case GGUF_TYPE_IQ2_S:   return 82;  /* d(2) + qs[64] + qh[8] + scales[8] */
        case GGUF_TYPE_IQ3_XXS: return 98;  /* d(2) + qs[96] */
        case GGUF_TYPE_IQ3_S:   return 110; /* d(2) + qs[64] + qh[8] + signs[32] + scales[4] */
        case GGUF_TYPE_IQ1_S:   return 50;  /* d(2) + qs[32] + qh[8]*u16(16) */
        case GGUF_TYPE_TQ1_0:   return 54;  /* qs[48] + qh[4] + d(2) */
        case GGUF_TYPE_IQ1_M:   return 56;  /* qs[32] + qh[16] + scales[8], no top-level d */
        case GGUF_TYPE_IQ4_XS:  return 136; /* d(2) + scales_h(2) + scales_l[4] + qs[128] */
        /* PrismML's group-128 packing (see gguf_quant.c's gguf_dequant_q2_0
         * comment). Mainline ggml's group-64 layout is detected per tensor
         * by gguf_reader.c's q2_0_size(). */
        case GGUF_TYPE_Q2_0: return 2 + 32;  /* scale(f16) + 32 bytes (2 bits x 128) */
        case GGUF_TYPE_NVFP4: return 4 + 32; /* d[4] UE4M3 + qs[32] E2M1 = 64 weights */
        case GGUF_TYPE_MXFP4: return 1 + 16; /* e E8M0 + qs[16] E2M1 = 32 weights */
        case GGUF_TYPE_I8:   return 1;
        case GGUF_TYPE_I16:  return 2;
        case GGUF_TYPE_I32:  return 4;
        case GGUF_TYPE_I64:  return 8;
        case GGUF_TYPE_F64:  return 8;
        default:             return 0;
    }
}

/* Weights per block of type t (1 for an unblocked type). */
static inline size_t gguf_block_elems(GGUFType t) {
    switch (t) {
        case GGUF_TYPE_Q4_0: case GGUF_TYPE_Q4_1:
        case GGUF_TYPE_Q5_0: case GGUF_TYPE_Q5_1:
        case GGUF_TYPE_Q8_0: case GGUF_TYPE_Q8_1:
        case GGUF_TYPE_IQ4_NL: case GGUF_TYPE_MXFP4: return 32;
        case GGUF_TYPE_Q2_0: return 128;
        case GGUF_TYPE_NVFP4: return 64;
        case GGUF_TYPE_Q2_K: case GGUF_TYPE_Q3_K:
        case GGUF_TYPE_Q4_K: case GGUF_TYPE_Q5_K:
        case GGUF_TYPE_Q6_K: case GGUF_TYPE_Q8_K:
        case GGUF_TYPE_IQ2_XXS: case GGUF_TYPE_IQ2_XS: case GGUF_TYPE_IQ2_S:
        case GGUF_TYPE_IQ3_XXS: case GGUF_TYPE_IQ3_S:
        case GGUF_TYPE_IQ1_S: case GGUF_TYPE_IQ1_M:
        case GGUF_TYPE_IQ4_XS: case GGUF_TYPE_TQ1_0: return 256;
        default: return 1;
    }
}

/* Bytes of one row of n weights of type t as a file stores it (the block
 * table that sized every tensor), for the types gguf_dequant() decodes; 0
 * for the others, for Q2_0 (its block layout is per tensor, q2_0_group),
 * and when n is not a whole number of blocks. */
static inline size_t gguf_row_bytes(GGUFType t, size_t n) {
    switch (t) {
        case GGUF_TYPE_Q2_0: case GGUF_TYPE_I8:  case GGUF_TYPE_I16:
        case GGUF_TYPE_I32:  case GGUF_TYPE_I64: case GGUF_TYPE_F64: return 0;
        default: break;
    }
    const size_t be = gguf_block_elems(t), bs = gguf_block_size(t);
    if (bs == 0 || n == 0 || n % be != 0) return 0;
    return n / be * bs;
}

#endif /* TN_GGUF_READER_H */
