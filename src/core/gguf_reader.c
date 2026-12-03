#include "core/gguf_reader.h"
#include "memory/aligned_alloc.h"
#include "quant/trellis.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* ── Internal helpers ───────────────────────────────────────────────────── */

/* GGUF is little-endian: assemble each field from its bytes so the result
 * does not depend on host byte order (portability audit 1.13). */
static uint64_t read_u64(const uint8_t **p) {
    const uint8_t *b = *p;
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | b[i];
    *p += 8;
    return v;
}

static uint32_t read_u32(const uint8_t **p) {
    const uint8_t *b = *p;
    uint32_t v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
                 ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    *p += 4;
    return v;
}

static uint16_t read_u16(const uint8_t **p) {
    const uint8_t *b = *p;
    uint16_t v = (uint16_t)(b[0] | (b[1] << 8));
    *p += 2;
    return v;
}

static uint8_t read_u8(const uint8_t **p) {
    return *(*p)++;
}

/* 1 if at least n bytes remain before end. */
static int have(const uint8_t *p, const uint8_t *end, uint64_t n) {
    return p <= end && n <= (uint64_t)(end - p);
}

/* Read a GGUF string (uint64 len + bytes, no NUL in file).
 * Always advances *p by the full on-disk length even if truncating to out_sz. */
static int read_str(const uint8_t **p, const uint8_t *end, char *out, size_t out_sz) {
    if (!have(*p, end, 8)) return -1;
    uint64_t len = read_u64(p);
    if (!have(*p, end, len)) return -1;
    size_t copy_len = (len < out_sz - 1) ? (size_t)len : out_sz - 1;
    memcpy(out, *p, copy_len);
    out[copy_len] = '\0';
    *p += len;   /* advance by full on-disk length, not truncated copy */
    return 0;
}

/* Size of a scalar metadata value; 0 for strings, arrays and unknown types. */
static size_t scalar_size(GGUFValType vtype) {
    switch (vtype) {
        case GGUF_VAL_UINT8:  case GGUF_VAL_INT8:  case GGUF_VAL_BOOL:    return 1;
        case GGUF_VAL_UINT16: case GGUF_VAL_INT16:                         return 2;
        case GGUF_VAL_UINT32: case GGUF_VAL_INT32: case GGUF_VAL_FLOAT32: return 4;
        case GGUF_VAL_UINT64: case GGUF_VAL_INT64: case GGUF_VAL_FLOAT64: return 8;
        default: return 0;
    }
}

/* Skip one array element: a scalar or a string. */
static int skip_meta_value(const uint8_t **p, const uint8_t *end, GGUFValType vtype) {
    size_t n = scalar_size(vtype);
    if (n) {
        if (!have(*p, end, n)) return -1;
        *p += n;
        return 0;
    }
    switch (vtype) {
        case GGUF_VAL_STRING: {
            /* Skip string bytes without copying — just advance past them. */
            if (!have(*p, end, 8)) return -1;
            uint64_t slen = read_u64(p);
            if (!have(*p, end, slen)) return -1;
            *p += slen;
            break;
        }
        default: return -1;   /* arrays of arrays are refused by parse_meta_entry */
    }
    return 0;
}

/* Parse one metadata entry into *m. Returns 0 on success. */
static int parse_meta_entry(const uint8_t **p, const uint8_t *end, GGUFMeta *m) {
    if (read_str(p, end, m->key, sizeof(m->key))) return -1;
    if (!have(*p, end, 4)) return -1;
    m->val_type = (GGUFValType)read_u32(p);
    /* 2026-11-10: scalar values were read without a bounds check, so a file
     * cut inside its last metadata value read up to 8 bytes past the map. */
    if (!have(*p, end, scalar_size(m->val_type))) return -1;

    switch (m->val_type) {
        case GGUF_VAL_UINT8:    m->val.u8  = read_u8(p);  break;
        case GGUF_VAL_INT8:     m->val.i8  = (int8_t)read_u8(p); break;
        case GGUF_VAL_UINT16:   m->val.u16 = read_u16(p); break;
        case GGUF_VAL_INT16:    m->val.i16 = (int16_t)read_u16(p); break;
        case GGUF_VAL_UINT32:   m->val.u32 = read_u32(p); break;
        case GGUF_VAL_INT32:    m->val.i32 = (int32_t)read_u32(p); break;
        case GGUF_VAL_FLOAT32:  { uint32_t b = read_u32(p); memcpy(&m->val.f32, &b, 4); } break;
        case GGUF_VAL_BOOL:     m->val.boolean = read_u8(p); break;
        case GGUF_VAL_UINT64:   m->val.u64 = read_u64(p); break;
        case GGUF_VAL_INT64:    m->val.i64 = (int64_t)read_u64(p); break;
        case GGUF_VAL_FLOAT64:  { uint64_t b = read_u64(p); memcpy(&m->val.f64, &b, 8); } break;
        case GGUF_VAL_STRING: {
            if (!have(*p, end, 8)) return -1;
            uint64_t slen = read_u64(p);
            if (!have(*p, end, slen)) return -1;
            m->val.string.len = slen;
            /* Heap-allocate a NUL-terminated copy so callers can safely use
             * strcmp / printf / strdup without reading past the string end.
             * GGUF on-disk strings have no NUL; the raw mmap pointer is unsafe. */
            m->val.string.str = (char *)malloc(slen + 1);
            if (!m->val.string.str) return -1;
            memcpy(m->val.string.str, *p, slen);
            m->val.string.str[slen] = '\0';
            *p += slen;
            break;
        }
        case GGUF_VAL_ARRAY: {
            if (!have(*p, end, 12)) return -1;
            GGUFValType elem_type = (GGUFValType)read_u32(p);
            uint64_t count        = read_u64(p);
            /* 2026-11-10: nested arrays recursed once per level, so a crafted
             * file with ~200k levels overflowed the stack. GGUF readers
             * (llama.cpp gguf.cpp) refuse them; no davros key uses them. */
            if (elem_type == GGUF_VAL_ARRAY) {
                fprintf(stderr, "[gguf] key '%s': arrays of arrays are not supported\n", m->key);
                return -1;
            }
            m->val.array.elem_type = elem_type;
            m->val.array.count     = count;
            m->val.array.data      = *p;   /* zero-copy pointer into mmap */
            /* Advance cursor past all array elements */
            for (uint64_t i = 0; i < count; i++) {
                if (skip_meta_value(p, end, elem_type)) return -1;
            }
            break;
        }
        default:
            return -1;
    }
    return 0;
}

/* ── Block sizes for quantized types (bytes per block) ──────────────────── */
static size_t gguf_block_size(GGUFType t) {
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
         * by q2_0_size() below. */
        case GGUF_TYPE_Q2_0: return 2 + 32;  /* scale(f16) + 32 bytes (2 bits × 128) = 128 weights */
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

/* Alignment the data of type t needs: that of ggml's C struct for one
 * element or block (ggml_half -> 2; ggml_half2, float -> 4; ggml-common.h).
 * Every block size is a multiple of it, so an aligned start aligns all. */
static size_t gguf_type_align(GGUFType t) {
    switch (t) {
        case GGUF_TYPE_I64:  case GGUF_TYPE_F64:  return 8;
        case GGUF_TYPE_F32:  case GGUF_TYPE_I32:
        case GGUF_TYPE_Q4_1: case GGUF_TYPE_Q5_1: case GGUF_TYPE_Q8_1:
        case GGUF_TYPE_Q2_K: case GGUF_TYPE_Q4_K: case GGUF_TYPE_Q5_K:
        case GGUF_TYPE_Q8_K: case GGUF_TYPE_DV_TRELLIS: return 4;
        case GGUF_TYPE_F16:  case GGUF_TYPE_BF16: case GGUF_TYPE_I16:
        case GGUF_TYPE_Q4_0: case GGUF_TYPE_Q5_0: case GGUF_TYPE_Q8_0:
        case GGUF_TYPE_Q2_0: case GGUF_TYPE_Q3_K: case GGUF_TYPE_Q6_K:
        case GGUF_TYPE_IQ2_XXS: case GGUF_TYPE_IQ2_XS: case GGUF_TYPE_IQ2_S:
        case GGUF_TYPE_IQ3_XXS: case GGUF_TYPE_IQ3_S:  case GGUF_TYPE_IQ1_S:
        case GGUF_TYPE_IQ4_NL:  case GGUF_TYPE_IQ4_XS: case GGUF_TYPE_TQ1_0: return 2;
        default:             return 1;   /* I8, IQ1_M (bytes only), I2_S, unknown */
    }
}

static size_t gguf_block_elems(GGUFType t) {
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

/* Byte size of t's data into *out; -1 if it does not fit in size_t.
 * 2026-11-10: the product wrapped (2^32 x 2^32 F32 gave 0 bytes), so a
 * tensor with a huge shape passed the fits-in-file check. */
static int tensor_size_bytes(const GGUFTensor *t, size_t *out) {
    size_t n_elems = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) {
        if ((uint64_t)(size_t)t->dims[i] != t->dims[i] ||
            tn_size_mul_overflow(n_elems, (size_t)t->dims[i], &n_elems)) return -1;
    }
    /* I2_S is not block-structured: n/4 code bytes + F32 scale, padded to 32
     * (ggml_nbytes in bitnet.cpp's ggml.c). */
    if (t->type == GGUF_TYPE_I2_S) { *out = n_elems / 4 + 32; return 0; }
    size_t block_el = gguf_block_elems(t->type);
    size_t n_blocks = n_elems / block_el + (n_elems % block_el != 0);
    return tn_size_mul_overflow(n_blocks, gguf_block_size(t->type), out) ? -1 : 0;
}

/* Q2_0 layout (2026-11-10): both layouts carry type id 42 and the file does
 * not say which one it uses. The bytes from the tensor's offset to the next
 * tensor (or the end of the data) do: 64-element blocks take n/64*18 bytes,
 * 128-element blocks n/128*34. Tensors are packed with less than `align`
 * bytes of padding, so the larger size is chosen only when it fits and the
 * two differ by at least `align`; a tensor whose count is not a multiple of
 * 128 can only be the 64 layout. `align` must be the file's tensor alignment
 * (general.alignment). Sets t->q2_0_group and *out (bytes); -1 when the
 * element count or byte size overflows size_t.
 * shortcut: tensors under 64 * align elements are ambiguous and taken as
 * group 128 (the only Q2_0 models known to run are PrismML's); a file mixing
 * layouts per tensor that small would decode wrong. */
static int q2_0_size(const GGUFHeader *hdr, GGUFTensor *t, size_t align, size_t *out) {
    size_t n = 1, s128, s64;
    for (uint32_t i = 0; i < t->n_dims; i++)
        if ((uint64_t)(size_t)t->dims[i] != t->dims[i] ||
            tn_size_mul_overflow(n, (size_t)t->dims[i], &n)) return -1;
    if (tn_size_mul_overflow(n / 128 + (n % 128 != 0), 34, &s128) ||
        tn_size_mul_overflow(n / 64 + (n % 64 != 0), 18, &s64)) return -1;
    uint64_t end = hdr->data_region_size;
    for (uint64_t j = 0; j < hdr->n_tensors; j++) {
        uint64_t o = hdr->tensors[j].offset;
        if (o > t->offset && o < end) end = o;
    }
    uint64_t span = t->offset <= end ? end - t->offset : 0;
    int g64 = (n % 128 != 0) || (s64 - s128 >= align && span >= s64);
    t->q2_0_group = g64 ? 64 : 128;
    *out = g64 ? s64 : s128;
    return 0;
}

/* DV_TRELLIS (quant/trellis.h): the size is in the record itself, which
 * tr_tensor_parse reads within the bytes up to the end of the data region.
 * A malformed record is refused here, before any kernel sees it. */
static int trellis_size(const GGUFHeader *hdr, const GGUFTensor *t, size_t *out) {
    if (t->n_dims != 2 || t->offset > hdr->data_region_size) return -1;
    const uint8_t *p = (const uint8_t *)hdr->data_region + t->offset;
    return tr_tensor_parse(NULL, t->name, p, hdr->data_region_size - (size_t)t->offset,
                           t->dims[0], t->dims[1], out) == TN_OK ? 0 : -1;
}

/* ── Vision tensor name patterns ────────────────────────────────────────── */
static const char *const VISION_PREFIXES[] = {
    "v.blk.", "vision_model.", "vision_tower.", "encoder.",
    "mm.", "vlm.", "image_encoder.", NULL
};

static int looks_like_vision_tensor(const char *name) {
    for (int i = 0; VISION_PREFIXES[i]; i++) {
        if (strncmp(name, VISION_PREFIXES[i], strlen(VISION_PREFIXES[i])) == 0)
            return 1;
    }
    return 0;
}

/* ── Public API ─────────────────────────────────────────────────────────── */

const char *tn_big_endian_host_error(void) {
    const uint16_t one = 1;
    unsigned char first;
    memcpy(&first, &one, 1);
    return first ? NULL : "davros does not support big-endian hosts yet";
}

int gguf_magic_ok(const void *buf) {
    return memcmp(buf, "GGUF", 4) == 0;
}

TernaryError gguf_read_header(GGUFHeader *hdr, const void *mapped_ptr, size_t mapped_size) {
    if (!hdr || !mapped_ptr) return TN_ERR_INVALID_ARGS;
    if (mapped_size < 24) return TN_ERR_INVALID_WEIGHTS;

    memset(hdr, 0, sizeof(*hdr));

    const uint8_t *p   = (const uint8_t *)mapped_ptr;
    const uint8_t *end = p + mapped_size;

    const char *be = tn_big_endian_host_error();
    if (be) {
        fprintf(stderr, "[gguf] %s\n", be);
        return TN_ERR_UNSUPPORTED;
    }

    if (!gguf_magic_ok(p)) {
        if (memcmp(p, "FUGG", 4) == 0)
            fprintf(stderr, "[gguf] magic reads \"FUGG\": a GGUF written as big-endian; "
                    "davros reads only little-endian GGUF\n");
        else
            fprintf(stderr, "[gguf] bad magic: %02X %02X %02X %02X (expected \"GGUF\")\n",
                    p[0], p[1], p[2], p[3]);
        return TN_ERR_INVALID_MAGIC;
    }
    p += 4;

    hdr->version = read_u32(&p);
    /* A big-endian GGUF (llama.cpp gguf_convert_endian.py ... big) stores the
     * version byte-swapped, e.g. 3 reads as 0x03000000; llama.cpp's own
     * readers detect it by the zero low 16 bits (gguf.cpp, gguf_reader.py). */
    if (hdr->version != 0 && (hdr->version & 0xFFFFu) == 0) {
        fprintf(stderr, "[gguf] this GGUF file is big-endian; davros reads only little-endian "
                "GGUF (convert it with llama.cpp's gguf_convert_endian.py <file> little)\n");
        return TN_ERR_UNSUPPORTED;
    }
    /* 2026-11-10: v1 was accepted, but v1 stores counts and string lengths
     * as u32 and only the counts were read that way; refused as llama.cpp
     * does. */
    if (hdr->version == 1) {
        fprintf(stderr, "[gguf] GGUF v1 is not supported; convert the file with a current llama.cpp\n");
        return TN_ERR_VERSION_MISMATCH;
    }
    if (hdr->version < 2 || hdr->version > 3) {
        fprintf(stderr, "[gguf] unsupported version: %u\n", hdr->version);
        return TN_ERR_VERSION_MISMATCH;
    }

    hdr->n_tensors = read_u64(&p);
    hdr->n_meta    = read_u64(&p);

    if (hdr->n_tensors > GGUF_MAX_TENSORS || hdr->n_meta > GGUF_MAX_META_KEYS) {
        fprintf(stderr, "[gguf] tensor count %llu or meta count %llu exceeds limit\n",
                (unsigned long long)hdr->n_tensors, (unsigned long long)hdr->n_meta);
        return TN_ERR_INVALID_WEIGHTS;
    }

    /* Parse metadata */
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        GGUFMeta *m = &hdr->meta[i];
        if (parse_meta_entry(&p, end, m) != 0) {
            fprintf(stderr, "[gguf] failed parsing meta entry %llu\n", (unsigned long long)i);
            return TN_ERR_INVALID_WEIGHTS;
        }

        /* Extract convenience fields */
        if (strcmp(m->key, "general.architecture") == 0 && m->val_type == GGUF_VAL_STRING) {
            size_t n = m->val.string.len < sizeof(hdr->arch) - 1
                     ? m->val.string.len : sizeof(hdr->arch) - 1;
            memcpy(hdr->arch, m->val.string.str, n);
            hdr->arch[n] = '\0';
        }
    }

    /* Parse tensor info */
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        GGUFTensor *t = &hdr->tensors[i];
        if (read_str(&p, end, t->name, sizeof(t->name))) {
            fprintf(stderr, "[gguf] failed reading tensor %llu name\n", (unsigned long long)i);
            return TN_ERR_INVALID_WEIGHTS;
        }
        if (p + 4 > end) return TN_ERR_INVALID_WEIGHTS;
        t->n_dims = read_u32(&p);
        /* 2026-11-10: was capped to 4 without reading the extra dims, so the
         * rest of the tensor table was parsed from the wrong position. */
        if (t->n_dims > 4) {
            fprintf(stderr, "[gguf] tensor '%s' has %u dimensions (at most 4)\n", t->name, t->n_dims);
            return TN_ERR_INVALID_WEIGHTS;
        }
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (p + 8 > end) return TN_ERR_INVALID_WEIGHTS;
            t->dims[d] = read_u64(&p);
        }
        if (p + 12 > end) return TN_ERR_INVALID_WEIGHTS;
        t->type   = (GGUFType)read_u32(&p);
        t->offset = read_u64(&p);

        if (looks_like_vision_tensor(t->name)) hdr->is_multimodal = 1;
    }

    /* The data region starts at the next multiple of general.alignment
     * (u32 power of two, default 32). 2026-11-10: the key was ignored and
     * 32 assumed, so a file written with another alignment got every
     * tensor pointer wrong. */
    size_t header_end = (size_t)(p - (const uint8_t *)mapped_ptr);
    size_t alignment  = GGUF_DEFAULT_ALIGNMENT;
    const GGUFMeta *am = gguf_meta_find(hdr, "general.alignment");
    if (am) {
        if (am->val_type != GGUF_VAL_UINT32 || am->val.u32 == 0 ||
            (am->val.u32 & (am->val.u32 - 1)) != 0) {
            fprintf(stderr, "[gguf] general.alignment must be a u32 power of two\n");
            return TN_ERR_INVALID_WEIGHTS;
        }
        alignment = am->val.u32;
    }
    hdr->alignment = alignment;
    if (header_end > (size_t)-1 - (alignment - 1)) return TN_ERR_INVALID_WEIGHTS;
    size_t data_start = (header_end + alignment - 1) & ~(alignment - 1);
    /* No tensors: no data region, and writers do not pad (llama.cpp's
     * vocab-only GGUFs end right after the metadata). They were rejected. */
    if (hdr->n_tensors == 0) data_start = header_end;

    if (data_start > mapped_size) return TN_ERR_INVALID_WEIGHTS;

    hdr->data_region      = (const uint8_t *)mapped_ptr + data_start;
    hdr->data_region_size = mapped_size - data_start;

    /* Resolve tensor data pointers */
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        GGUFTensor *t = &hdr->tensors[i];
        size_t sz = 0;
        /* Q2_0's byte size depends on its block layout (q2_0_size, which
         * needs the file's alignment); every other type has one size. */
        int bad;
        if (t->type == GGUF_TYPE_Q2_0)            bad = q2_0_size(hdr, t, alignment, &sz) != 0;
        else if (t->type == GGUF_TYPE_DV_TRELLIS) bad = trellis_size(hdr, t, &sz) != 0;
        else                                      bad = tensor_size_bytes(t, &sz) != 0;
        if (bad) {
            fprintf(stderr, "[gguf] tensor '%s': size in bytes overflows or the record is "
                            "malformed\n", t->name);
            return TN_ERR_INVALID_WEIGHTS;
        }
        /* 2026-10-18: also require the whole tensor to fit. Only the start
         * offset was checked, so a truncated file handed kernels a pointer
         * whose tail ran past the mapping. */
        int fits = t->offset <= hdr->data_region_size &&
                   sz <= hdr->data_region_size - t->offset;
        if (!fits) {
            if (t->offset <= hdr->data_region_size)
                fprintf(stderr, "[gguf] tensor '%s' extends past the end of the file (truncated?)\n", t->name);
            t->data = NULL;
            t->size_bytes = 0;
        } else {
            t->data = (const uint8_t *)hdr->data_region + t->offset;
            t->size_bytes = sz;
            /* 2026-11-10: data at any offset was accepted (general.alignment
             * 1, or an odd offset), and the loader and kernels read F32/F16
             * data through typed pointers: undefined behaviour, a fault on
             * strict-alignment CPUs. */
            size_t ta = gguf_type_align(t->type);
            if ((uintptr_t)t->data % ta != 0) {
                fprintf(stderr, "[gguf] tensor '%s' data is not aligned to %zu bytes\n", t->name, ta);
                return TN_ERR_INVALID_WEIGHTS;
            }
        }
    }

    return TN_OK;
}

const GGUFTensor *gguf_find_tensor(const GGUFHeader *hdr, const char *name) {
    for (uint64_t i = 0; i < hdr->n_tensors; i++) {
        if (strcmp(hdr->tensors[i].name, name) == 0) return &hdr->tensors[i];
    }
    return NULL;
}

const char *gguf_meta_str(const GGUFHeader *hdr, const char *key) {
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, key) == 0 &&
            hdr->meta[i].val_type == GGUF_VAL_STRING) {
            /* Return a null-terminated version if space allows */
            static char buf[GGUF_MAX_KEY_LEN];
            const GGUFMeta *m = &hdr->meta[i];
            size_t n = m->val.string.len < sizeof(buf) - 1
                     ? m->val.string.len : sizeof(buf) - 1;
            memcpy(buf, m->val.string.str, n);
            buf[n] = '\0';
            return buf;
        }
    }
    return NULL;
}

uint32_t gguf_meta_u32(const GGUFHeader *hdr, const char *key, uint32_t default_val) {
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, key) == 0) {
            const GGUFMeta *m = &hdr->meta[i];
            switch (m->val_type) {
                case GGUF_VAL_UINT32: return m->val.u32;
                case GGUF_VAL_INT32:  return (uint32_t)m->val.i32;
                case GGUF_VAL_UINT64: return (uint32_t)m->val.u64;
                default: break;
            }
        }
    }
    return default_val;
}

int32_t gguf_meta_i32(const GGUFHeader *hdr, const char *key, int32_t default_val) {
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, key) == 0) {
            const GGUFMeta *m = &hdr->meta[i];
            switch (m->val_type) {
                case GGUF_VAL_INT32:  return m->val.i32;
                case GGUF_VAL_UINT32: return (int32_t)m->val.u32;
                case GGUF_VAL_INT64:  return (int32_t)m->val.i64;
                default: break;
            }
        }
    }
    return default_val;
}

float gguf_meta_f32(const GGUFHeader *hdr, const char *key, float default_val) {
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, key) == 0) {
            const GGUFMeta *m = &hdr->meta[i];
            switch (m->val_type) {
                case GGUF_VAL_FLOAT32: return m->val.f32;
                case GGUF_VAL_FLOAT64: return (float)m->val.f64;
                case GGUF_VAL_UINT32:  return (float)m->val.u32;
                case GGUF_VAL_INT32:   return (float)m->val.i32;
                case GGUF_VAL_UINT64:  return (float)m->val.u64;
                default: break;
            }
        }
    }
    return default_val;
}

const GGUFMeta *gguf_meta_find(const GGUFHeader *hdr, const char *key) {
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (strcmp(hdr->meta[i].key, key) == 0) return &hdr->meta[i];
    }
    return NULL;
}

uint64_t gguf_meta_array_count(const GGUFHeader *hdr, const char *key) {
    const GGUFMeta *m = gguf_meta_find(hdr, key);
    if (!m || m->val_type != GGUF_VAL_ARRAY) return 0;
    return m->val.array.count;
}

const void *gguf_meta_array_data(const GGUFHeader *hdr, const char *key,
                                  GGUFValType *elem_type_out) {
    const GGUFMeta *m = gguf_meta_find(hdr, key);
    if (!m || m->val_type != GGUF_VAL_ARRAY) return NULL;
    if (elem_type_out) *elem_type_out = m->val.array.elem_type;
    return m->val.array.data;
}

const char *gguf_type_name(GGUFType t) {
    switch (t) {
        case GGUF_TYPE_F32:  return "F32";
        case GGUF_TYPE_F16:  return "F16";
        case GGUF_TYPE_BF16: return "BF16";
        case GGUF_TYPE_I2_S: return "I2_S";
        case GGUF_TYPE_Q4_0: return "Q4_0";
        case GGUF_TYPE_Q4_1: return "Q4_1";
        case GGUF_TYPE_Q5_0: return "Q5_0";
        case GGUF_TYPE_Q5_1: return "Q5_1";
        case GGUF_TYPE_Q8_0: return "Q8_0";
        case GGUF_TYPE_Q8_1: return "Q8_1";
        case GGUF_TYPE_Q2_K: return "Q2_K";
        case GGUF_TYPE_Q3_K: return "Q3_K";
        case GGUF_TYPE_Q4_K: return "Q4_K";
        case GGUF_TYPE_Q5_K: return "Q5_K";
        case GGUF_TYPE_Q6_K: return "Q6_K";
        case GGUF_TYPE_Q8_K: return "Q8_K";
        case GGUF_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGUF_TYPE_IQ2_XS:  return "IQ2_XS";
        case GGUF_TYPE_IQ2_S:   return "IQ2_S";
        case GGUF_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGUF_TYPE_IQ3_S:   return "IQ3_S";
        case GGUF_TYPE_IQ1_S:   return "IQ1_S";
        case GGUF_TYPE_IQ1_M:   return "IQ1_M";
        case GGUF_TYPE_TQ1_0:   return "TQ1_0";
        case GGUF_TYPE_IQ4_XS:  return "IQ4_XS";
        case GGUF_TYPE_IQ4_NL: return "IQ4_NL";
        case GGUF_TYPE_Q2_0: return "Q2_0";
        case GGUF_TYPE_NVFP4: return "NVFP4";
        case GGUF_TYPE_MXFP4: return "MXFP4";
        case GGUF_TYPE_DV_TRELLIS: return "DV_TRELLIS";
        case GGUF_TYPE_I8:   return "I8";
        case GGUF_TYPE_I16:  return "I16";
        case GGUF_TYPE_I32:  return "I32";
        case GGUF_TYPE_I64:  return "I64";
        case GGUF_TYPE_F64:  return "F64";
        default:             return "UNKNOWN";
    }
}

float gguf_type_bpe(GGUFType t) {
    size_t bs = gguf_block_size(t);
    size_t be = gguf_block_elems(t);
    if (be == 0) return 0.0f;
    return (float)bs / (float)be;
}

size_t gguf_row_bytes(GGUFType t, size_t n) {
    switch (t) {
        case GGUF_TYPE_Q2_0: case GGUF_TYPE_I8:  case GGUF_TYPE_I16:
        case GGUF_TYPE_I32:  case GGUF_TYPE_I64: case GGUF_TYPE_F64: return 0;
        default: break;
    }
    const size_t be = gguf_block_elems(t), bs = gguf_block_size(t);
    if (bs == 0 || n == 0 || n % be != 0) return 0;
    return n / be * bs;
}

void gguf_header_free(GGUFHeader *hdr) {
    if (!hdr) return;
    /* Only GGUF_VAL_STRING metadata entries heap-allocate (parse_meta_entry
     * mallocs a NUL-terminated copy since on-disk GGUF strings aren't
     * NUL-terminated); array/tensor data are zero-copy pointers into the
     * mmap and owned by mapped_file_close, not by this struct. */
    for (uint64_t i = 0; i < hdr->n_meta; i++) {
        if (hdr->meta[i].val_type == GGUF_VAL_STRING) {
            free(hdr->meta[i].val.string.str);
        }
    }
}
