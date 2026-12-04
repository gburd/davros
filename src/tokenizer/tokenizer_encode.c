#include "tokenizer/tokenizer.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer_index.h"
#include "tokenizer/tokenizer_ugm.h"
#include "tokenizer/tokenizer_rwkv.h"
#include "tokenizer/unicode.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

/*
 * GPT-2 byte-to-unicode table (matches the HuggingFace ByteLevel pre-tokenizer).
 *
 * GPT-2 / Llama-3 tokenizers use a byte-level BPE scheme where each of the 256
 * raw input bytes is first mapped to a Unicode character before BPE encoding:
 *   - Bytes 33-126  (printable ASCII '!'..'~') → themselves (1 UTF-8 byte)
 *   - Bytes 161-172, 174-255 (Latin-1 printable) → themselves (2 UTF-8 bytes)
 *   - All other bytes (0-32, 127-160, 173) → chr(256 + n) in Latin Extended-A
 *     (2 UTF-8 bytes in the range U+0100..U+0143)
 *
 * Critically: ASCII space (0x20) maps to Ġ (U+0120, UTF-8: 0xC4 0xA0).
 * Without this mapping the encoder looks up a raw ' ' that is absent from the
 * vocabulary, so every post-space word token fails to encode correctly.
 */
/* GPT-2 byte-to-unicode table: maps each raw byte to its BPE vocab character (UTF-8 encoded). */
static const struct { unsigned char u0; unsigned char u1; unsigned char u2; unsigned char u3; int len; } g_byte_unicode[256] = {
    /*   0 */ {0xc4, 0x80, 0x00, 0x00, 2},
    /*   1 */ {0xc4, 0x81, 0x00, 0x00, 2},
    /*   2 */ {0xc4, 0x82, 0x00, 0x00, 2},
    /*   3 */ {0xc4, 0x83, 0x00, 0x00, 2},
    /*   4 */ {0xc4, 0x84, 0x00, 0x00, 2},
    /*   5 */ {0xc4, 0x85, 0x00, 0x00, 2},
    /*   6 */ {0xc4, 0x86, 0x00, 0x00, 2},
    /*   7 */ {0xc4, 0x87, 0x00, 0x00, 2},
    /*   8 */ {0xc4, 0x88, 0x00, 0x00, 2},
    /*   9 */ {0xc4, 0x89, 0x00, 0x00, 2},
    /*  10 */ {0xc4, 0x8a, 0x00, 0x00, 2},
    /*  11 */ {0xc4, 0x8b, 0x00, 0x00, 2},
    /*  12 */ {0xc4, 0x8c, 0x00, 0x00, 2},
    /*  13 */ {0xc4, 0x8d, 0x00, 0x00, 2},
    /*  14 */ {0xc4, 0x8e, 0x00, 0x00, 2},
    /*  15 */ {0xc4, 0x8f, 0x00, 0x00, 2},
    /*  16 */ {0xc4, 0x90, 0x00, 0x00, 2},
    /*  17 */ {0xc4, 0x91, 0x00, 0x00, 2},
    /*  18 */ {0xc4, 0x92, 0x00, 0x00, 2},
    /*  19 */ {0xc4, 0x93, 0x00, 0x00, 2},
    /*  20 */ {0xc4, 0x94, 0x00, 0x00, 2},
    /*  21 */ {0xc4, 0x95, 0x00, 0x00, 2},
    /*  22 */ {0xc4, 0x96, 0x00, 0x00, 2},
    /*  23 */ {0xc4, 0x97, 0x00, 0x00, 2},
    /*  24 */ {0xc4, 0x98, 0x00, 0x00, 2},
    /*  25 */ {0xc4, 0x99, 0x00, 0x00, 2},
    /*  26 */ {0xc4, 0x9a, 0x00, 0x00, 2},
    /*  27 */ {0xc4, 0x9b, 0x00, 0x00, 2},
    /*  28 */ {0xc4, 0x9c, 0x00, 0x00, 2},
    /*  29 */ {0xc4, 0x9d, 0x00, 0x00, 2},
    /*  30 */ {0xc4, 0x9e, 0x00, 0x00, 2},
    /*  31 */ {0xc4, 0x9f, 0x00, 0x00, 2},
    /*  32 */ {0xc4, 0xa0, 0x00, 0x00, 2},  /* space → Ġ (U+0120) */
    /*  33 */ {0x21, 0x00, 0x00, 0x00, 1},
    /*  34 */ {0x22, 0x00, 0x00, 0x00, 1},
    /*  35 */ {0x23, 0x00, 0x00, 0x00, 1},
    /*  36 */ {0x24, 0x00, 0x00, 0x00, 1},
    /*  37 */ {0x25, 0x00, 0x00, 0x00, 1},
    /*  38 */ {0x26, 0x00, 0x00, 0x00, 1},
    /*  39 */ {0x27, 0x00, 0x00, 0x00, 1},
    /*  40 */ {0x28, 0x00, 0x00, 0x00, 1},
    /*  41 */ {0x29, 0x00, 0x00, 0x00, 1},
    /*  42 */ {0x2a, 0x00, 0x00, 0x00, 1},
    /*  43 */ {0x2b, 0x00, 0x00, 0x00, 1},
    /*  44 */ {0x2c, 0x00, 0x00, 0x00, 1},
    /*  45 */ {0x2d, 0x00, 0x00, 0x00, 1},
    /*  46 */ {0x2e, 0x00, 0x00, 0x00, 1},
    /*  47 */ {0x2f, 0x00, 0x00, 0x00, 1},
    /*  48 */ {0x30, 0x00, 0x00, 0x00, 1},
    /*  49 */ {0x31, 0x00, 0x00, 0x00, 1},
    /*  50 */ {0x32, 0x00, 0x00, 0x00, 1},
    /*  51 */ {0x33, 0x00, 0x00, 0x00, 1},
    /*  52 */ {0x34, 0x00, 0x00, 0x00, 1},
    /*  53 */ {0x35, 0x00, 0x00, 0x00, 1},
    /*  54 */ {0x36, 0x00, 0x00, 0x00, 1},
    /*  55 */ {0x37, 0x00, 0x00, 0x00, 1},
    /*  56 */ {0x38, 0x00, 0x00, 0x00, 1},
    /*  57 */ {0x39, 0x00, 0x00, 0x00, 1},
    /*  58 */ {0x3a, 0x00, 0x00, 0x00, 1},
    /*  59 */ {0x3b, 0x00, 0x00, 0x00, 1},
    /*  60 */ {0x3c, 0x00, 0x00, 0x00, 1},
    /*  61 */ {0x3d, 0x00, 0x00, 0x00, 1},
    /*  62 */ {0x3e, 0x00, 0x00, 0x00, 1},
    /*  63 */ {0x3f, 0x00, 0x00, 0x00, 1},
    /*  64 */ {0x40, 0x00, 0x00, 0x00, 1},
    /*  65 */ {0x41, 0x00, 0x00, 0x00, 1},
    /*  66 */ {0x42, 0x00, 0x00, 0x00, 1},
    /*  67 */ {0x43, 0x00, 0x00, 0x00, 1},
    /*  68 */ {0x44, 0x00, 0x00, 0x00, 1},
    /*  69 */ {0x45, 0x00, 0x00, 0x00, 1},
    /*  70 */ {0x46, 0x00, 0x00, 0x00, 1},
    /*  71 */ {0x47, 0x00, 0x00, 0x00, 1},
    /*  72 */ {0x48, 0x00, 0x00, 0x00, 1},
    /*  73 */ {0x49, 0x00, 0x00, 0x00, 1},
    /*  74 */ {0x4a, 0x00, 0x00, 0x00, 1},
    /*  75 */ {0x4b, 0x00, 0x00, 0x00, 1},
    /*  76 */ {0x4c, 0x00, 0x00, 0x00, 1},
    /*  77 */ {0x4d, 0x00, 0x00, 0x00, 1},
    /*  78 */ {0x4e, 0x00, 0x00, 0x00, 1},
    /*  79 */ {0x4f, 0x00, 0x00, 0x00, 1},
    /*  80 */ {0x50, 0x00, 0x00, 0x00, 1},
    /*  81 */ {0x51, 0x00, 0x00, 0x00, 1},
    /*  82 */ {0x52, 0x00, 0x00, 0x00, 1},
    /*  83 */ {0x53, 0x00, 0x00, 0x00, 1},
    /*  84 */ {0x54, 0x00, 0x00, 0x00, 1},
    /*  85 */ {0x55, 0x00, 0x00, 0x00, 1},
    /*  86 */ {0x56, 0x00, 0x00, 0x00, 1},
    /*  87 */ {0x57, 0x00, 0x00, 0x00, 1},
    /*  88 */ {0x58, 0x00, 0x00, 0x00, 1},
    /*  89 */ {0x59, 0x00, 0x00, 0x00, 1},
    /*  90 */ {0x5a, 0x00, 0x00, 0x00, 1},
    /*  91 */ {0x5b, 0x00, 0x00, 0x00, 1},
    /*  92 */ {0x5c, 0x00, 0x00, 0x00, 1},
    /*  93 */ {0x5d, 0x00, 0x00, 0x00, 1},
    /*  94 */ {0x5e, 0x00, 0x00, 0x00, 1},
    /*  95 */ {0x5f, 0x00, 0x00, 0x00, 1},
    /*  96 */ {0x60, 0x00, 0x00, 0x00, 1},
    /*  97 */ {0x61, 0x00, 0x00, 0x00, 1},
    /*  98 */ {0x62, 0x00, 0x00, 0x00, 1},
    /*  99 */ {0x63, 0x00, 0x00, 0x00, 1},
    /* 100 */ {0x64, 0x00, 0x00, 0x00, 1},
    /* 101 */ {0x65, 0x00, 0x00, 0x00, 1},
    /* 102 */ {0x66, 0x00, 0x00, 0x00, 1},
    /* 103 */ {0x67, 0x00, 0x00, 0x00, 1},
    /* 104 */ {0x68, 0x00, 0x00, 0x00, 1},
    /* 105 */ {0x69, 0x00, 0x00, 0x00, 1},
    /* 106 */ {0x6a, 0x00, 0x00, 0x00, 1},
    /* 107 */ {0x6b, 0x00, 0x00, 0x00, 1},
    /* 108 */ {0x6c, 0x00, 0x00, 0x00, 1},
    /* 109 */ {0x6d, 0x00, 0x00, 0x00, 1},
    /* 110 */ {0x6e, 0x00, 0x00, 0x00, 1},
    /* 111 */ {0x6f, 0x00, 0x00, 0x00, 1},
    /* 112 */ {0x70, 0x00, 0x00, 0x00, 1},
    /* 113 */ {0x71, 0x00, 0x00, 0x00, 1},
    /* 114 */ {0x72, 0x00, 0x00, 0x00, 1},
    /* 115 */ {0x73, 0x00, 0x00, 0x00, 1},
    /* 116 */ {0x74, 0x00, 0x00, 0x00, 1},
    /* 117 */ {0x75, 0x00, 0x00, 0x00, 1},
    /* 118 */ {0x76, 0x00, 0x00, 0x00, 1},
    /* 119 */ {0x77, 0x00, 0x00, 0x00, 1},
    /* 120 */ {0x78, 0x00, 0x00, 0x00, 1},
    /* 121 */ {0x79, 0x00, 0x00, 0x00, 1},
    /* 122 */ {0x7a, 0x00, 0x00, 0x00, 1},
    /* 123 */ {0x7b, 0x00, 0x00, 0x00, 1},
    /* 124 */ {0x7c, 0x00, 0x00, 0x00, 1},
    /* 125 */ {0x7d, 0x00, 0x00, 0x00, 1},
    /* 126 */ {0x7e, 0x00, 0x00, 0x00, 1},
    /* 127 */ {0xc4, 0xa1, 0x00, 0x00, 2},  /* DEL → ġ (U+0121) */
    /* 128 */ {0xc4, 0xa2, 0x00, 0x00, 2},
    /* 129 */ {0xc4, 0xa3, 0x00, 0x00, 2},
    /* 130 */ {0xc4, 0xa4, 0x00, 0x00, 2},
    /* 131 */ {0xc4, 0xa5, 0x00, 0x00, 2},
    /* 132 */ {0xc4, 0xa6, 0x00, 0x00, 2},
    /* 133 */ {0xc4, 0xa7, 0x00, 0x00, 2},
    /* 134 */ {0xc4, 0xa8, 0x00, 0x00, 2},
    /* 135 */ {0xc4, 0xa9, 0x00, 0x00, 2},
    /* 136 */ {0xc4, 0xaa, 0x00, 0x00, 2},
    /* 137 */ {0xc4, 0xab, 0x00, 0x00, 2},
    /* 138 */ {0xc4, 0xac, 0x00, 0x00, 2},
    /* 139 */ {0xc4, 0xad, 0x00, 0x00, 2},
    /* 140 */ {0xc4, 0xae, 0x00, 0x00, 2},
    /* 141 */ {0xc4, 0xaf, 0x00, 0x00, 2},
    /* 142 */ {0xc4, 0xb0, 0x00, 0x00, 2},
    /* 143 */ {0xc4, 0xb1, 0x00, 0x00, 2},
    /* 144 */ {0xc4, 0xb2, 0x00, 0x00, 2},
    /* 145 */ {0xc4, 0xb3, 0x00, 0x00, 2},
    /* 146 */ {0xc4, 0xb4, 0x00, 0x00, 2},
    /* 147 */ {0xc4, 0xb5, 0x00, 0x00, 2},
    /* 148 */ {0xc4, 0xb6, 0x00, 0x00, 2},
    /* 149 */ {0xc4, 0xb7, 0x00, 0x00, 2},
    /* 150 */ {0xc4, 0xb8, 0x00, 0x00, 2},
    /* 151 */ {0xc4, 0xb9, 0x00, 0x00, 2},
    /* 152 */ {0xc4, 0xba, 0x00, 0x00, 2},
    /* 153 */ {0xc4, 0xbb, 0x00, 0x00, 2},
    /* 154 */ {0xc4, 0xbc, 0x00, 0x00, 2},
    /* 155 */ {0xc4, 0xbd, 0x00, 0x00, 2},
    /* 156 */ {0xc4, 0xbe, 0x00, 0x00, 2},
    /* 157 */ {0xc4, 0xbf, 0x00, 0x00, 2},
    /* 158 */ {0xc5, 0x80, 0x00, 0x00, 2},
    /* 159 */ {0xc5, 0x81, 0x00, 0x00, 2},
    /* 160 */ {0xc5, 0x82, 0x00, 0x00, 2},
    /* 161 */ {0xc2, 0xa1, 0x00, 0x00, 2},  /* inverted ! (Latin-1 printable) */
    /* 162 */ {0xc2, 0xa2, 0x00, 0x00, 2},
    /* 163 */ {0xc2, 0xa3, 0x00, 0x00, 2},
    /* 164 */ {0xc2, 0xa4, 0x00, 0x00, 2},
    /* 165 */ {0xc2, 0xa5, 0x00, 0x00, 2},
    /* 166 */ {0xc2, 0xa6, 0x00, 0x00, 2},
    /* 167 */ {0xc2, 0xa7, 0x00, 0x00, 2},
    /* 168 */ {0xc2, 0xa8, 0x00, 0x00, 2},
    /* 169 */ {0xc2, 0xa9, 0x00, 0x00, 2},
    /* 170 */ {0xc2, 0xaa, 0x00, 0x00, 2},
    /* 171 */ {0xc2, 0xab, 0x00, 0x00, 2},
    /* 172 */ {0xc2, 0xac, 0x00, 0x00, 2},
    /* 173 */ {0xc5, 0x83, 0x00, 0x00, 2},  /* soft hyphen → Ń(U+0143) */
    /* 174 */ {0xc2, 0xae, 0x00, 0x00, 2},
    /* 175 */ {0xc2, 0xaf, 0x00, 0x00, 2},
    /* 176 */ {0xc2, 0xb0, 0x00, 0x00, 2},
    /* 177 */ {0xc2, 0xb1, 0x00, 0x00, 2},
    /* 178 */ {0xc2, 0xb2, 0x00, 0x00, 2},
    /* 179 */ {0xc2, 0xb3, 0x00, 0x00, 2},
    /* 180 */ {0xc2, 0xb4, 0x00, 0x00, 2},
    /* 181 */ {0xc2, 0xb5, 0x00, 0x00, 2},
    /* 182 */ {0xc2, 0xb6, 0x00, 0x00, 2},
    /* 183 */ {0xc2, 0xb7, 0x00, 0x00, 2},
    /* 184 */ {0xc2, 0xb8, 0x00, 0x00, 2},
    /* 185 */ {0xc2, 0xb9, 0x00, 0x00, 2},
    /* 186 */ {0xc2, 0xba, 0x00, 0x00, 2},
    /* 187 */ {0xc2, 0xbb, 0x00, 0x00, 2},
    /* 188 */ {0xc2, 0xbc, 0x00, 0x00, 2},
    /* 189 */ {0xc2, 0xbd, 0x00, 0x00, 2},
    /* 190 */ {0xc2, 0xbe, 0x00, 0x00, 2},
    /* 191 */ {0xc2, 0xbf, 0x00, 0x00, 2},
    /* 192 */ {0xc3, 0x80, 0x00, 0x00, 2},
    /* 193 */ {0xc3, 0x81, 0x00, 0x00, 2},
    /* 194 */ {0xc3, 0x82, 0x00, 0x00, 2},
    /* 195 */ {0xc3, 0x83, 0x00, 0x00, 2},
    /* 196 */ {0xc3, 0x84, 0x00, 0x00, 2},
    /* 197 */ {0xc3, 0x85, 0x00, 0x00, 2},
    /* 198 */ {0xc3, 0x86, 0x00, 0x00, 2},
    /* 199 */ {0xc3, 0x87, 0x00, 0x00, 2},
    /* 200 */ {0xc3, 0x88, 0x00, 0x00, 2},
    /* 201 */ {0xc3, 0x89, 0x00, 0x00, 2},
    /* 202 */ {0xc3, 0x8a, 0x00, 0x00, 2},
    /* 203 */ {0xc3, 0x8b, 0x00, 0x00, 2},
    /* 204 */ {0xc3, 0x8c, 0x00, 0x00, 2},
    /* 205 */ {0xc3, 0x8d, 0x00, 0x00, 2},
    /* 206 */ {0xc3, 0x8e, 0x00, 0x00, 2},
    /* 207 */ {0xc3, 0x8f, 0x00, 0x00, 2},
    /* 208 */ {0xc3, 0x90, 0x00, 0x00, 2},
    /* 209 */ {0xc3, 0x91, 0x00, 0x00, 2},
    /* 210 */ {0xc3, 0x92, 0x00, 0x00, 2},
    /* 211 */ {0xc3, 0x93, 0x00, 0x00, 2},
    /* 212 */ {0xc3, 0x94, 0x00, 0x00, 2},
    /* 213 */ {0xc3, 0x95, 0x00, 0x00, 2},
    /* 214 */ {0xc3, 0x96, 0x00, 0x00, 2},
    /* 215 */ {0xc3, 0x97, 0x00, 0x00, 2},
    /* 216 */ {0xc3, 0x98, 0x00, 0x00, 2},
    /* 217 */ {0xc3, 0x99, 0x00, 0x00, 2},
    /* 218 */ {0xc3, 0x9a, 0x00, 0x00, 2},
    /* 219 */ {0xc3, 0x9b, 0x00, 0x00, 2},
    /* 220 */ {0xc3, 0x9c, 0x00, 0x00, 2},
    /* 221 */ {0xc3, 0x9d, 0x00, 0x00, 2},
    /* 222 */ {0xc3, 0x9e, 0x00, 0x00, 2},
    /* 223 */ {0xc3, 0x9f, 0x00, 0x00, 2},
    /* 224 */ {0xc3, 0xa0, 0x00, 0x00, 2},
    /* 225 */ {0xc3, 0xa1, 0x00, 0x00, 2},
    /* 226 */ {0xc3, 0xa2, 0x00, 0x00, 2},
    /* 227 */ {0xc3, 0xa3, 0x00, 0x00, 2},
    /* 228 */ {0xc3, 0xa4, 0x00, 0x00, 2},
    /* 229 */ {0xc3, 0xa5, 0x00, 0x00, 2},
    /* 230 */ {0xc3, 0xa6, 0x00, 0x00, 2},
    /* 231 */ {0xc3, 0xa7, 0x00, 0x00, 2},
    /* 232 */ {0xc3, 0xa8, 0x00, 0x00, 2},
    /* 233 */ {0xc3, 0xa9, 0x00, 0x00, 2},
    /* 234 */ {0xc3, 0xaa, 0x00, 0x00, 2},
    /* 235 */ {0xc3, 0xab, 0x00, 0x00, 2},
    /* 236 */ {0xc3, 0xac, 0x00, 0x00, 2},
    /* 237 */ {0xc3, 0xad, 0x00, 0x00, 2},
    /* 238 */ {0xc3, 0xae, 0x00, 0x00, 2},
    /* 239 */ {0xc3, 0xaf, 0x00, 0x00, 2},
    /* 240 */ {0xc3, 0xb0, 0x00, 0x00, 2},
    /* 241 */ {0xc3, 0xb1, 0x00, 0x00, 2},
    /* 242 */ {0xc3, 0xb2, 0x00, 0x00, 2},
    /* 243 */ {0xc3, 0xb3, 0x00, 0x00, 2},
    /* 244 */ {0xc3, 0xb4, 0x00, 0x00, 2},
    /* 245 */ {0xc3, 0xb5, 0x00, 0x00, 2},
    /* 246 */ {0xc3, 0xb6, 0x00, 0x00, 2},
    /* 247 */ {0xc3, 0xb7, 0x00, 0x00, 2},
    /* 248 */ {0xc3, 0xb8, 0x00, 0x00, 2},
    /* 249 */ {0xc3, 0xb9, 0x00, 0x00, 2},
    /* 250 */ {0xc3, 0xba, 0x00, 0x00, 2},
    /* 251 */ {0xc3, 0xbb, 0x00, 0x00, 2},
    /* 252 */ {0xc3, 0xbc, 0x00, 0x00, 2},
    /* 253 */ {0xc3, 0xbd, 0x00, 0x00, 2},
    /* 254 */ {0xc3, 0xbe, 0x00, 0x00, 2},
    /* 255 */ {0xc3, 0xbf, 0x00, 0x00, 2},
};

/* Binary search for a token string in the sorted vocabulary.
 * Returns the token ID if found, or -1 if not found. */
static int tokenizer_lookup(const Tokenizer *t, const char *str) {
    int lo = 0, hi = t->vocab_size - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int idx = t->sorted_vocab_indices[mid];
        int cmp = strcmp(str, t->vocab[idx]);
        if (cmp == 0) return idx;
        else if (cmp < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return -1;
}

/* Encode a plain (non-special-token) text segment using byte-level BPE. */
static int tokenizer_encode_segment(Tokenizer *t, const char *text, size_t len,
                                    int *tokens, int max_tokens);
static int tokenizer_encode_pretokenized(Tokenizer *t, const char *text, size_t len,
                                         int *tokens, int max_tokens);

/* Static fallback special tokens for legacy .bin tokenizers (no token_type array). */
static const struct { const char *str; int slen; } FALLBACK_SPECIALS[] = {
    { "<|im_start|>",         12 },
    { "<|im_end|>",           10 },
    { "<end_of_utterance>",   18 },
    { "<|endoftext|>",        13 },
    { "<|begin_of_text|>",    17 },
    { "<|end_of_text|>",      15 },
    { "<|eot_id|>",           10 },
    { "<|start_header_id|>",  19 },
    { "<|end_header_id|>",    17 },
    { "<|finetune_right_pad_id|>", 25 },
};
enum { N_FALLBACK_SPECIALS = 10 };

/* Check if text[pos..] starts with any special token from the model's dynamic list
 * or the static fallback list. Returns matched length + fills *out_id.
 * Returns 0 if no match. */
static size_t match_special_token(const Tokenizer *t,
                                   const char *text, size_t pos, size_t text_len,
                                   int *out_id, int *out_index)
{
    if (out_index) *out_index = -1;
    size_t best_len = 0;
    int    best_id  = -1;

    if (t->n_special > 0 && t->tables && t->tables->spec_idx) {
        /* GGUF: specials bucketed by first byte, longest first */
        const struct TnTokTables *tb = t->tables;
        unsigned char b = (unsigned char)text[pos];
        for (int k = tb->spec_start[b]; k < tb->spec_start[b + 1]; k++) {
            int i = tb->spec_idx[k];
            size_t slen = tb->spec_len[i];
            if (pos + slen <= text_len && memcmp(text + pos, t->special_tokens[i], slen) == 0) {
                if (out_id) *out_id = t->special_token_ids[i];
                if (out_index) *out_index = i;
                return slen;
            }
        }
        return 0;
    } else if (t->n_special > 0) {
        /* Dynamic list from GGUF token_type — covers all model-specific specials */
        for (int i = 0; i < t->n_special; i++) {
            size_t slen = strlen(t->special_tokens[i]);
            if (slen > 0 && pos + slen <= text_len &&
                memcmp(text + pos, t->special_tokens[i], slen) == 0 &&
                slen > best_len) {
                best_len = slen;
                best_id  = t->special_token_ids[i];
            }
        }
    } else {
        /* Fallback: static list for .bin tokenizers */
        for (int i = 0; i < N_FALLBACK_SPECIALS; i++) {
            size_t slen = (size_t)FALLBACK_SPECIALS[i].slen;
            if (pos + slen <= text_len &&
                memcmp(text + pos, FALLBACK_SPECIALS[i].str, slen) == 0) {
                int id = tokenizer_lookup(t, FALLBACK_SPECIALS[i].str);
                if (id >= 0 && slen > best_len) {
                    best_len = slen;
                    best_id  = id;
                }
            }
        }
    }

    if (best_len > 0 && out_id) *out_id = best_id;
    return best_len;
}

/* ── Neutralised control tokens (prompt-injection defence, 2026-10-22) ──
 * A CONTROL special token found in untrusted text is replaced by the 4-byte
 * UTF-8 encoding of U+F0000 + i, where i indexes the special list in use
 * (the GGUF list, or FALLBACK_SPECIALS for .bin tokenizers -- all control). */
#define TN_PH_BASE 0xF0000u

static int special_count(const Tokenizer *t) {
    return t->n_special > 0 ? t->n_special : N_FALLBACK_SPECIALS;
}

static const char *special_literal(const Tokenizer *t, int i) {
    return t->n_special > 0 ? t->special_tokens[i] : FALLBACK_SPECIALS[i].str;
}

static int special_is_control(const Tokenizer *t, int i) {
    return t->n_special > 0 ? (t->special_is_control ? t->special_is_control[i] : 1) : 1;
}

/* Index of the placeholder at text[pos], or -1. */
static int placeholder_at(const Tokenizer *t, const char *text, size_t pos, size_t len) {
    const unsigned char *u = (const unsigned char *)text + pos;
    if (pos + 4 > len || (u[0] != 0xF3 && u[0] != 0xF4)) return -1;
    if ((u[1] & 0xC0) != 0x80 || (u[2] & 0xC0) != 0x80 || (u[3] & 0xC0) != 0x80) return -1;
    unsigned cp = ((unsigned)(u[0] & 0x07) << 18) | ((unsigned)(u[1] & 0x3F) << 12) |
                  ((unsigned)(u[2] & 0x3F) << 6) | (unsigned)(u[3] & 0x3F);
    if (cp < TN_PH_BASE) return -1;
    unsigned i = cp - TN_PH_BASE;
    return (i < (unsigned)special_count(t) && special_is_control(t, (int)i)) ? (int)i : -1;
}

/* Longest CONTROL special at text[pos]: its length, index in *out_i. */
static size_t match_control(const Tokenizer *t, const char *text, size_t pos, size_t len, int *out_i) {
    size_t best = 0;
    for (int i = 0; i < special_count(t); i++) {
        if (!special_is_control(t, i)) continue;
        const char *lit = special_literal(t, i);
        size_t l = strlen(lit);
        if (l > best && pos + l <= len && memcmp(text + pos, lit, l) == 0) { best = l; *out_i = i; }
    }
    return best;
}

char *tokenizer_neutralize_control(const Tokenizer *t, const char *text) {
    if (!text) return NULL;
    size_t len = strlen(text);
    /* A placeholder is 4 bytes and replaces at least 1, so 4x is a hard bound. */
    char *out = (char *)malloc(len * 4 + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t pos = 0; pos < len;) {
        int i = -1;
        size_t m = (t && t->vocab && text[pos] != '\0') ? match_control(t, text, pos, len, &i) : 0;
        if (m > 0 && (unsigned)i < 0x20000u - 2) {
            unsigned cp = TN_PH_BASE + (unsigned)i;
            out[o++] = (char)(0xF0 | (cp >> 18));
            out[o++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            out[o++] = (char)(0x80 | (cp & 0x3F));
            pos += m;
        } else {
            out[o++] = text[pos++];
        }
    }
    out[o] = '\0';
    return out;
}

/* ── GGUF vocabularies: llama.cpp's encoders (2026-11-10) ────────────────
 * One plain-text fragment (no special tokens in it) at a time, as
 * llama.cpp's tokenize() after tokenizer_st_partition. */

typedef struct {
    int prev, next;        /* neighbours in the symbol chain, -1 = none */
    size_t off, n;         /* byte range in the work text; n == 0 once merged away */
    int id;                /* vocab id of the range, -1 if none (BPE) */
} Sym;

typedef struct {
    float score;           /* SPM: vocab score of the merged text (higher first) */
    int rank;              /* BPE: merge rank (lower first) */
    int left, right;       /* symbol indices */
    size_t size;           /* merged byte length, to spot stale entries */
} Bigram;

/* Binary heap of bigrams; better() is llama.cpp's comparator, so ties pop in
 * the same order (leftmost first). */
typedef struct { Bigram *a; size_t n, cap; int spm; } Heap;

static int better(const Heap *h, const Bigram *x, const Bigram *y) {
    if (h->spm) return x->score > y->score || (x->score == y->score && x->left < y->left);
    return x->rank < y->rank || (x->rank == y->rank && x->left < y->left);
}

static int grow(void **p, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap) return 0;
    size_t nc = *cap ? *cap : 64, bytes;
    while (nc < need) nc = nc > (size_t)-1 / 2 ? need : nc * 2;
    if (tn_size_mul_overflow(nc, elem, &bytes)) return -1;
    void *np = realloc(*p, bytes);
    if (!np) return -1;
    *p = np;
    *cap = nc;
    return 0;
}

static int heap_push(Heap *h, Bigram b) {
    if (grow((void **)&h->a, &h->cap, h->n + 1, sizeof(Bigram))) return -1;
    size_t i = h->n++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!better(h, &b, &h->a[p])) break;
        h->a[i] = h->a[p];
        i = p;
    }
    h->a[i] = b;
    return 0;
}

static Bigram heap_pop(Heap *h) {
    Bigram top = h->a[0], last = h->a[--h->n];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= h->n) break;
        if (c + 1 < h->n && better(h, &h->a[c + 1], &h->a[c])) c++;
        if (!better(h, &h->a[c], &last)) break;
        h->a[i] = h->a[c];
        i = c;
    }
    if (h->n) h->a[i] = last;
    return top;
}

/* Per-fragment working memory, reused across the fragments of one call. */
typedef struct {
    Sym *sym;     size_t sym_cap;
    Heap heap;
    char *buf;    size_t buf_cap;    /* escaped / byte-mapped text */
    size_t *st;   size_t st_cap;     /* pre-token starts */
    size_t *ln;   size_t ln_cap;     /* pre-token lengths */
    uint32_t *cp; size_t cp_cap;     /* WPM code points */
} Work;

static void work_free(Work *w) {
    free(w->sym); free(w->heap.a); free(w->buf); free(w->st); free(w->ln); free(w->cp);
}

typedef struct { int *ids; int n, max, overflow; } Out;

static void out_push(Out *o, int id) {
    if (o->n < o->max) o->ids[o->n++] = id;
    else o->overflow = 1;
}

/* Appends s[0..n) to w->buf at *len. */
static int buf_put(Work *w, size_t *len, const char *s, size_t n) {
    if (grow((void **)&w->buf, &w->buf_cap, *len + n + 1, 1)) return -1;
    memcpy(w->buf + *len, s, n);
    *len += n;
    return 0;
}

/* Copies text into w->buf with ' ' -> U+2581, after an optional leading one. */
static int escape_spaces(Work *w, const char *text, size_t len, int prefix, size_t *out_len) {
    static const char SP[] = "\xE2\x96\x81";
    size_t n = 0;
    if (prefix && buf_put(w, &n, SP, 3)) return -1;
    for (size_t i = 0; i < len; i++)
        if (text[i] == ' ' ? buf_put(w, &n, SP, 3) : buf_put(w, &n, text + i, 1)) return -1;
    *out_len = n;
    return 0;
}

/* Splits text[0..len) into UTF-8 symbols, lengths from the lead byte only
 * and clamped to the text (llama.cpp unicode_len_utf8). */
static size_t split_symbols(Work *w, size_t len) {
    size_t n = 0;
    for (size_t off = 0; off < len;) {
        size_t l = tn_utf8_len((unsigned char)w->buf[off]);
        if (l > len - off) l = len - off;
        w->sym[n].off = off;
        w->sym[n].n = l;
        w->sym[n].prev = (int)n - 1;
        off += l;
        w->sym[n].next = off == len ? -1 : (int)n + 1;
        n++;
    }
    return n;
}

/* Emits a final symbol: its token, else one byte token per byte. */
static void emit_symbol(const Tokenizer *t, const char *text, const Sym *sm, int id, Out *o) {
    if (id >= 0) { out_push(o, id); return; }
    for (size_t j = 0; j < sm->n; j++) {
        int b = t->tables->byte_ids[(unsigned char)text[sm->off + j]];
        if (b >= 0) out_push(o, b);
    }
}

/* ── SentencePiece (llama.cpp llm_tokenizer_spm_session) ───────────────────
 * Symbols are UTF-8 characters; the adjacent pair whose concatenation is the
 * highest-scoring vocab entry merges first. A final symbol is either a vocab
 * entry or an unmerged character, which falls back to <0xHH> byte tokens. */

static int spm_add(const Tokenizer *t, Work *w, int l, int r) {
    if (l < 0 || r < 0) return 0;
    size_t sz = w->sym[l].n + w->sym[r].n;
    int id = tn_token_lookup(t->tables, t, w->buf + w->sym[l].off, sz);
    if (id < 0) return 0;
    Bigram b = { t->vocab_scores[id], 0, l, r, sz };
    return heap_push(&w->heap, b);
}

static int encode_spm(const Tokenizer *t, Work *w, const char *text, size_t len, int prefix, Out *o) {
    size_t n;
    if (escape_spaces(w, text, len, prefix, &n)) return -1;
    if (n == 0) return 0;
    if (grow((void **)&w->sym, &w->sym_cap, n, sizeof(Sym))) return -1;
    size_t ns = split_symbols(w, n);
    w->heap.n = 0;
    w->heap.spm = 1;
    for (size_t i = 1; i < ns; i++) if (spm_add(t, w, (int)i - 1, (int)i)) return -1;
    while (w->heap.n > 0) {
        Bigram b = heap_pop(&w->heap);
        Sym *l = &w->sym[b.left], *r = &w->sym[b.right];
        if (l->n == 0 || r->n == 0 || l->n + r->n != b.size) continue;   /* stale */
        l->n += r->n;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) w->sym[r->next].prev = b.left;
        if (spm_add(t, w, l->prev, b.left) || spm_add(t, w, b.left, l->next)) return -1;
    }
    for (int i = 0; i != -1; i = w->sym[i].next)
        emit_symbol(t, w->buf, &w->sym[i], tn_token_lookup(t->tables, t, w->buf + w->sym[i].off, w->sym[i].n), o);
    return 0;
}

/* ── BPE (llama.cpp llm_tokenizer_bpe_session) ─────────────────────────────
 * Pre-tokenize, map each pre-token's bytes through GPT-2's byte-to-unicode
 * table (byte_encode), then merge the adjacent pair with the lowest merge
 * rank first. */

static int bpe_add(const Tokenizer *t, Work *w, int l, int r) {
    if (l < 0 || r < 0) return 0;
    int res;
    int rank = tn_merge_rank(t->tables, w->sym[l].id, w->sym[r].id, &res);
    if (rank < 0) return 0;
    Bigram b = { 0.0f, rank, l, r, w->sym[l].n + w->sym[r].n };
    return heap_push(&w->heap, b);
}

static int all_newlines(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) if (s[i] != '\n') return 0;
    return 1;
}

/* One pre-token, already in w->buf[0..n). */
static int bpe_word(const Tokenizer *t, Work *w, size_t n, Out *o) {
    const struct TnTokTables *tb = t->tables;
    if (grow((void **)&w->sym, &w->sym_cap, n, sizeof(Sym))) return -1;
    int whole = (t->ignore_merges || (tb->newline_whole && all_newlines(w->buf, n)))
                ? tn_token_lookup(tb, t, w->buf, n) : -1;
    if (whole >= 0) { out_push(o, whole); return 0; }
    size_t ns = split_symbols(w, n);
    for (size_t i = 0; i < ns; i++) w->sym[i].id = tn_token_lookup(tb, t, w->buf + w->sym[i].off, w->sym[i].n);
    w->heap.n = 0;
    w->heap.spm = 0;
    for (size_t i = 1; i < ns; i++) if (bpe_add(t, w, (int)i - 1, (int)i)) return -1;
    while (w->heap.n > 0) {
        Bigram b = heap_pop(&w->heap);
        Sym *l = &w->sym[b.left], *r = &w->sym[b.right];
        if (l->n == 0 || r->n == 0 || l->n + r->n != b.size) continue;   /* stale */
        int res;
        tn_merge_rank(tb, l->id, r->id, &res);
        l->n += r->n;
        l->id = res;
        r->n = 0;
        l->next = r->next;
        if (r->next >= 0) w->sym[r->next].prev = b.left;
        if (bpe_add(t, w, l->prev, b.left) || bpe_add(t, w, b.left, l->next)) return -1;
    }
    for (int i = 0; i != -1; i = w->sym[i].next) emit_symbol(t, w->buf, &w->sym[i], w->sym[i].id, o);
    return 0;
}

/* One pre-token into w->buf as llama.cpp's unicode_regex_split returns it:
 * its code points re-encoded (a malformed byte becomes U+FFFD), then for
 * byte-level BPE each byte through the GPT-2 table. */
static int put_pretoken(const Tokenizer *t, Work *w, const char *p, size_t len, size_t *n) {
    size_t k = 0;
    for (size_t i = 0; i < len;) {
        /* at most 8 bytes per character: 4 UTF-8 bytes, each mapped to 2
         * (2026-11-10: 7 were reserved; "!" then emoji wrote past the end) */
        if (grow((void **)&w->buf, &w->buf_cap, k + 8, 1)) return -1;
        char u[4];
        size_t adv = 1;
        int ul = 1;
        u[0] = p[i];
        if ((unsigned char)p[i] >= 0x80) ul = tn_utf8_encode(tn_utf8_decode(p + i, len - i, &adv), u);
        i += adv;
        for (int j = 0; j < ul; j++) {
            unsigned char c = (unsigned char)u[j];
            if (!t->byte_encode) { w->buf[k++] = (char)c; continue; }
            w->buf[k++] = (char)g_byte_unicode[c].u0;
            if (g_byte_unicode[c].len == 2) w->buf[k++] = (char)g_byte_unicode[c].u1;
        }
    }
    *n = k;
    return 0;
}

/* prefix: a U+2581 before the text (davros-spm-bpe, at the start and after
 * a special, as an HF Prepend normalizer runs per segment). */
static int encode_bpe(const Tokenizer *t, Work *w, const char *text, size_t len, int prefix,
                      Out *o) {
    char *esc = NULL;
    if (t->escape_whitespace) {   /* gemma4: escape first, split the escaped text */
        size_t n;
        if (escape_spaces(w, text, len, prefix, &n)) return -1;
        esc = (char *)malloc(n + 1);
        if (!esc) return -1;
        memcpy(esc, w->buf, n);
        text = esc;
        len = n;
    }
    int rc = -1;
    if (grow((void **)&w->st, &w->st_cap, len + 1, sizeof(size_t)) ||
        grow((void **)&w->ln, &w->ln_cap, len + 1, sizeof(size_t))) goto done;
    int nf = pretokenize((PretokType)t->pretok_type, text, len, w->st, w->ln, (int)(len + 1));
    if (nf < 0) goto done;
    for (int f = 0; f < nf && !o->overflow; f++) {
        size_t n;
        if (put_pretoken(t, w, text + w->st[f], w->ln[f], &n)) goto done;
        if (n > 0 && bpe_word(t, w, n, o)) goto done;
    }
    rc = 0;
done:
    free(esc);
    return rc;
}

/* ── WordPiece (llama.cpp llm_tokenizer_wpm_session) ───────────────────── */

static int wpm_chinese(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) ||
           (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) ||
           (c >= 0x2B920 && c <= 0x2CEAF) ||   /* 0x2B820 in Unicode; 0x2B920 in HF and llama.cpp */
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

/* 1 if every character of s[0..n) is a token: then no greedy position in it
 * can fail (a match of a well-formed vocab entry ends on a character
 * boundary, so every position is one). */
static int wpm_chars_are_tokens(const Tokenizer *t, const char *s, size_t n) {
    for (size_t i = 0, l; i < n; i += l) {
        l = tn_utf8_len((unsigned char)s[i]);
        if (l > n - i || tn_token_lookup(t->tables, t, s + i, l) < 0) return 0;
    }
    return 1;
}

/* Greedy longest match of "▁" + word (w->buf[0..n)); [UNK] if any position fails. */
static void wpm_word(const Tokenizer *t, Work *w, size_t n, Out *o) {
    int start = o->n, overflow = o->overflow, checked = 0;
    for (size_t i = 0; i < n;) {
        /* Out of room: the word still shrinks to [UNK] if a later position
         * fails. If none can, the overflow is final: stop. */
        if (o->overflow && !checked) {
            checked = 1;
            if (wpm_chars_are_tokens(t, w->buf + i, n - i)) return;
        }
        size_t j = i + (size_t)t->max_token_len + 1 < n ? i + (size_t)t->max_token_len + 1 : n;
        int id = -1;
        for (; j > i; j--)
            if ((id = tn_token_lookup(t->tables, t, w->buf + i, j - i)) >= 0) break;
        if (id < 0) { o->n = start; o->overflow = overflow; break; }   /* discard the word, overflow included */
        out_push(o, id);
        i = j;
    }
    if (o->n == start && t->unk_token_id >= 0) out_push(o, t->unk_token_id);
}

static int encode_wpm(const Tokenizer *t, Work *w, const char *text, size_t len, Out *o) {
    static const char SP[] = "\xE2\x96\x81";
    size_t n = 0;
    int in_word = 0;
    for (size_t i = 0; i < len && !o->overflow;) {
        size_t adv;
        uint32_t c = tn_utf8_decode(text + i, len - i, &adv);
        i += adv;
        if (t->wpm_strip_accents) c = tn_uni_nfd_first(c);
        unsigned fl = tn_uni_flags(c);
        if (fl & TN_UNI_WHITESPACE) {
            if (in_word) { wpm_word(t, w, n, o); in_word = 0; }
            continue;
        }
        if (c == 0 || c == TN_UNI_REPLACEMENT || (fl & TN_UNI_CONTROL)) continue;
        if (t->wpm_strip_accents && (fl & TN_UNI_MARK)) continue;
        char u[4];
        int ul = tn_utf8_encode(t->wpm_lowercase ? tn_uni_tolower(c) : c, u);
        int alone = (fl & TN_UNI_PUNCT) || (c < 0x7F && (fl & TN_UNI_SYMBOL)) || wpm_chinese(c);
        if (alone && in_word) { wpm_word(t, w, n, o); in_word = 0; }
        if (!in_word) { n = 0; if (buf_put(w, &n, SP, 3)) return -1; in_word = 1; }
        if (buf_put(w, &n, u, (size_t)ul)) return -1;
        if (alone) { wpm_word(t, w, n, o); in_word = 0; }
    }
    if (in_word) wpm_word(t, w, n, o);
    return 0;
}

/* 1 if the character s[0..n) of the BPE working text ends up in some
 * token: it is one, or one of its bytes has a byte token (emit_symbol). */
static int char_has_token(const Tokenizer *t, const char *s, size_t n) {
    if (tn_token_lookup(t->tables, t, s, n) >= 0) return 1;
    for (size_t i = 0; i < n; i++)
        if (t->tables->byte_ids[(unsigned char)s[i]] >= 0) return 1;
    return 0;
}

/* Count of input bytes that each end up in a token (llama.cpp drops a
 * character with neither a token nor byte tokens: 0x04 in SmolLM2). A token
 * covers at most max_token_len of them, so the fragment needs at least
 * count / max_token_len tokens. Undercounting only weakens that bound, so
 * WordPiece (drops whitespace, lowercases) and vocabularies with a merge
 * whose result is no token count nothing. */
static size_t kept_bytes(const Tokenizer *t, const char *text, size_t len) {
    static const char SP[] = "\xE2\x96\x81", FFFD[] = "\xEF\xBF\xBD";
    const struct TnTokTables *tb = t->tables;
    if (t->vocab_type == TN_VOCAB_WPM || t->vocab_type == TN_VOCAB_UGM ||
        t->vocab_type == TN_VOCAB_RWKV || tb->merge_partial)
        return 0;
    int spm = t->vocab_type == TN_VOCAB_SPM, bytelevel = !spm && t->byte_encode;
    unsigned char keep[256];
    for (int b = 0; b < 256; b++) {
        char c = (char)b, m[2] = { (char)g_byte_unicode[b].u0, (char)g_byte_unicode[b].u1 };
        if (bytelevel) keep[b] = (unsigned char)char_has_token(t, m, (size_t)g_byte_unicode[b].len);
        else if (spm) keep[b] = tb->byte_ids[b] >= 0;   /* a symbol may span a malformed lead and this byte */
        else keep[b] = tb->byte_ids[b] >= 0 || (b < 0x80 && tn_token_lookup(tb, t, &c, 1) >= 0);
    }
    if (spm) keep[' '] = keep[0xE2] | keep[0x96] | keep[0x81];   /* U+2581 */
    else if (t->escape_whitespace) keep[' '] = (unsigned char)char_has_token(t, SP, 3);
    if (!spm) {   /* BPE: a malformed byte becomes U+FFFD; C0, C1, F5-FF always are */
        int fffd = keep[0xEF] | keep[0xBF] | keep[0xBD] | (!bytelevel && tn_token_lookup(tb, t, FFFD, 3) >= 0);
        for (int b = 0x80; b < 0x100; b++)
            keep[b] = (unsigned char)(fffd && (keep[b] || b == 0xC0 || b == 0xC1 || b >= 0xF5));
    }
    size_t k = 0;
    for (size_t i = 0; i < len; i++) k += keep[(unsigned char)text[i]];
    return k;
}

/* One fragment of plain text; *prev_special tracks llama.cpp's
 * is_prev_special (SentencePiece adds its space prefix after a special). */
static int encode_fragment(Tokenizer *t, Work *w, const char *text, size_t len, int *prev_special, Out *o) {
    int rc;
    if (!t->tables) {
        int k = tokenizer_encode_pretokenized(t, text, len, o->ids + o->n, o->max - o->n);
        if (k < 0) return -1;
        o->n += k;
        return 0;
    }
    /* Refuse a fragment whose tokens cannot fit before encoding it:
     * SentencePiece encodes the whole text as one fragment, and its work
     * memory grows with the text, not with max_tokens. */
    size_t room = (size_t)(o->max - o->n), mt = t->max_token_len > 0 ? (size_t)t->max_token_len : 1;
    if (len / mt > room && kept_bytes(t, text, len) / mt > room) {
        o->overflow = 1;
        return -1;
    }
    switch (t->vocab_type) {
    case TN_VOCAB_SPM: rc = encode_spm(t, w, text, len, t->add_space_prefix && *prev_special, o); break;
    case TN_VOCAB_WPM: rc = encode_wpm(t, w, text, len, o); break;
    case TN_VOCAB_UGM: {
        const int k = tn_ugm_encode(t, text, len, o->ids + o->n, o->max - o->n, &o->overflow);
        rc = k < 0 ? -1 : 0;
        if (k > 0) o->n += k;
        break;
    }
    case TN_VOCAB_RWKV:
        o->n += tn_rwkv_encode(t, text, len, o->ids + o->n, o->max - o->n, &o->overflow);
        rc = 0;
        break;
    default: rc = encode_bpe(t, w, text, len, t->prepend_space && *prev_special, o); break;
    }
    *prev_special = 0;
    return (rc < 0 || o->overflow) ? -1 : 0;
}

/* Pre-tokenize (GGUF tokenizer.ggml.pre — see tokenizer/pretokenize.h), then
 * run BPE inside each fragment, as llama.cpp does. 2026-10-18: segments used
 * to be merged whole, so BPE crossed word/digit/punctuation boundaries the
 * model never saw ("?\n\n" as one token instead of "?", "\n", "\n").
 * Legacy .bin tokenizers only since 2026-11-10 (GGUF vocabularies use the
 * encoders above). */
static int tokenizer_encode_pretokenized(Tokenizer *t, const char *text, size_t len,
                                         int *tokens, int max_tokens) {
    if (t->pretok_type == PRETOK_NONE)
        return tokenizer_encode_segment(t, text, len, tokens, max_tokens);
    size_t *starts = (size_t *)malloc((len + 1) * sizeof(size_t));
    size_t *lens = (size_t *)malloc((len + 1) * sizeof(size_t));
    if (!starts || !lens) { free(starts); free(lens); return -1; }
    int nf = pretokenize((PretokType)t->pretok_type, text, len, starts, lens, (int)(len + 1));
    int n = 0;
    for (int i = 0; nf > 0 && i < nf; i++) {
        int k = tokenizer_encode_segment(t, text + starts[i], lens[i], tokens + n, max_tokens - n);
        if (k < 0) { n = -1; break; }
        n += k;
    }
    free(starts);
    free(lens);
    return nf < 0 ? -1 : n;
}

static int is_ascii_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

int tokenizer_encode(Tokenizer *t, const char *text, size_t prompt_len, int *tokens, int max_tokens) {
    if (!text || !tokens || max_tokens <= 0) return -1;
    if (!t || !t->vocab) return -1;

    /* 2026-10-22: the old injection guard (reject any "<|" that is not a
     * known special) is gone. Untrusted text is now neutralised before it
     * enters a prompt (tokenizer_neutralize_control), so its control-token
     * strings arrive here as placeholders that can only become plain text.
     * Text reaching here unneutralised is trusted (chat template, operator
     * prompt); an unknown "<|...|>" in it is ordinary text. */
    Work w;
    memset(&w, 0, sizeof(w));
    Out o = { tokens, 0, max_tokens, 0 };
    int prev_special = 1;   /* the text start counts as after a special (llama.cpp) */
    int rc = 0;
    size_t pos = 0;
    while (pos < prompt_len && rc == 0) {
        /* A neutralised control token: its characters, as plain text. */
        int ph = placeholder_at(t, text, pos, prompt_len);
        if (ph >= 0) {
            const char *lit = special_literal(t, ph);
            rc = encode_fragment(t, &w, lit, strlen(lit), &prev_special, &o);
            pos += 4;
            continue;
        }
        /* Try to match a special token at current position */
        int sp_id = -1, sp_i = -1;
        size_t sp_len = match_special_token(t, text, pos, prompt_len, &sp_id, &sp_i);
        if (sp_len > 0 && sp_id >= 0) {
            out_push(&o, sp_id);
            if (o.overflow) rc = -1;
            pos += sp_len;
            prev_special = 1;
            /* RSTRIP specials (phi-3) swallow the whitespace after them */
            if (sp_i >= 0 && t->tables && t->tables->spec_rstrip && t->tables->spec_rstrip[sp_i])
                while (pos < prompt_len && is_ascii_space(text[pos])) pos++;
            continue;
        }
        /* Accumulate plain text until the next special token boundary */
        size_t seg_start = pos;
        while (pos < prompt_len) {
            int dummy;
            if (placeholder_at(t, text, pos, prompt_len) >= 0) break;
            if (match_special_token(t, text, pos, prompt_len, &dummy, NULL) > 0) break;
            pos++;
        }
        if (pos > seg_start)
            rc = encode_fragment(t, &w, text + seg_start, pos - seg_start, &prev_special, &o);
    }
    work_free(&w);
    return rc < 0 ? -1 : o.n;
}

/* Byte-level BPE encoder for a plain text segment (no special tokens). */
static int tokenizer_encode_segment(Tokenizer *t, const char *text, size_t prompt_len,
                                    int *tokens, int max_tokens) {
    /* Step 1: Encode each byte of the input as an initial single-byte token.
     *
     * GPT-2 / Llama-3 tokenizers use a byte-level BPE scheme: every raw input
     * byte is mapped to a Unicode character via g_byte_unicode[] before being
     * looked up in the vocabulary.  The most common case is ASCII space (0x20)
     * which maps to Ġ (U+0120, UTF-8: 0xC4 0xA0).  Without this mapping the
     * raw space character ' ' is not present in the vocab, causing all
     * post-space tokens to encode incorrectly, which corrupts inference output.
     */
    int n_tokens = 0;
    for (size_t i = 0; i < prompt_len; i++) {
        unsigned char c = (unsigned char)text[i];

        /* Apply the GPT-2 byte-to-unicode mapping for this byte */
        char mapped[5];
        int mlen = g_byte_unicode[c].len;
        mapped[0] = (char)g_byte_unicode[c].u0;
        mapped[1] = (char)g_byte_unicode[c].u1;
        mapped[2] = (char)g_byte_unicode[c].u2;
        mapped[3] = (char)g_byte_unicode[c].u3;
        mapped[mlen] = '\0';

        int id = tokenizer_lookup(t, mapped);
        if (id == -1) {
            /* Unknown byte — try <unk> */
            id = tokenizer_lookup(t, "<unk>");
            if (id == -1) id = 0; /* fallback to token 0 */
        }
        if (n_tokens >= max_tokens) return -1;
        tokens[n_tokens++] = id;
    }

    /* Step 2: Iterative BPE merge loop.
     * Repeatedly find the adjacent pair with the highest merge score,
     * merge them into a single token, and repeat until no merges are possible. */
    char *merge_buf = (char *)malloc((size_t)t->max_token_len * 2 + 2);
    if (!merge_buf) return -1;

    for (;;) {
        float best_score = -1e10f;
        int best_idx = -1;
        int best_id = -1;

        /* Scan all adjacent pairs */
        for (int i = 0; i < n_tokens - 1; i++) {
            /* Concatenate tokens[i] + tokens[i+1] */
            int len1 = (int)strlen(t->vocab[tokens[i]]);
            int len2 = (int)strlen(t->vocab[tokens[i + 1]]);
            if (len1 + len2 > t->max_token_len * 2) continue;

            memcpy(merge_buf, t->vocab[tokens[i]], (size_t)len1);
            memcpy(merge_buf + len1, t->vocab[tokens[i + 1]], (size_t)len2);
            merge_buf[len1 + len2] = '\0';

            /* Look up merged string */
            int id = tokenizer_lookup(t, merge_buf);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_idx = i;
                best_id = id;
            }
        }

        if (best_idx == -1) break; /* No more merges possible */

        /* Merge: replace tokens[best_idx] with merged token,
         * shift remaining tokens left by one */
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < n_tokens - 1; i++) {
            tokens[i] = tokens[i + 1];
        }
        n_tokens--;
    }

    free(merge_buf);
    return n_tokens;
}
