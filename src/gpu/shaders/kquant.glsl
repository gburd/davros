// K-quant weights for the matmul kernels (2026-11-19): 16 consecutive
// elements of weight row j as four vec4, dequantized. Layouts as
// vk_model.c uploads them, for rows of n elements (n % 256 == 0), d rows:
//   WT_Q4K (3): the GGUF Q4_K blocks unchanged, 144 bytes per 256 elements
//     (d, dmin f16; 12 bytes of 6-bit scales and mins; 128 bytes of 4-bit
//     quants: chunk q of 64 elements is low nibbles then high nibbles of
//     bytes 32q .. 32q + 31).
//   WT_Q6K (4): Q6_K split in two planes, so every load is aligned: first
//     [d][n / 256] blocks of 192 bytes (ql 128, qh 64, as in GGUF), then
//     [d][n / 256] blocks of 20 bytes (16 int8 scales, f32 d).
//   WT_TERN (6, 2026-12-02): BitNet ternary rows (core/unpack.h's packing: 2 bits a
//     weight, weight k of a row at bits 2 (k % 4) of byte k / 4, codes 0 = -1,
//     1 = 0, 2 = +1), each row padded to n / 4 bytes rounded up to 16, then
//     the tensor's f32 scale. n % 16 == 0.
//   WT_Q5K (7, 2026-12-03; matmul_kq_cm, matvec_kq5 and, for routed experts,
//     kq_load16): the GGUF Q5_K blocks unchanged, 176 bytes per 256 elements (d,
//     dmin f16; Q4_K's 12 bytes of 6-bit scales and mins; 32 bytes of high bits, bit 2q
//     (low nibbles) and 2q + 1 (high nibbles) of byte l for element l of chunk q; 128 bytes
//     of low nibbles as Q4_K's).
// e is a multiple of 16.

vec4 u8x4(uint u) {
    return vec4(float(u & 0xffu), float((u >> 8) & 0xffu), float((u >> 16) & 0xffu), float(u >> 24));
}

// Byte i (0..11) of a Q4_K block's scales, held in words 1..3 of its header.
uint q4k_byte(uvec4 h, uint i) {
    uint w = i < 4u ? h.y : i < 8u ? h.z : h.w;
    return (w >> (8u * (i & 3u))) & 0xffu;
}

// A ternary code's value: 0, 1, 2 -> -1, 0, +1 (3, never written, reads as +2).
vec4 tern4(uint b) {
    uvec4 c = (uvec4(b) >> uvec4(0u, 2u, 4u, 6u)) & 3u;
    return vec4(c) - 1.0;
}

void kq_load16(uint64_t w, uint wtype, uint n, uint d, uint j, uint e, out vec4 o[4]) {
    if (wtype == 6u) {
        uint64_t rb = uint64_t((n / 4u + 15u) & ~15u);
        uint q = U32Buf(w + uint64_t(j) * rb + e / 4u).v[0];
        float s = F32Buf(w + uint64_t(d) * rb).v[0];
        o[0] = s * tern4(q & 0xffu); o[1] = s * tern4((q >> 8) & 0xffu);
        o[2] = s * tern4((q >> 16) & 0xffu); o[3] = s * tern4(q >> 24);
        return;
    }
    uint nb = n / 256u, b = e / 256u, r = e % 256u;
    uint64_t blk = uint64_t(j) * nb + b;
    if (wtype == 3u || wtype == 7u) {
        bool q5 = wtype == 7u;
        uint64_t a = w + blk * (q5 ? 176u : 144u);
        uvec4 h = U4Buf(a).v[0];
        vec2 dm = unpackHalf2x16(h.x);
        uint q = r / 64u, hi = (r / 32u) & 1u, l0 = r % 32u, sb = 2u * q + hi;
        uint sc, mn;
        if (sb < 4u) {
            sc = q4k_byte(h, sb) & 63u;
            mn = q4k_byte(h, sb + 4u) & 63u;
        } else {
            sc = (q4k_byte(h, sb + 4u) & 15u) | ((q4k_byte(h, sb - 4u) >> 6) << 4);
            mn = (q4k_byte(h, sb + 4u) >> 4) | ((q4k_byte(h, sb) >> 6) << 4);
        }
        float s = dm.x * float(sc), m = dm.y * float(mn);
        uvec4 qs = U4Buf(a + (q5 ? 48u : 16u) + 32u * q + l0).v[0];
        uint sh = 4u * hi;
        // Q5_K: bit 2q + hi of qh[l] on top of each nibble.
        uvec4 fb = uvec4(0u);
        if (q5) fb = ((U4Buf(a + 16u + l0).v[0] >> (2u * q + hi)) & 0x01010101u) << 4;
        o[0] = s * u8x4(((qs.x >> sh) & 0x0f0f0f0fu) | fb.x) - m;
        o[1] = s * u8x4(((qs.y >> sh) & 0x0f0f0f0fu) | fb.y) - m;
        o[2] = s * u8x4(((qs.z >> sh) & 0x0f0f0f0fu) | fb.z) - m;
        o[3] = s * u8x4(((qs.w >> sh) & 0x0f0f0f0fu) | fb.w) - m;
    } else {
        uint64_t a = w + blk * 192u;
        uint64_t sb = w + uint64_t(d) * nb * 192u + blk * 20u;
        uint nn = r / 128u, k = (r / 32u) & 3u, l0 = r % 32u;
        uvec4 ql = U4Buf(a + 64u * nn + 32u * (k & 1u) + l0).v[0];
        uvec4 qh = U4Buf(a + 128u + 32u * nn + l0).v[0];
        uint shl = 4u * (k >> 1), shh = 2u * k;
        int sci = int(I8Buf(sb).v[8u * nn + l0 / 16u + 2u * k]);
        float s = F32Buf(sb + 16u).v[0] * float(sci);
        o[0] = s * (u8x4(((ql.x >> shl) & 0x0f0f0f0fu) | (((qh.x >> shh) & 0x03030303u) << 4)) - 32.0);
        o[1] = s * (u8x4(((ql.y >> shl) & 0x0f0f0f0fu) | (((qh.y >> shh) & 0x03030303u) << 4)) - 32.0);
        o[2] = s * (u8x4(((ql.z >> shl) & 0x0f0f0f0fu) | (((qh.z >> shh) & 0x03030303u) << 4)) - 32.0);
        o[3] = s * (u8x4(((ql.w >> shl) & 0x0f0f0f0fu) | (((qh.w >> shh) & 0x03030303u) << 4)) - 32.0);
    }
}
