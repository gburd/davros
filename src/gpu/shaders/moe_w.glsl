// moe_mm.comp's and moe_mv.comp's weight load (2026-12-03): 8 consecutive elements e0 ..
// e0 + 7 of weight row j of the expert at w, dequantized, as two vec4. One function for both
// kernels so a pick's weights are the same values in each (5-113: the same bits). Needs the
// push block's n, d and wtype (p.n, p.d, p.wtype) and kquant.glsl. wtype 8 (vk_model.c's
// WT_MXFP4, GPT-OSS's experts, 2026-12-09) holds GGUF's 17-byte blocks of 32 as two planes
// (vk_model.c's mxfp4_planes_to, 2026-12-10): block b of row j's 16 bytes of E2M1 codes at
// (j * n / 32 + b) * 16, then after all d rows' codes its E8M0 exponent e at j * n / 32 + b.
// Element i of a block sits in code byte i % 16's low (i < 16) or high nibble, so e0's 8
// elements are one aligned 8-byte read; weight = kvalues[code] * 2^(e - 128) (mxfp4_dot.c's
// tn_e8m0_half_to_f32, doubled E2M1 values). The magnitudes 0, 1, 2, 3, 4, 6, 8 and 12 come
// from FP4_MAG's nibbles rather than an indexed table, which a driver may put in scratch.
#define FP4_MAG 0xC8643210u
float e8m0_half(uint e) {
    return uintBitsToFloat(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}
float fp4(uint code, float s) {
    int m = int((FP4_MAG >> ((code & 7u) * 4u)) & 15u);
    return float((code & 8u) != 0u ? -m : m) * s;
}
void load_w8(uint64_t w, uint j, uint e0, out vec4 wa, out vec4 wb) {
    if (p.wtype == 8u) {
        uint nb = p.n / 32u, o = e0 % 32u;
        uint64_t bi = uint64_t(j) * nb + e0 / 32u;
        uvec2 q = U2Buf(w + bi * 16u + o % 16u).v[0];
        float s = e8m0_half(uint(U8Buf(w + uint64_t(p.d) * nb * 16u + bi).v[0]));
        uint hi = o >= 16u ? 4u : 0u;
        q = (q >> hi) & 0x0F0F0F0Fu;
        wa = vec4(fp4(q.x & 15u, s), fp4((q.x >> 8) & 15u, s), fp4((q.x >> 16) & 15u, s),
                  fp4(q.x >> 24, s));
        wb = vec4(fp4(q.y & 15u, s), fp4((q.y >> 8) & 15u, s), fp4((q.y >> 16) & 15u, s),
                  fp4(q.y >> 24, s));
    } else if (p.wtype >= 3) {
        vec4 o[4];
        kq_load16(w, p.wtype, p.n, p.d, j, e0 & ~15u, o);
        wa = (e0 & 8u) != 0u ? o[2] : o[0]; wb = (e0 & 8u) != 0u ? o[3] : o[1];
    } else if (p.wtype == 2) {
        uvec2 q = U2Buf(w + uint64_t(j) * p.n + e0).v[0];
        uint64_t sa = w + uint64_t(p.d) * p.n + (uint64_t(j) * (p.n / 32u) + e0 / 32u) * 2u;
        float s = float(F16Buf(sa).v[0]);
        wa = s * i8x4(q.x); wb = s * i8x4(q.y);
    } else if (p.wtype == 1) {
        uvec4 q = U4Buf(w + (uint64_t(j) * p.n + e0) * 2u).v[0];
        wa = vec4(unpackHalf2x16(q.x), unpackHalf2x16(q.y));
        wb = vec4(unpackHalf2x16(q.z), unpackHalf2x16(q.w));
    } else {
        V4Buf W = V4Buf(w + (uint64_t(j) * p.n + e0) * 4u);
        wa = W.v[0]; wb = W.v[1];
    }
}
