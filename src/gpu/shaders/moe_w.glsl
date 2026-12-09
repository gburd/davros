// moe_mm.comp's and moe_mv.comp's weight load (2026-12-03): 8 consecutive elements e0 ..
// e0 + 7 of weight row j of the expert at w, dequantized, as two vec4. One function for both
// kernels so a pick's weights are the same values in each (5-113: the same bits). Needs the
// push block's n, d and wtype (p.n, p.d, p.wtype) and kquant.glsl. wtype 8 (vk_model.c's
// WT_MXFP4, GPT-OSS's experts, 2026-12-09): the GGUF blocks unchanged, 17 bytes per 32: an
// E8M0 exponent e, then 16 bytes of E2M1 codes, element i of the block in byte 1 + i % 16's low
// (i < 16) or high nibble; weight = kvalues[code] * 2^(e - 128) (mxfp4_dot.c's
// tn_e8m0_half_to_f32, doubled E2M1 values).
const float FP4[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                                0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
float e8m0_half(uint e) {
    return uintBitsToFloat(e < 2u ? 0x00200000u << e : (e - 1u) << 23);
}
void load_w8(uint64_t w, uint j, uint e0, out vec4 wa, out vec4 wb) {
    if (p.wtype == 8u) {
        uint64_t blk = w + (uint64_t(j) * (p.n / 32u) + e0 / 32u) * 17u;
        float s = e8m0_half(uint(U8Buf(blk).v[0]));
        uint o = e0 % 32u, hi = o >= 16u ? 4u : 0u, b0 = 1u + o % 16u;
        float v[8];
        [[unroll]] for (uint c = 0; c < 8u; c++)
            v[c] = FP4[(uint(U8Buf(blk + b0 + c).v[0]) >> hi) & 15u] * s;
        wa = vec4(v[0], v[1], v[2], v[3]); wb = vec4(v[4], v[5], v[6], v[7]);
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
