// moe_mm.comp's and moe_mv.comp's weight load (2026-12-03): 8 consecutive elements e0 ..
// e0 + 7 of weight row j of the expert at w, dequantized, as two vec4. One function for both
// kernels so a pick's weights are the same values in each (5-113: the same bits). Needs the
// push block's n, d and wtype (p.n, p.d, p.wtype) and kquant.glsl.
void load_w8(uint64_t w, uint j, uint e0, out vec4 wa, out vec4 wb) {
    if (p.wtype >= 3) {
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
