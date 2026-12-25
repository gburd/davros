// Shared declarations for davros compute shaders (2026-11-11).
// Buffers are reached by device address (GL_EXT_buffer_reference) taken from
// push constants: no descriptor sets.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buf { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16Buf { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8Buf  { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8Buf  { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16Buf { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32Buf { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U2Buf  { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer U4Buf { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4Buf { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer H4Buf { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf { uint v[]; };

// Four signed bytes of u as floats.
vec4 i8x4(uint u) {
    int i = int(u);
    return vec4(bitfieldExtract(i, 0, 8), bitfieldExtract(i, 8, 8), bitfieldExtract(i, 16, 8),
                bitfieldExtract(i, 24, 8));
}

// The KV cache's element kind, a specialization constant of the caller
// (KVT): F32, F16 (2026-11-15), or Q8 (2026-11-29): int8 codes with one f16
// scale per 32 elements along the head width, the scales in a buffer of
// their own (kcs, vcs) at element index / 32. Per (slot, layer, KV head),
// K codes are [hd / 4][pos] groups of four and K scales [hd / 32][pos]; V
// codes [pos][hd / 4] groups of four and V scales [pos][hd / 32].
const uint KV_F32 = 0u, KV_F16 = 1u, KV_Q8 = 2u;

// Bytes per element of the code (or value) buffers.
uint64_t kv_esz(uint kvt) { return kvt == KV_F32 ? 4ul : kvt == KV_F16 ? 2ul : 1ul; }

// Group of four elements i at base (F16 or F32): the KV layouts' unit.
vec4 kv_load4(uint64_t base, uint i, bool f16) {
    if (f16) return vec4(H4Buf(base).v[i]);
    return V4Buf(base).v[i];
}

// K of one head: dims 4 d4 .. 4 d4 + 3 at position pos. kb and ksb: the
// head's code and scale addresses (ksb unused unless Q8).
vec4 kv_k4(uint64_t kb, uint64_t ksb, uint d4, uint pos, uint max_seq, uint kvt) {
    if (kvt == KV_Q8)
        return i8x4(U32Buf(kb).v[d4 * max_seq + pos]) *
               float(F16Buf(ksb).v[(d4 / 8u) * max_seq + pos]);
    return kv_load4(kb, d4 * max_seq + pos, kvt == KV_F16);
}

// V of one head, the same four dims at position pos (h4 = hd / 4).
vec4 kv_v4(uint64_t vb, uint64_t vsb, uint d4, uint pos, uint h4, uint kvt) {
    if (kvt == KV_Q8)
        return i8x4(U32Buf(vb).v[pos * h4 + d4]) * float(F16Buf(vsb).v[pos * (h4 / 8u) + d4 / 8u]);
    return kv_load4(vb, pos * h4 + d4, kvt == KV_F16);
}

layout(constant_id = 0) const uint LOCAL = 256;

// KV blocks (docs/design/gpu-paged-kv.md): position t of a row's sequence
// is in block kv_block(tbl, r, t), at t % KV_BS inside it. A head's region
// of a block starts at element kv_head_base(...): K inside it is
// [hd / 4][KV_BS][4], V [KV_BS][hd], so kv_k4 and kv_v4 take KV_BS as
// the region's length. tbl: the step's tables (vk_model.c stage_tables):
// int r holds row r's offset to its entries, relative to r.
#define KV_BS 16u
#define KV_BS_SHIFT 4u
uint kv_block(uint64_t tbl, uint r, uint t) {
    I32Buf T = I32Buf(tbl);
    return uint(T.v[r + uint(T.v[r]) + (t >> KV_BS_SHIFT)]);
}
uint64_t kv_head_base(uint blk, uint pos_elems, uint kv_ofs, uint h, uint hd) {
    return (uint64_t(blk) * pos_elems + kv_ofs + h * hd) * KV_BS;
}

// A KV array in several buffers (vk_model.c kv_split; the KV shaders' KV_SPLIT spec constant,
// passed as split): split 0, the array is one buffer and a is its address; split s > 0, it is
// buffers of 2^(s - 1) blocks each and a is the address of their addresses, in block order.
// Block blk is then block kv_local(blk) of buffer kv_buf(a, blk): kv_head_base takes the
// local block, and the offset it gives is from kv_buf's address.
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf { uint64_t v[]; };
uint kv_local(uint blk, uint split) {
    if (split == 0u) return blk;
    return blk & ((1u << (split - 1u)) - 1u);
}
uint64_t kv_buf(uint64_t a, uint blk, uint split) {
    if (split == 0u) return a;
    return U64Buf(a).v[blk >> (split - 1u)];
}

// Workgroup-wide sum / max of v (every invocation gets the result). One
// partial per subgroup goes to shared memory; every invocation then adds
// all partials (gl_NumSubgroups <= 64: a 256-wide group with subgroups of 4
// or more). 2026-11-11: reading only partial [gl_SubgroupInvocationID] lost
// the partials past the subgroup size (32 partials, subgroups of 8 on
// llvmpipe).
shared float red_tmp[64];
float wg_sum(float v) {
    float s = subgroupAdd(v);
    if (gl_NumSubgroups == 1) return s;
    if (subgroupElect()) red_tmp[gl_SubgroupID] = s;
    barrier();
    float t = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) t += red_tmp[i];
    barrier();
    return t;
}
float wg_max(float v) {
    float s = subgroupMax(v);
    if (gl_NumSubgroups == 1) return s;
    if (subgroupElect()) red_tmp[gl_SubgroupID] = s;
    barrier();
    float t = -3.402823e38;
    for (uint i = 0; i < gl_NumSubgroups; i++) t = max(t, red_tmp[i]);
    barrier();
    return t;
}
