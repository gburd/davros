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

// The KV cache holds F16 or F32 elements (2026-11-15; f16 is a
// specialization constant of the caller). base: byte address of element
// 0; i: index of a group of four consecutive elements.
vec4 kv_load4(uint64_t base, uint i, bool f16) {
    if (f16) return vec4(H4Buf(base).v[i]);
    return V4Buf(base).v[i];
}

// Four signed bytes of u as floats.
vec4 i8x4(uint u) {
    int i = int(u);
    return vec4(bitfieldExtract(i, 0, 8), bitfieldExtract(i, 8, 8), bitfieldExtract(i, 16, 8), bitfieldExtract(i, 24, 8));
}

layout(constant_id = 0) const uint LOCAL = 256;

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

// Trellis codes (quant/trellis.h): the 12-bit state at bit s of the 64-bit
// window hi:lo, in 32-bit operations (GPUs without native 64-bit integers,
// e.g. NVIDIA Pascal, emulate a uint64 shift with several instructions).
uint tr_state_at(uint lo, uint hi, uint s) {
    uint v = s >= 32u ? hi >> (s - 32u) : (s == 0u ? lo : (lo >> s) | (hi << (32u - s)));
    return v & 4095u;
}
