// Decode GEMV for FP8 E4M3 weights, row-major [N,K], per-tensor scale (Mamba in/out_proj,
// attention q/k/v/o, lm_head). NEON + FEAT_FHM (fmlal: fp16 x fp16 -> fp32 accumulate).
//
// void nm5_gemv_fp8(const uint8_t *W, const uint16_t *xh, float scale, float *y,
//                   size_t N, size_t K, int acc)       N % 4 == 0, K % 32 == 0
//   y[n] (+)= scale * sum_k e4m3(W[n,k]) * xh[k]     (xh = fp16 activations)
//
// e4m3 -> fp16 bits without tables: h = ((b<<8) >>arith 1) & ~0x4000 gives sign at bit 15 and
// exp/mantissa at bits 7..13, i.e. the fp16 value e4m3(b) * 2^-8 exactly (subnormals included,
// min 2^-17 > fp16 min subnormal). The 2^8 is folded into `scale`. NaN (0x7f) is not handled.
// 4 rows per pass share the x loads; 2 accumulators per row hide fmlal latency.
.text
.p2align 4

.macro CVT16 src, lo, hi
    sshr    v\hi\().16b, v\src\().16b, #1        // s s b6..b1
    shl     v\lo\().16b, v\src\().16b, #7        // b0 0000000
    and     v\hi\().16b, v\hi\().16b, v15.16b    // clear bit 6 -> fp16 high byte
    zip2    v\src\().16b, v\lo\().16b, v\hi\().16b // weights 8..15 (src is dead after this)
    zip1    v\lo\().16b, v\lo\().16b, v\hi\().16b  // weights 0..7
.endm
.macro MAC lo, hi, a, b, xa, xb
    fmlal   v\a\().4s, v\lo\().4h, v\xa\().4h
    fmlal2  v\b\().4s, v\lo\().4h, v\xa\().4h
    fmlal   v\a\().4s, v\hi\().4h, v\xb\().4h
    fmlal2  v\b\().4s, v\hi\().4h, v\xb\().4h
.endm

.globl _nm5_gemv_fp8
_nm5_gemv_fp8:
    cbz     x3, 9f
    mov     x15, x5                         // acc
    mov     x13, x2                         // y
    mov     x14, x3                         // N
    mov     x5, x4                          // K
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    mov     w9, #0x43800000                 // 256.0f
    fmov    s1, w9
    fmul    s31, s0, s1                     // v31.s[0] = scale * 256
    movi    v15.16b, #0xbf
1:  // 4-row pass
    add     x6, x0, x5
    add     x7, x6, x5
    add     x8, x7, x5
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    mov     x10, x1
    lsr     x11, x5, #5
    mov     x12, x0
2:  ldp     q16, q17, [x10], #64            // x[k..k+15], x[k+16..k+31] -> q16,q17 / q18,q19
    ldp     q18, q19, [x10, #-32]
    ldp     q20, q21, [x12], #32
    ldp     q22, q23, [x6], #32
    ldp     q24, q25, [x7], #32
    ldp     q26, q27, [x8], #32
    prfm    pldl1strm, [x12, #1024]
    prfm    pldl1strm, [x6, #1024]
    prfm    pldl1strm, [x7, #1024]
    prfm    pldl1strm, [x8, #1024]
    CVT16   20, 28, 29
    CVT16   22, 30, 8
    MAC     28, 20, 0, 1, 16, 17
    CVT16   24, 9, 10
    MAC     30, 22, 2, 3, 16, 17
    CVT16   26, 11, 12
    MAC     9, 24, 4, 5, 16, 17
    CVT16   21, 28, 29
    MAC     11, 26, 6, 7, 16, 17
    CVT16   23, 30, 8
    MAC     28, 21, 0, 1, 18, 19
    CVT16   25, 9, 10
    MAC     30, 23, 2, 3, 18, 19
    CVT16   27, 11, 12
    MAC     9, 25, 4, 5, 18, 19
    MAC     11, 27, 6, 7, 18, 19
    subs    x11, x11, #1
    b.ne    2b
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v0.4s, v0.4s, v2.4s
    faddp   v4.4s, v4.4s, v6.4s
    faddp   v0.4s, v0.4s, v4.4s
    fmul    v0.4s, v0.4s, v31.s[0]
3:  cbz     x15, 4f
    ldr     q1, [x13]
    fadd    v0.4s, v0.4s, v1.4s
4:  str     q0, [x13], #16
    mov     x0, x8                          // x8 ended at row 3 end = next pass
    subs    x14, x14, #4
    b.ne    1b
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8,  d9,  [sp], #64
9:  ret
