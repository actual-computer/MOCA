// Decode GEMV for BF16 weights, row-major [N,K] (latent fc1/fc2, router gate, MTP). NEON + BF16.
//
// void nm5_gemv_bf16(const uint16_t *W, const uint16_t *xb, float scale, float *y,
//                    size_t N, size_t K, int acc)        N % 4 == 0, K % 32 == 0
//   y[n] (+)= scale * sum_k W[n,k] * xb[k]      xb = bf16 activations (nm5_f32_to_bf16)
// bfmlalb/bfmlalt: exact bf16 products, fp32 accumulate (even / odd lanes).
.text
.p2align 4
.macro MACB w, a, b, x
    bfmlalb v\a\().4s, v\w\().8h, v\x\().8h
    bfmlalt v\b\().4s, v\w\().8h, v\x\().8h
.endm
.globl _nm5_gemv_bf16
_nm5_gemv_bf16:
    cbz     x3, 9f
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    mov     v31.16b, v0.16b                 // scale
    mov     x15, x5                         // acc
    mov     x13, x2                         // y
    mov     x14, x3                         // N
    lsl     x5, x4, #1                      // row bytes
1:  add     x6, x0, x5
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
    lsr     x11, x4, #5                     // 32 weights per row per iteration
    mov     x12, x0
2:  ld1     {v16.8h-v19.8h}, [x10], #64
    ld1     {v20.8h-v23.8h}, [x12], #64
    ld1     {v24.8h-v27.8h}, [x6], #64
    prfm    pldl1strm, [x12, #1024]
    prfm    pldl1strm, [x6, #1024]
    MACB    20, 0, 1, 16
    MACB    24, 2, 3, 16
    MACB    21, 0, 1, 17
    MACB    25, 2, 3, 17
    ld1     {v8.8h-v11.8h}, [x7], #64
    ld1     {v12.8h-v15.8h}, [x8], #64
    prfm    pldl1strm, [x7, #1024]
    prfm    pldl1strm, [x8, #1024]
    MACB    22, 0, 1, 18
    MACB    26, 2, 3, 18
    MACB    23, 0, 1, 19
    MACB    27, 2, 3, 19
    MACB    8, 4, 5, 16
    MACB    12, 6, 7, 16
    MACB    9, 4, 5, 17
    MACB    13, 6, 7, 17
    MACB    10, 4, 5, 18
    MACB    14, 6, 7, 18
    MACB    11, 4, 5, 19
    MACB    15, 6, 7, 19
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
    cbz     x15, 4f
    ldr     q1, [x13]
    fadd    v0.4s, v0.4s, v1.4s
4:  str     q0, [x13], #16
    mov     x0, x8
    subs    x14, x14, #4
    b.ne    1b
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8,  d9,  [sp], #64
9:  ret

// void nm5_f32_to_bf16(const float *x, uint16_t *b, size_t n)   round-to-nearest-even, n % 16 == 0
.globl _nm5_f32_to_bf16
_nm5_f32_to_bf16:
    lsr     x2, x2, #4
    cbz     x2, 2f
1:  ld1     {v0.4s-v3.4s}, [x0], #64
    bfcvtn  v4.4h, v0.4s
    bfcvtn2 v4.8h, v1.4s
    bfcvtn  v5.4h, v2.4s
    bfcvtn2 v5.8h, v3.4s
    st1     {v4.8h-v5.8h}, [x1], #32
    subs    x2, x2, #1
    b.ne    1b
2:  ret
