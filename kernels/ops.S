// Elementwise kernels (NEON).
.text
.p2align 4
// void nm5_rmsnorm_f32(const float *x, const float *w, float *y, size_t n, float eps)  n % 16 == 0
.globl _nm5_rmsnorm_f32
_nm5_rmsnorm_f32:
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    mov     x8, x0
    lsr     x9, x3, #4
1:  ld1     {v16.4s-v19.4s}, [x8], #64
    fmla    v4.4s, v16.4s, v16.4s
    fmla    v5.4s, v17.4s, v17.4s
    fmla    v6.4s, v18.4s, v18.4s
    fmla    v7.4s, v19.4s, v19.4s
    subs    x9, x9, #1
    b.ne    1b
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v4.4s, v4.4s, v6.4s
    faddp   v4.4s, v4.4s, v4.4s
    faddp   s4, v4.2s
    ucvtf   s5, x3
    fdiv    s4, s4, s5
    fadd    s4, s4, s0
    fsqrt   s4, s4
    fmov    s5, #1.0
    fdiv    s4, s5, s4
    lsr     x9, x3, #4
2:  ld1     {v16.4s-v19.4s}, [x0], #64
    ld1     {v20.4s-v23.4s}, [x1], #64
    fmul    v16.4s, v16.4s, v4.s[0]
    fmul    v17.4s, v17.4s, v4.s[0]
    fmul    v18.4s, v18.4s, v4.s[0]
    fmul    v19.4s, v19.4s, v4.s[0]
    fmul    v16.4s, v16.4s, v20.4s
    fmul    v17.4s, v17.4s, v21.4s
    fmul    v18.4s, v18.4s, v22.4s
    fmul    v19.4s, v19.4s, v23.4s
    st1     {v16.4s-v19.4s}, [x2], #64
    subs    x9, x9, #1
    b.ne    2b
    ret

// ---------------- conversions / simple elementwise ----------------
// void nm5_f32_to_f16(const float *x, uint16_t *h, size_t n)   n % 16 == 0
.globl _nm5_f32_to_f16
_nm5_f32_to_f16:
    lsr     x2, x2, #4
    cbz     x2, 2f
1:  ld1     {v0.4s-v3.4s}, [x0], #64
    fcvtn   v4.4h, v0.4s
    fcvtn2  v4.8h, v1.4s
    fcvtn   v5.4h, v2.4s
    fcvtn2  v5.8h, v3.4s
    st1     {v4.8h-v5.8h}, [x1], #32
    subs    x2, x2, #1
    b.ne    1b
2:  ret

// void nm5_relu2_f32(const float *x, float *y, size_t n)   y = max(x,0)^2, n % 16 == 0
.globl _nm5_relu2_f32
_nm5_relu2_f32:
    lsr     x2, x2, #4
    cbz     x2, 2f
    movi    v31.4s, #0
1:  ld1     {v0.4s-v3.4s}, [x0], #64
    fmax    v0.4s, v0.4s, v31.4s
    fmax    v1.4s, v1.4s, v31.4s
    fmax    v2.4s, v2.4s, v31.4s
    fmax    v3.4s, v3.4s, v31.4s
    fmul    v0.4s, v0.4s, v0.4s
    fmul    v1.4s, v1.4s, v1.4s
    fmul    v2.4s, v2.4s, v2.4s
    fmul    v3.4s, v3.4s, v3.4s
    st1     {v0.4s-v3.4s}, [x1], #64
    subs    x2, x2, #1
    b.ne    1b
2:  ret

// void nm5_scale_f32(float *x, float s, size_t n)   x *= s, n % 16 == 0
.globl _nm5_scale_f32
_nm5_scale_f32:
    lsr     x1, x1, #4
    cbz     x1, 2f
1:  ld1     {v1.4s-v4.4s}, [x0]
    fmul    v1.4s, v1.4s, v0.s[0]
    fmul    v2.4s, v2.4s, v0.s[0]
    fmul    v3.4s, v3.4s, v0.s[0]
    fmul    v4.4s, v4.4s, v0.s[0]
    st1     {v1.4s-v4.4s}, [x0], #64
    subs    x1, x1, #1
    b.ne    1b
2:  ret

// ---------------- vector exp ----------------
// exp(x) = 2^n * 2^f, n = round(x*log2e), |f| <= 0.5, degree-6 polynomial (rel err ~2e-7).
// Constants: v22 = -87.3, v23 = 88.7, v24 = log2e, v25..v30 = c6..c1, v31 = 1.0
.macro EXP_CONSTS
    adrp    x9, nm5_exp_c@PAGE
    add     x9, x9, nm5_exp_c@PAGEOFF
    ld4r    {v22.4s-v25.4s}, [x9], #16
    ld4r    {v26.4s-v29.4s}, [x9], #16
    ld2r    {v30.4s-v31.4s}, [x9]
.endm
.macro EXP p, f, t
    fmax    \f\().4s, \f\().4s, v22.4s
    fmin    \f\().4s, \f\().4s, v23.4s
    fmul    \f\().4s, \f\().4s, v24.4s
    frintn  \t\().4s, \f\().4s
    fsub    \f\().4s, \f\().4s, \t\().4s
    fcvtzs  \t\().4s, \t\().4s
    mov     \p\().16b, v26.16b
    fmla    \p\().4s, v25.4s, \f\().4s
    fmul    \p\().4s, \p\().4s, \f\().4s
    fadd    \p\().4s, \p\().4s, v27.4s
    fmul    \p\().4s, \p\().4s, \f\().4s
    fadd    \p\().4s, \p\().4s, v28.4s
    fmul    \p\().4s, \p\().4s, \f\().4s
    fadd    \p\().4s, \p\().4s, v29.4s
    fmul    \p\().4s, \p\().4s, \f\().4s
    fadd    \p\().4s, \p\().4s, v30.4s
    fmul    \p\().4s, \p\().4s, \f\().4s
    fadd    \p\().4s, \p\().4s, v31.4s
    shl     \t\().4s, \t\().4s, #23
    add     \p\().4s, \p\().4s, \t\().4s
.endm

// void nm5_softmax_f32(float *x, size_t n)   in place, n % 4 == 0 (pad with -1e30)
.globl _nm5_softmax_f32
_nm5_softmax_f32:
    cbz     x1, 9f
    EXP_CONSTS
    ld1     {v0.4s}, [x0]
    mov     x2, x0
    lsr     x3, x1, #2
1:  ld1     {v1.4s}, [x2], #16
    fmax    v0.4s, v0.4s, v1.4s
    subs    x3, x3, #1
    b.ne    1b
    fmaxv   s0, v0.4s
    dup     v0.4s, v0.s[0]
    movi    v1.4s, #0                       // sum
    mov     x2, x0
    lsr     x3, x1, #2
2:  ld1     {v2.4s}, [x2]
    fsub    v2.4s, v2.4s, v0.4s
    EXP     v3, v2, v4
    fadd    v1.4s, v1.4s, v3.4s
    st1     {v3.4s}, [x2], #16
    subs    x3, x3, #1
    b.ne    2b
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    fmov    s2, #1.0
    fdiv    s1, s2, s1
    lsr     x3, x1, #2
3:  ld1     {v2.4s}, [x0]
    fmul    v2.4s, v2.4s, v1.s[0]
    st1     {v2.4s}, [x0], #16
    subs    x3, x3, #1
    b.ne    3b
9:  ret

// void nm5_silu_f32(const float *x, float *y, size_t n)   y = x*sigmoid(x), n % 4 == 0
.globl _nm5_silu_f32
_nm5_silu_f32:
    lsr     x2, x2, #2
    cbz     x2, 9f
    EXP_CONSTS
1:  ld1     {v0.4s}, [x0], #16
    fneg    v1.4s, v0.4s
    EXP     v2, v1, v3
    fadd    v2.4s, v2.4s, v31.4s
    fdiv    v0.4s, v0.4s, v2.4s
    st1     {v0.4s}, [x1], #16
    subs    x2, x2, #1
    b.ne    1b
9:  ret

// void nm5_rmsnorm_gated_f32(const float *x, const float *z, const float *w, float *y,
//                            size_t n, size_t gs, float eps)
// Mamba2 gated norm: g = x*silu(z); per group of gs: y = g * rsqrt(mean(g^2)+eps) * w.
// n % gs == 0, gs % 4 == 0.
.globl _nm5_rmsnorm_gated_f32
_nm5_rmsnorm_gated_f32:
    cbz     x4, 9f
    EXP_CONSTS
    ucvtf   s20, x5
    fmov    s21, s0                          // eps
0:  // group
    movi    v16.4s, #0
    mov     x10, x3
    lsr     x11, x5, #2
1:  ld1     {v0.4s}, [x0], #16
    ld1     {v1.4s}, [x1], #16
    fneg    v2.4s, v1.4s
    EXP     v3, v2, v4
    fadd    v3.4s, v3.4s, v31.4s
    fdiv    v1.4s, v1.4s, v3.4s              // silu(z)
    fmul    v0.4s, v0.4s, v1.4s
    fmla    v16.4s, v0.4s, v0.4s
    st1     {v0.4s}, [x10], #16
    subs    x11, x11, #1
    b.ne    1b
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fdiv    s16, s16, s20
    fadd    s16, s16, s21
    fsqrt   s16, s16
    fmov    s17, #1.0
    fdiv    s16, s17, s16
    lsr     x11, x5, #2
2:  ld1     {v0.4s}, [x3]
    ld1     {v1.4s}, [x2], #16
    fmul    v0.4s, v0.4s, v16.s[0]
    fmul    v0.4s, v0.4s, v1.4s
    st1     {v0.4s}, [x3], #16
    subs    x11, x11, #1
    b.ne    2b
    subs    x4, x4, x5
    b.hi    0b
9:  ret

.section __TEXT,__const
.p2align 4
nm5_exp_c:
    .float -87.3, 88.7, 1.44269504, 1.540353e-4
    .float 1.3333558e-3, 9.6181291e-3, 5.5504109e-2, 2.4022651e-1
    .float 6.9314718e-1, 1.0
.text
