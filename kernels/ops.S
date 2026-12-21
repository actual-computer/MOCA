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
