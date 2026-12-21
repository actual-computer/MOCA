// Mamba-2 selective-state decode step for one head (one token), NEON. State fp32 [P][S].
//
// void nm5_ssm_head_f32(float *h, const float *x, const float *B, const float *C,
//                       float da, float dt, float D, float *y, size_t P, size_t S)
//     h[p,:] = da * h[p,:] + (dt*x[p]) * B[:]
//     y[p]   = <h[p,:], C[:]> + D*x[p]            S % 16 == 0
// da = exp(dt*A) precomputed by the caller (nm5_ssm_step_f32 loops heads/groups).
// Streams the state once (read+write); B/C (S floats) stay in L1.
.text
.p2align 4
.globl _nm5_ssm_head_f32
_nm5_ssm_head_f32:
    cbz     x5, 9f
1:  // row p
    ldr     s3, [x1], #4                    // x[p]
    fmul    s4, s3, s1                      // dt*x
    fmul    s5, s3, s2                      // D*x
    movi    v6.4s, #0
    movi    v7.4s, #0
    mov     x8, x2
    mov     x9, x3
    lsr     x10, x6, #4
2:  ld1     {v16.4s-v19.4s}, [x0]
    ld1     {v20.4s-v23.4s}, [x8], #64
    ld1     {v24.4s-v27.4s}, [x9], #64
    fmul    v16.4s, v16.4s, v0.s[0]
    fmul    v17.4s, v17.4s, v0.s[0]
    fmul    v18.4s, v18.4s, v0.s[0]
    fmul    v19.4s, v19.4s, v0.s[0]
    fmla    v16.4s, v20.4s, v4.s[0]
    fmla    v17.4s, v21.4s, v4.s[0]
    fmla    v18.4s, v22.4s, v4.s[0]
    fmla    v19.4s, v23.4s, v4.s[0]
    st1     {v16.4s-v19.4s}, [x0], #64
    fmla    v6.4s, v16.4s, v24.4s
    fmla    v7.4s, v17.4s, v25.4s
    fmla    v6.4s, v18.4s, v26.4s
    fmla    v7.4s, v19.4s, v27.4s
    subs    x10, x10, #1
    b.ne    2b
    fadd    v6.4s, v6.4s, v7.4s
    faddp   v6.4s, v6.4s, v6.4s
    faddp   s6, v6.2s
    fadd    s6, s6, s5
    str     s6, [x4], #4
    subs    x5, x5, #1
    b.ne    1b
9:  ret
