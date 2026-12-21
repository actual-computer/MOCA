// Shared assembler macros (role B). Included by ops.S and attn_sme.S.
// ---------------- vector exp ----------------
// exp(x) = 2^n * 2^f, n = round(x*log2e), |f| <= 0.5, degree-6 polynomial (rel err ~2e-7).
// Constants: v22 = -87.3, v23 = 88.7, v24 = log2e, v25..v30 = c6..c1, v31 = 1.0
.macro EXP_CONSTS
    adrp    x9, _nm5_exp_c@PAGE
    add     x9, x9, _nm5_exp_c@PAGEOFF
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

