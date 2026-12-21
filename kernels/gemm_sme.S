// Prefill GEMM microkernels on SME2 ZA outer products. 32x32 fp32 output block in 4 ZA tiles:
//   za0 = rows 0-15 x cols 0-15, za1 = rows 0-15 x cols 16-31, za2 = rows 16-31 x 0-15, za3 = 16-31 x 16-31
// C is overwritten (row-major, ldc in floats).
.text
.p2align 4
.macro SAVE_D8_15
    stp d8,  d9,  [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endm
.macro RESTORE_D8_15
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8,  d9,  [sp], #64
.endm

// store ZA tiles 0-3 to C (x2), ldc floats in x4; needs p1 = ptrue .s
.macro STORE_C32
    lsl     x4, x4, #2
    mov     x5, x2
    add     x6, x2, x4, lsl #4
    mov     x7, #16
    mov     w12, #0
3:  st1w    {za0h.s[w12, 0]}, p1, [x5]
    st1w    {za1h.s[w12, 0]}, p1, [x5, x7, lsl #2]
    st1w    {za2h.s[w12, 0]}, p1, [x6]
    st1w    {za3h.s[w12, 0]}, p1, [x6, x7, lsl #2]
    add     x5, x5, x4
    add     x6, x6, x4
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    3b
.endm

// void nm5_sgemm_sme_32x32(const float *Ap, const float *Bp, float *C, size_t K, size_t ldc)
.globl _nm5_sgemm_sme_32x32
_nm5_sgemm_sme_32x32:
    SAVE_D8_15
    smstart
    zero    {za}
    ptrue   pn8.s
    ptrue   p0.s
    ptrue   p1.s
    lsr     x8, x3, #1
    cbz     x8, 2f
1:  ld1w    {z0.s-z1.s}, pn8/z, [x0]
    ld1w    {z2.s-z3.s}, pn8/z, [x1]
    ld1w    {z4.s-z5.s}, pn8/z, [x0, #2, mul vl]
    ld1w    {z6.s-z7.s}, pn8/z, [x1, #2, mul vl]
    addvl   x0, x0, #4
    addvl   x1, x1, #4
    fmopa   za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa   za1.s, p0/m, p0/m, z0.s, z3.s
    fmopa   za2.s, p0/m, p0/m, z1.s, z2.s
    fmopa   za3.s, p0/m, p0/m, z1.s, z3.s
    fmopa   za0.s, p0/m, p0/m, z4.s, z6.s
    fmopa   za1.s, p0/m, p0/m, z4.s, z7.s
    fmopa   za2.s, p0/m, p0/m, z5.s, z6.s
    fmopa   za3.s, p0/m, p0/m, z5.s, z7.s
    subs    x8, x8, #1
    b.ne    1b
2:  tbz     x3, #0, 4f
    ld1w    {z0.s-z1.s}, pn8/z, [x0]
    ld1w    {z2.s-z3.s}, pn8/z, [x1]
    fmopa   za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa   za1.s, p0/m, p0/m, z0.s, z3.s
    fmopa   za2.s, p0/m, p0/m, z1.s, z2.s
    fmopa   za3.s, p0/m, p0/m, z1.s, z3.s
4:  STORE_C32
    smstop
    RESTORE_D8_15
    ret

// void nm5_bfgemm_sme_32x32(const uint16_t *Ap, const uint16_t *Bp, float *C, size_t K, size_t ldc)
// Ap/Bp: (K/2) x 32 x 2 bf16. K % 2 == 0. bfmopa = 2-way widening dot per cell.
.globl _nm5_bfgemm_sme_32x32
_nm5_bfgemm_sme_32x32:
    SAVE_D8_15
    smstart
    zero    {za}
    ptrue   pn8.h
    ptrue   p0.h
    ptrue   p1.s
    lsr     x8, x3, #1
    cbz     x8, 4f
1:  ld1h    {z0.h-z1.h}, pn8/z, [x0]
    ld1h    {z2.h-z3.h}, pn8/z, [x1]
    addvl   x0, x0, #2
    addvl   x1, x1, #2
    bfmopa  za0.s, p0/m, p0/m, z0.h, z2.h
    bfmopa  za1.s, p0/m, p0/m, z0.h, z3.h
    bfmopa  za2.s, p0/m, p0/m, z1.h, z2.h
    bfmopa  za3.s, p0/m, p0/m, z1.h, z3.h
    subs    x8, x8, #1
    b.ne    1b
4:  STORE_C32
    smstop
    RESTORE_D8_15
    ret
