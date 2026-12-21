// Memory-read kernels for roofline measurement (Role A).
// uint64_t membw_neon_read(const void *p, size_t bytes);   bytes % 512 == 0
// uint64_t membw_sme_read(const void *p, size_t bytes);    bytes % 1024 == 0, SVL=512b
// uint64_t membw_sme_read_nt(const void *p, size_t bytes); non-temporal variant
// Return value is a token xor so the call is not considered dead.
    .text
    .arch armv9-a+sme2
    .p2align 4
    .globl _membw_neon_read
_membw_neon_read:
    add     x1, x0, x1
    movi    v31.16b, #0
1:  ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x0, #64]
    ldp     q6, q7, [x0, #96]
    ldp     q16, q17, [x0, #128]
    ldp     q18, q19, [x0, #160]
    ldp     q20, q21, [x0, #192]
    ldp     q22, q23, [x0, #224]
    ldp     q24, q25, [x0, #256]
    ldp     q26, q27, [x0, #288]
    ldp     q28, q29, [x0, #320]
    ldp     q0, q1, [x0, #352]
    ldp     q2, q3, [x0, #384]
    ldp     q4, q5, [x0, #416]
    ldp     q6, q7, [x0, #448]
    ldp     q16, q17, [x0, #480]
    add     x0, x0, #512
    cmp     x0, x1
    b.lo    1b
    eor     v31.16b, v31.16b, v0.16b
    fmov    x0, d31
    ret

    .p2align 4
    .globl _membw_sme_read
_membw_sme_read:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    smstart sm
    add     x1, x0, x1
    ptrue   pn8.b
2:  ld1b    {z0.b-z3.b}, pn8/z, [x0]
    ld1b    {z4.b-z7.b}, pn8/z, [x0, #4, mul vl]
    ld1b    {z16.b-z19.b}, pn8/z, [x0, #8, mul vl]
    ld1b    {z20.b-z23.b}, pn8/z, [x0, #12, mul vl]
    addvl   x0, x0, #16
    cmp     x0, x1
    b.lo    2b
    fmov    x0, d0
    smstop  sm
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret

    .p2align 4
    .globl _membw_sme_read_nt
_membw_sme_read_nt:
    stp     d8, d9, [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    smstart sm
    add     x1, x0, x1
    ptrue   pn8.b
3:  ldnt1b  {z0.b-z3.b}, pn8/z, [x0]
    ldnt1b  {z4.b-z7.b}, pn8/z, [x0, #4, mul vl]
    ldnt1b  {z16.b-z19.b}, pn8/z, [x0, #8, mul vl]
    ldnt1b  {z20.b-z23.b}, pn8/z, [x0, #12, mul vl]
    addvl   x0, x0, #16
    cmp     x0, x1
    b.lo    3b
    fmov    x0, d0
    smstop  sm
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #64
    ret
