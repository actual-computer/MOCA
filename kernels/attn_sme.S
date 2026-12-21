// Decode / GQA attention on SME2 ZA outer products (fp16 KV cache, fp32 accumulate).
// One call handles one KV head and the 16 query rows that share it (Nemotron: 32 q heads / 2 kv
// heads = 16; for prefill the same 16 rows can be 16 positions of one head).
//
// KV cache layouts (role B proposal, see M5-SME-NOTES.md):
//   K: blocks of 16 tokens, [T/16][D/2][16 tok][2] fp16   (pairs of d interleaved)
//   V: [T/2][D][2] fp16                                  (pairs of tokens interleaved)
//   Qp: [D/2][16 rows][2] fp16 (pre-scaled by 1/sqrt(D)), Pp: [T/2][16 rows][2] fp16
//
// void nm5_attn_scores_sme(const uint16_t *Qp, const uint16_t *Kc, size_t T, size_t D, float *St)
//                                    St[t*16 + r] = q_r . k_t  (transposed: ZA vertical slices)  T % 16 == 0
// void nm5_attn_softmax_pack(float *St, size_t T, uint16_t *Pp, float *inv_sum)
//      column softmax over t of St[T][16] (NEON, elementwise across the 16 rows), writes unnormalised
//      exp() as fp16 pairs Pp[T/2][16][2] and inv_sum[16]. T % 2 == 0; pad rows with -1e30.
// void nm5_attn_pv_sme(const uint16_t *Pp, const uint16_t *Vc, size_t T, size_t D, float *O)
//                                                     O[r*D + d] = sum_t p_rt v_td  T%2==0, D%64==0
// fmopa za.s, zn.h, zm.h = 2-way widening f16 outer product (FEAT_SME F16F32).
#include "nm5_asm.inc"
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

.globl _nm5_attn_scores_sme
_nm5_attn_scores_sme:
    cbz     x2, 99f
    SAVE_D8_15
    smstart
    ptrue   p0.h
    ptrue   p1.s
    lsl     x6, x3, #5                      // block bytes = D/2 * 64
    lsr     x7, x3, #1                      // D/2
    mov     x14, #256                       // +16 tokens (floats)
    mov     x15, #512
    mov     x16, #768
    lsr     x17, x2, #4                     // blocks
1:  cmp     x17, #4
    b.lo    5f
    // ---- 4 blocks (64 tokens), one ZA tile each ----
    zero    {za}
    mov     x9, x0
    mov     x10, x1
    add     x11, x1, x6
    add     x12, x11, x6
    add     x13, x12, x6
    mov     x8, x7
2:  ld1h    {z0.h}, p0/z, [x9]
    ld1h    {z4.h}, p0/z, [x10]
    ld1h    {z5.h}, p0/z, [x11]
    ld1h    {z6.h}, p0/z, [x12]
    ld1h    {z7.h}, p0/z, [x13]
    addvl   x9, x9, #1
    addvl   x10, x10, #1
    addvl   x11, x11, #1
    addvl   x12, x12, #1
    addvl   x13, x13, #1
    fmopa   za0.s, p0/m, p0/m, z0.h, z4.h
    fmopa   za1.s, p0/m, p0/m, z0.h, z5.h
    fmopa   za2.s, p0/m, p0/m, z0.h, z6.h
    fmopa   za3.s, p0/m, p0/m, z0.h, z7.h
    subs    x8, x8, #1
    b.ne    2b
    mov     x11, x4
    mov     w12, #0
3:  st1w    {za0v.s[w12, 0]}, p1, [x11]
    st1w    {za1v.s[w12, 0]}, p1, [x11, x14, lsl #2]
    st1w    {za2v.s[w12, 0]}, p1, [x11, x15, lsl #2]
    st1w    {za3v.s[w12, 0]}, p1, [x11, x16, lsl #2]
    add     x11, x11, #64
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    3b
    add     x4, x4, #4096                   // 64 tokens x 16 floats
    mov     x1, x13                         // x13 ended at the end of the 4th block
    sub     x17, x17, #4
    b       1b
5:  cbz     x17, 8f
    // ---- tail: one block ----
    zero    {za0.s}
    mov     x9, x0
    mov     x10, x1
    mov     x8, x7
6:  ld1h    {z0.h}, p0/z, [x9]
    ld1h    {z4.h}, p0/z, [x10]
    addvl   x9, x9, #1
    addvl   x10, x10, #1
    fmopa   za0.s, p0/m, p0/m, z0.h, z4.h
    subs    x8, x8, #1
    b.ne    6b
    mov     x11, x4
    mov     w12, #0
7:  st1w    {za0v.s[w12, 0]}, p1, [x11]
    add     x11, x11, #64
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    7b
    add     x4, x4, #1024
    mov     x1, x10
    sub     x17, x17, #1
    b       5b
8:  smstop
    RESTORE_D8_15
99: ret

.globl _nm5_attn_pv_sme
_nm5_attn_pv_sme:
    cbz     x2, 99f
    SAVE_D8_15
    smstart
    ptrue   p0.h
    ptrue   p1.s
    ptrue   pn8.h
    lsl     x5, x3, #2                      // V row-pair bytes = D*2*2 ; also O row bytes = D*4
    mov     x14, #16
    mov     x15, #32
    mov     x16, #48
    mov     x6, #0                          // dh
1:  zero    {za}
    mov     x9, x0
    add     x10, x1, x6, lsl #2
    lsr     x8, x2, #1
2:  ld1h    {z0.h}, p0/z, [x9]
    ld1h    {z4.h-z7.h}, pn8/z, [x10]
    addvl   x9, x9, #1
    add     x10, x10, x5
    fmopa   za0.s, p0/m, p0/m, z0.h, z4.h
    fmopa   za1.s, p0/m, p0/m, z0.h, z5.h
    fmopa   za2.s, p0/m, p0/m, z0.h, z6.h
    fmopa   za3.s, p0/m, p0/m, z0.h, z7.h
    subs    x8, x8, #1
    b.ne    2b
    add     x11, x4, x6, lsl #2
    mov     w12, #0
3:  st1w    {za0h.s[w12, 0]}, p1, [x11]
    st1w    {za1h.s[w12, 0]}, p1, [x11, x14, lsl #2]
    st1w    {za2h.s[w12, 0]}, p1, [x11, x15, lsl #2]
    st1w    {za3h.s[w12, 0]}, p1, [x11, x16, lsl #2]
    add     x11, x11, x5
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    3b
    add     x6, x6, #64
    cmp     x6, x3
    b.lo    1b
    smstop
    RESTORE_D8_15
99: ret

// void nm5_attn_softmax_pack(float *St, size_t T, uint16_t *Pp, float *inv_sum)   (NEON)

.globl _nm5_attn_softmax_pack
_nm5_attn_softmax_pack:
    cbz     x1, 99f
    SAVE_D8_15
    EXP_CONSTS
    ld1     {v0.4s-v3.4s}, [x0]             // running max of the 16 columns
    mov     x9, x0
    mov     x10, x1
1:  ld1     {v4.4s-v7.4s}, [x9], #64
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    subs    x10, x10, #1
    b.ne    1b
    movi    v16.4s, #0                      // sums
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    lsr     x10, x1, #1
.macro EXPROW a, b, c, d
    fsub    v4.4s, \a\().4s, v0.4s
    fsub    v5.4s, \b\().4s, v1.4s
    fsub    v6.4s, \c\().4s, v2.4s
    fsub    v7.4s, \d\().4s, v3.4s
    EXP     \a, v4, v20
    EXP     \b, v5, v20
    EXP     \c, v6, v20
    EXP     \d, v7, v20
    fadd    v16.4s, v16.4s, \a\().4s
    fadd    v17.4s, v17.4s, \b\().4s
    fadd    v18.4s, v18.4s, \c\().4s
    fadd    v19.4s, v19.4s, \d\().4s
.endm
2:  ld1     {v8.4s-v11.4s}, [x0], #64       // token t
    ld1     {v12.4s-v15.4s}, [x0], #64      // token t+1
    EXPROW  v8, v9, v10, v11
    EXPROW  v12, v13, v14, v15
    fcvtn   v8.4h, v8.4s
    fcvtn2  v8.8h, v9.4s                    // t,   rows 0-7
    fcvtn   v10.4h, v10.4s
    fcvtn2  v10.8h, v11.4s                  // t,   rows 8-15
    fcvtn   v12.4h, v12.4s
    fcvtn2  v12.8h, v13.4s                  // t+1, rows 0-7
    fcvtn   v14.4h, v14.4s
    fcvtn2  v14.8h, v15.4s
    zip1    v4.8h, v8.8h, v12.8h            // [r0:t,t+1, r1:..., r3]
    zip2    v5.8h, v8.8h, v12.8h
    zip1    v6.8h, v10.8h, v14.8h
    zip2    v7.8h, v10.8h, v14.8h
    st1     {v4.8h-v7.8h}, [x2], #64
    subs    x10, x10, #1
    b.ne    2b
    fmov    v4.4s, #1.0
    fdiv    v16.4s, v4.4s, v16.4s
    fdiv    v17.4s, v4.4s, v17.4s
    fdiv    v18.4s, v4.4s, v18.4s
    fdiv    v19.4s, v4.4s, v19.4s
    st1     {v16.4s-v19.4s}, [x3]
    RESTORE_D8_15
99: ret
