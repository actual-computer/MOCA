// Decode / GQA attention on SME2 ZA outer products (fp16 KV cache, fp32 accumulate).
// One call handles one KV head and the 16 query rows that share it (Nemotron: 32 q heads / 2 kv
// heads = 16; for prefill the same 16 rows can be 16 positions of one head).
//
// KV cache layouts (role B proposal, see M5-SME-NOTES.md):
//   K: blocks of 16 tokens, [T/16][D/2][16 tok][2] fp16   (pairs of d interleaved)
//   V: [T/2][D][2] fp16                                  (pairs of tokens interleaved)
//   Qp: [D/2][16 rows][2] fp16 (pre-scaled by 1/sqrt(D)), Pp: [T/2][16 rows][2] fp16
//
// void nm5_attn_scores_sme(const uint16_t *Qp, const uint16_t *Kc, size_t T, size_t D,
//                          float *S, size_t ldS)       S[r*ldS + t] = q_r . k_t     T % 16 == 0
// void nm5_attn_pv_sme(const uint16_t *Pp, const uint16_t *Vc, size_t T, size_t D, float *O)
//                                                     O[r*D + d] = sum_t p_rt v_td  T%2==0, D%64==0
// fmopa za.s, zn.h, zm.h = 2-way widening f16 outer product (FEAT_SME F16F32).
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
    lsl     x5, x5, #2                      // ldS bytes
    lsl     x6, x3, #5                      // block bytes = D/2 * 64
    lsr     x7, x3, #1                      // D/2
    mov     x14, #16
    mov     x15, #32
    mov     x16, #48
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
3:  st1w    {za0h.s[w12, 0]}, p1, [x11]
    st1w    {za1h.s[w12, 0]}, p1, [x11, x14, lsl #2]
    st1w    {za2h.s[w12, 0]}, p1, [x11, x15, lsl #2]
    st1w    {za3h.s[w12, 0]}, p1, [x11, x16, lsl #2]
    add     x11, x11, x5
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    3b
    add     x4, x4, #256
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
7:  st1w    {za0h.s[w12, 0]}, p1, [x11]
    add     x11, x11, x5
    add     w12, w12, #1
    cmp     w12, #16
    b.ne    7b
    add     x4, x4, #64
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
