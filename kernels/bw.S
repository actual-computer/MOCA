// Bandwidth / throughput probes for M5 Max (NEON + SME2).
// All functions follow AAPCS64; SME functions save d8-d15 because smstart zeroes Z regs.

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

// uint64_t nm5_sme_svl_bytes(void)
.globl _nm5_sme_svl_bytes
_nm5_sme_svl_bytes:
    rdsvl x0, #1
    ret

// void nm5_neon_read(const void *p, size_t bytes)   bytes % 256 == 0
.globl _nm5_neon_read
_nm5_neon_read:
    lsr x1, x1, #8
1:  ldp q0, q1, [x0]
    ldp q2, q3, [x0, #32]
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldp q16, q17, [x0, #128]
    ldp q18, q19, [x0, #160]
    ldp q20, q21, [x0, #192]
    ldp q22, q23, [x0, #224]
    add x0, x0, #256
    subs x1, x1, #1
    b.ne 1b
    ret

// void nm5_sme_read(const void *p, size_t bytes)   bytes % 512 == 0 (SVL=64B)
// streaming-mode multi-vector loads: 2 x ld1b {z0-z3} = 8 vectors per iteration
.globl _nm5_sme_read
_nm5_sme_read:
    SAVE_D8_15
    smstart sm
    ptrue pn8.b
    rdsvl x2, #8            // bytes per iteration
    udiv x1, x1, x2
1:  ld1b {z0.b-z3.b}, pn8/z, [x0]
    ld1b {z4.b-z7.b}, pn8/z, [x0, #4, mul vl]
    addvl x0, x0, #8
    subs x1, x1, #1
    b.ne 1b
    smstop sm
    RESTORE_D8_15
    ret

// void nm5_sme_fmopa_f32(uint64_t iters)   16 fmopa / iter, 512 flop each
.globl _nm5_sme_fmopa_f32
_nm5_sme_fmopa_f32:
    SAVE_D8_15
    smstart
    ptrue p0.s
    zero {za}
1:
.rept 4
    fmopa za0.s, p0/m, p0/m, z0.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z3.s
    fmopa za2.s, p0/m, p0/m, z4.s, z5.s
    fmopa za3.s, p0/m, p0/m, z6.s, z7.s
.endr
    subs x0, x0, #1
    b.ne 1b
    smstop
    RESTORE_D8_15
    ret

// void nm5_sme_bfmopa(uint64_t iters)  16 bfmopa / iter, 1024 flop each (bf16 -> f32, 2-way)
.globl _nm5_sme_bfmopa
_nm5_sme_bfmopa:
    SAVE_D8_15
    smstart
    ptrue p0.h
    zero {za}
1:
.rept 4
    bfmopa za0.s, p0/m, p0/m, z0.h, z1.h
    bfmopa za1.s, p0/m, p0/m, z2.h, z3.h
    bfmopa za2.s, p0/m, p0/m, z4.h, z5.h
    bfmopa za3.s, p0/m, p0/m, z6.h, z7.h
.endr
    subs x0, x0, #1
    b.ne 1b
    smstop
    RESTORE_D8_15
    ret

// void nm5_sme_smopa_i8(uint64_t iters)  16 smopa / iter, 2048 ops each (i8 -> i32, 4-way)
.globl _nm5_sme_smopa_i8
_nm5_sme_smopa_i8:
    SAVE_D8_15
    smstart
    ptrue p0.b
    zero {za}
1:
.rept 4
    smopa za0.s, p0/m, p0/m, z0.b, z1.b
    smopa za1.s, p0/m, p0/m, z2.b, z3.b
    smopa za2.s, p0/m, p0/m, z4.b, z5.b
    smopa za3.s, p0/m, p0/m, z6.b, z7.b
.endr
    subs x0, x0, #1
    b.ne 1b
    smstop
    RESTORE_D8_15
    ret

// void nm5_ssve_sdot(uint64_t iters)  16 streaming-SVE sdot z.s / iter (8 indep chains)
// each sdot = 64 MAC = 128 ops at SVL 512
.globl _nm5_ssve_sdot
_nm5_ssve_sdot:
    SAVE_D8_15
    smstart sm
1:
.rept 2
    sdot z0.s, z16.b, z17.b
    sdot z1.s, z16.b, z17.b
    sdot z2.s, z16.b, z17.b
    sdot z3.s, z16.b, z17.b
    sdot z4.s, z16.b, z17.b
    sdot z5.s, z16.b, z17.b
    sdot z6.s, z16.b, z17.b
    sdot z7.s, z16.b, z17.b
.endr
    subs x0, x0, #1
    b.ne 1b
    smstop sm
    RESTORE_D8_15
    ret

// void nm5_sme_za_sdot(uint64_t iters) 4 x sdot za.s vgx4 multi-vector / iter
// each: 4 vectors x 16 lanes x 4 MAC = 256 MAC = 512 ops
.globl _nm5_sme_za_sdot
_nm5_sme_za_sdot:
    SAVE_D8_15
    smstart
    zero {za}
    mov w8, #0
    mov w9, #1
    mov w10, #2
    mov w11, #3
1:
.rept 4
    sdot za.s[w8, 0, vgx4], {z0.b-z3.b}, z15.b
    sdot za.s[w9, 0, vgx4], {z4.b-z7.b}, z15.b
    sdot za.s[w10, 0, vgx4], {z8.b-z11.b}, z15.b
    sdot za.s[w11, 0, vgx4], {z16.b-z19.b}, z15.b
.endr
    subs x0, x0, #1
    b.ne 1b
    smstop
    RESTORE_D8_15
    ret

// void nm5_neon_sdot(uint64_t iters) 16 NEON sdot / iter, 8 chains; each 16 MAC = 32 ops
.globl _nm5_neon_sdot
_nm5_neon_sdot:
1:
.rept 2
    sdot v0.4s, v16.16b, v17.16b
    sdot v1.4s, v16.16b, v17.16b
    sdot v2.4s, v16.16b, v17.16b
    sdot v3.4s, v16.16b, v17.16b
    sdot v4.4s, v16.16b, v17.16b
    sdot v5.4s, v16.16b, v17.16b
    sdot v6.4s, v16.16b, v17.16b
    sdot v7.4s, v16.16b, v17.16b
.endr
    subs x0, x0, #1
    b.ne 1b
    ret

// void nm5_neon_fmla(uint64_t iters) 16 NEON fmla.4s / iter, 8 chains; 8 flop each
.globl _nm5_neon_fmla
_nm5_neon_fmla:
1:
.rept 2
    fmla v0.4s, v16.4s, v17.4s
    fmla v1.4s, v16.4s, v17.4s
    fmla v2.4s, v16.4s, v17.4s
    fmla v3.4s, v16.4s, v17.4s
    fmla v4.4s, v16.4s, v17.4s
    fmla v5.4s, v16.4s, v17.4s
    fmla v6.4s, v16.4s, v17.4s
    fmla v7.4s, v16.4s, v17.4s
.endr
    subs x0, x0, #1
    b.ne 1b
    ret
