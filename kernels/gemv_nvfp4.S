// Decode GEMV for NVFP4 weights in D's `nvfp4_t16x64` layout (weights/LAYOUT.md), NEON.
//
// void nm5_gemv_nvfp4_t16(const uint8_t *W, const int8_t *xq, const float *xs, float gscale,
//                         float *y, size_t ntiles, size_t K, int acc)   acc!=0: y += result
//
// Per 16-row tile, per 64-wide K chunk (576 B): 16 rows x 32 B nibbles, then 64 B e4m3 scales.
// Math: E2M1 nibble -> 2*value as int8 via TBL; activations are int8 (per-64 scale xs),
// SDOT accumulates int32. Lane mapping (row-major nibbles, low=even k):
//   lo(q[0:16]) byte p = k 2p, hi = k 2p+1  -> sdot lanes 0,1 = block0, lanes 2,3 = block1
//   same for q[16:32] -> blocks 2,3;  ADDP(accA,accB) = [b0,b1,b2,b3] int32 block dots.
// e4m3 scale -> fp16 bits via (byte<<7) * 2^8 (exact incl. subnormals; scales must be >= 0).
// Result is 2x true (E2M1*2 table), folded into gscale*0.5 at the end.
//
// Registers: v0-v3 row-group accumulators (rows 0-3,4-7,8-11,12-15), v16-v19 xq chunk,
// v24-v27 per-row block scales, v28 xs, v29 fp16 256.0, v30 0x0f mask, v31 E2M1 LUT.

.section __TEXT,__const
.p2align 4
nm5_e2m1_lut:
    .byte 0, 1, 2, 3, 4, 6, 8, 12, 0, 0xff, 0xfe, 0xfd, 0xfc, 0xfa, 0xf8, 0xf4

.text
.p2align 4

// ROW off, scale, qa, qb, t0, t1, t2, t3, accA, accB   -> result fp32x4 [b0..b3]*scale in accA
.macro ROW off, sc, qa, qb, t0, t1, t2, t3, aA, aB
    ldp     q\qa, q\qb, [x0, #\off]
    and     v\t0\().16b, v\qa\().16b, v30.16b
    ushr    v\t1\().16b, v\qa\().16b, #4
    and     v\t2\().16b, v\qb\().16b, v30.16b
    ushr    v\t3\().16b, v\qb\().16b, #4
    tbl     v\t0\().16b, {v31.16b}, v\t0\().16b
    tbl     v\t1\().16b, {v31.16b}, v\t1\().16b
    tbl     v\t2\().16b, {v31.16b}, v\t2\().16b
    tbl     v\t3\().16b, {v31.16b}, v\t3\().16b
    movi    v\aA\().4s, #0
    movi    v\aB\().4s, #0
    sdot    v\aA\().4s, v\t0\().16b, v16.16b
    sdot    v\aB\().4s, v\t2\().16b, v18.16b
    sdot    v\aA\().4s, v\t1\().16b, v17.16b
    sdot    v\aB\().4s, v\t3\().16b, v19.16b
    addp    v\aA\().4s, v\aA\().4s, v\aB\().4s
    scvtf   v\aA\().4s, v\aA\().4s
    fmul    v\aA\().4s, v\aA\().4s, \sc\().4s
.endm

.macro GROUP g, F
    ldr     q20, [x0, #(512 + 16*\g)]
    ushll   v21.8h, v20.8b, #7
    ushll2  v22.8h, v20.16b, #7
    fmul    v21.8h, v21.8h, v29.8h
    fmul    v22.8h, v22.8h, v29.8h
    fcvtl   v24.4s, v21.4h
    fcvtl2  v25.4s, v21.8h
    fcvtl   v26.4s, v22.4h
    fcvtl2  v27.4s, v22.8h
    ROW (128*\g),      v24, 4, 5, 6, 7, 8, 9, 10, 11
    ROW (128*\g + 32), v25, 12, 13, 14, 15, 20, 21, 22, 23
    faddp   v24.4s, v10.4s, v22.4s
    ROW (128*\g + 64), v26, 4, 5, 6, 7, 8, 9, 10, 11
    ROW (128*\g + 96), v27, 12, 13, 14, 15, 20, 21, 22, 23
    faddp   v25.4s, v10.4s, v22.4s
    faddp   v24.4s, v24.4s, v25.4s
    fmla    \F\().4s, v24.4s, v28.s[0]
.endm

.globl _nm5_gemv_nvfp4_t16
_nm5_gemv_nvfp4_t16:
    cbz     x4, 9f
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    adrp    x9, nm5_e2m1_lut@PAGE
    ldr     q31, [x9, nm5_e2m1_lut@PAGEOFF]
    movi    v30.16b, #0x0f
    movi    v29.8h, #0x5c, lsl #8          // fp16 256.0
    fmov    s1, #0.5
    fmul    s0, s0, s1
    fmov    w13, s0                         // 0.5 * gscale
    mov     x15, x6                         // acc flag
    lsr     x14, x5, #6                     // chunks per tile
1:  // tile loop
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x10, x1
    mov     x11, x2
    mov     x12, x14
2:  // chunk loop
    ld1     {v16.16b-v19.16b}, [x10], #64
    ldr     s28, [x11], #4
    prfm    pldl1strm, [x0, #2304]
    GROUP 0, v0
    GROUP 1, v1
    GROUP 2, v2
    GROUP 3, v3
    add     x0, x0, #576
    subs    x12, x12, #1
    b.ne    2b
    dup     v4.4s, w13
    fmul    v0.4s, v0.4s, v4.4s
    fmul    v1.4s, v1.4s, v4.4s
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v4.4s
    cbz     x15, 3f
    ld1     {v4.4s-v7.4s}, [x3]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
3:  st1     {v0.4s-v3.4s}, [x3], #64
    subs    x4, x4, #1
    b.ne    1b
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8,  d9,  [sp], #64
9:  ret
