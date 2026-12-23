ggml_metal_device_init: testing tensor API for f16 support
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'dummy_kernel', name = 'dummy_kernel'
ggml_metal_library_compile_pipeline: loaded dummy_kernel                                  0x107096800 | th_max = 1024 | th_width =   32
ggml_metal_device_init: testing tensor API for bfloat support
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'dummy_kernel', name = 'dummy_kernel'
ggml_metal_library_compile_pipeline: loaded dummy_kernel                                  0x107096300 | th_max = 1024 | th_width =   32
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 0.000 sec
ggml_metal_library_compile_all: compiled 'fa_f8_e4m3' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 0.001 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 0.001 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 0.002 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 0.018 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f8_e4m3' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 0.010 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 0.003 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 0.020 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 0.019 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 0.006 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 0.004 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 0.012 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 0.004 sec
ggml_metal_library_compile_all: compiled 'norm' library in 0.008 sec
ggml_metal_library_compile_all: compiled 'unary' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 0.015 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 0.012 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'rope' library in 0.012 sec
ggml_metal_library_compile_all: compiled 'conv' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'pool' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'misc' library in 0.007 sec
ggml_metal_library_compile_all: loaded 39 libraries from embedded data in 0.021 sec (max single = 0.020 sec)
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_tensor_q4_K_f32', name = 'kernel_mul_mm_tensor_q4_K_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_tensor_q4_K_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1      0x10709c380 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_cvt_q4kt', name = 'kernel_cvt_q4kt'
ggml_metal_library_compile_pipeline: loaded kernel_cvt_q4kt                               0x10709ee80 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q4_K', name = 'kernel_mul_mm_q4kt_q4_K'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q4_K                       0x10709fbc0 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_cvt_q4kt_exact', name = 'kernel_cvt_q4kt_exact'
ggml_metal_library_compile_pipeline: loaded kernel_cvt_q4kt_exact                         0x1070a0140 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q4_K_32', name = 'kernel_mul_mm_q4kt_q4_K_32'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q4_K_32                    0x1070a06c0 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q4_K_64', name = 'kernel_mul_mm_q4kt_q4_K_64'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q4_K_64                    0x1070a0a40 | th_max = 1024 | th_width =   32
ggml_metal_q4kt_self_test: q4_K: 62976/62976 outputs bitwise equal to kernel_mul_mm, 328/328 fallback flags as expected, 0 mismatches on the 32- and 64-token tiles
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_tensor_q6_K_f32', name = 'kernel_mul_mm_tensor_q6_K_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_tensor_q6_K_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1     0x7932f5c000 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q6_K', name = 'kernel_mul_mm_q4kt_q6_K'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q6_K                      0x7932f5c380 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q6_K_32', name = 'kernel_mul_mm_q4kt_q6_K_32'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q6_K_32                   0x7932f5c700 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q6_K_64', name = 'kernel_mul_mm_q4kt_q6_K_64'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q6_K_64                   0x7932f5ca80 | th_max = 1024 | th_width =   32
ggml_metal_q4kt_self_test: q6_K: 62976/62976 outputs bitwise equal to kernel_mul_mm, 328/328 fallback flags as expected, 0 mismatches on the 32- and 64-token tiles
ggml_metal_device_init_q4kt: Q4_K/Q6_K tensor GEMM enabled (self-test in 0.008 sec)
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_tensor_q8_0_f32', name = 'kernel_mul_mm_tensor_q8_0_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_tensor_q8_0_f32_bci=0_bco=1_ne12=1_ne13=1_r2=1_r3=1_ka=1     0x7932f5ce00 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q8_0', name = 'kernel_mul_mm_q4kt_q8_0'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q8_0                      0x7932f5d180 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q8_0_32', name = 'kernel_mul_mm_q4kt_q8_0_32'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q8_0_32                   0x7932f5d500 | th_max = 1024 | th_width =   32
ggml_metal_library_compile_pipeline: compiling pipeline: base = 'kernel_mul_mm_q4kt_q8_0_64', name = 'kernel_mul_mm_q4kt_q8_0_64'
ggml_metal_library_compile_pipeline: loaded kernel_mul_mm_q4kt_q8_0_64                   0x7932f5d880 | th_max = 1024 | th_width =   32
ggml_metal_q4kt_self_test: q8_0: 62976/62976 outputs bitwise equal to kernel_mul_mm, 328/328 fallback flags as expected, 0 mismatches on the 32- and 64-token tiles
ggml_metal_device_init_q4kt: Q8_0 tensor GEMM enabled (self-test in 0.010 sec)
ggml_metal_rsets_init: creating a residency set collection (keep_alive = 180 s)
ggml_metal_device_init: GPU name:   MTL0 (Apple M5 Max)
ggml_metal_device_init: GPU family: MTLGPUFamilyApple10  (1010)
ggml_metal_device_init: GPU family: MTLGPUFamilyMetal4  (5002)
ggml_metal_device_init: simdgroup reduction   = true
ggml_metal_device_init: simdgroup matrix mul. = true
ggml_metal_device_init: has unified memory    = true
ggml_metal_device_init: has bfloat            = true
ggml_metal_device_init: has tensor            = true
ggml_metal_device_init: use residency sets    = true
ggml_metal_device_init: use shared buffers    = true
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 115448.73 MB
| model                          |       size |     params | backend    | threads | n_ubatch |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | -------: | --: | --------------: | -------------------: |
| nemotron_h_moe 120B.A12B NVFP4 |  72.34 GiB |   123.61 B | MTL,BLAS   |       6 |     2048 |   1 |           pp512 |        798.58 ± 1.20 |
| nemotron_h_moe 120B.A12B NVFP4 |  72.34 GiB |   123.61 B | MTL,BLAS   |       6 |     2048 |   1 |          pp1024 |       807.91 ± 13.47 |
| nemotron_h_moe 120B.A12B NVFP4 |  72.34 GiB |   123.61 B | MTL,BLAS   |       6 |     2048 |   1 |          pp3072 |       736.58 ± 16.22 |

build: 80766f5 (1)
