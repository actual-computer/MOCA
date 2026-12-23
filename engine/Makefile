CC = clang
# C only targets armv8.6 (+dotprod); SME/NEON asm comes from B's kernels/ sources, built here into
# build/k so a half-edited kernels/build never breaks the engine. Kernels used: see ARCH.md.
CFLAGS = -O2 -march=armv8.6-a+fp16+dotprod -Wall -Wno-unused-result -I../kernels/include -DHAVE_ASM_KERNELS $(EXTRA)
ASFLAGS = -march=armv9-a+sme2 -I../kernels/include
KS_ASM ?= gemv_nvfp4 gemv_fp8 gemv_bf16 ops ssm attn_sme gemm_sme bw
KOBJ = $(patsubst %,build/k/%.o,$(KS_ASM)) build/k/quant_act.o build/k/nm5_mt.o
SRC = json.c ops.c model.c vision.c gen.c kernels_asm.c metal_fwd.c tok.c
# toks (third_party/toks, Apache-2.0): text tokenizer + libtoks_img, built with its own Makefile
TOKSD = ../third_party/toks
TOKSLIB = $(TOKSD)/build/macos-arm64/libtoks.a $(TOKSD)/build/macos-arm64/libtoks_img.a
OBJ = $(patsubst %.c,build/%.o,$(SRC))
ifeq ($(METAL),1)
EXTRA += -DHAVE_METAL
MLIB = ../metal/build/libnm5metal.a
LIBS = $(MLIB) -framework Metal -framework Foundation
endif

all: m5 build/test_tiny build/visbench build/tokcheck
build/%.o: %.c engine.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/k/%.o: ../kernels/%.S | build
	$(CC) $(ASFLAGS) -c $< -o $@
build/k/%.o: ../kernels/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@
m5: build/main.o $(OBJ) $(KOBJ) $(MLIB) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
$(TOKSLIB):
	$(MAKE) -C $(TOKSD) $(patsubst $(TOKSD)/%,%,$(TOKSLIB))
build/tokcheck: test/tokcheck.c build/tok.o $(TOKSLIB)
	$(CC) $(CFLAGS) test/tokcheck.c build/tok.o -o $@ $(TOKSLIB)
build/test_tiny: test/test_tiny.c $(OBJ) $(KOBJ) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
build/visbench: test/visbench.c $(OBJ) $(KOBJ) $(MLIB) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
test/tiny/model.bin:
	uv run --python 3.13 --with torch --with "transformers>=5" --with numpy test/tiny_golden.py test/tiny
test: build/test_tiny test/tiny/model.bin
	./build/test_tiny test/tiny
build:
	mkdir -p build/k
clean:
	trash build m5
.PHONY: all test clean
