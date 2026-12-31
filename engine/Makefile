CC = clang
# C only targets armv8.6 (+dotprod); SME/NEON asm comes from B's kernels/ sources, built here into
# build/k so a half-edited kernels/build never breaks the engine. Kernels used: see ARCH.md.
CFLAGS = -O2 -march=armv8.6-a+fp16+dotprod -Wall -Wno-unused-result -I../kernels/include -DHAVE_ASM_KERNELS $(EXTRA)
ASFLAGS = -march=armv9-a+sme2 -I../kernels/include
KS_ASM ?= gemv_nvfp4 gemv_fp8 gemv_bf16 ops ssm attn_sme gemm_sme bw
KOBJ = $(patsubst %,$(B)/k/%.o,$(KS_ASM)) $(B)/k/quant_act.o $(B)/k/nm5_mt.o
SRC = json.c ops.c model.c vision.c gen.c kernels_asm.c metal_fwd.c tok.c
# toks (third_party/toks, Apache-2.0): text tokenizer + libtoks_img, built with its own Makefile
TOKSD = ../third_party/toks
TOKSLIB = $(TOKSD)/build/macos-arm64/libtoks.a $(TOKSD)/build/macos-arm64/libtoks_img.a
# METAL=1 (default) -> build/, m5.  METAL=0 (CPU-only) -> build-cpu/, m5-cpu. Separate object dirs so
# flags never mix (objects don't track CFLAGS).
METAL ?= 1
ifeq ($(METAL),1)
EXTRA += -DHAVE_METAL
MLIB = ../metal/build/libnm5metal.a
LIBS = $(MLIB) -framework Metal -framework Foundation
B = build
BIN = m5
else
B = build-cpu
BIN = m5-cpu
endif
OBJ = $(patsubst %.c,$(B)/%.o,$(SRC))

all: $(BIN) $(B)/test_tiny $(B)/test_memory $(B)/visbench $(B)/tokcheck
# rebuild objects when CFLAGS change (stamp file holds the flags)
$(B)/.flags: FORCE | $(B)/k
	@echo '$(CFLAGS) $(ASFLAGS)' | cmp -s - $@ || echo '$(CFLAGS) $(ASFLAGS)' > $@
FORCE:
$(B)/%.o: %.c engine.h $(B)/.flags | $(B)/k
	$(CC) $(CFLAGS) -c $< -o $@
$(B)/k/%.o: ../kernels/%.S $(B)/.flags | $(B)/k
	$(CC) $(ASFLAGS) -c $< -o $@
$(B)/k/%.o: ../kernels/%.c $(B)/.flags | $(B)/k
	$(CC) $(CFLAGS) -c $< -o $@
$(BIN): $(B)/main.o $(OBJ) $(KOBJ) $(MLIB) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
$(MLIB):
	$(MAKE) -C ../metal
$(TOKSLIB):
	$(MAKE) -C $(TOKSD) $(patsubst $(TOKSD)/%,%,$(TOKSLIB))
$(B)/tokcheck: test/tokcheck.c $(B)/tok.o $(TOKSLIB)
	$(CC) $(CFLAGS) test/tokcheck.c $(B)/tok.o -o $@ $(TOKSLIB)
$(B)/test_tiny: test/test_tiny.c $(OBJ) $(KOBJ) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
$(B)/test_memory: test/test_memory.c $(OBJ) $(KOBJ) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
$(B)/visbench: test/visbench.c $(OBJ) $(KOBJ) $(MLIB) $(TOKSLIB)
	$(CC) $(CFLAGS) $(filter-out %.a,$^) -o $@ -lm $(LIBS) $(TOKSLIB)
test/tiny/model.bin:
	uv run --python 3.13 --with torch --with "transformers>=5" --with numpy test/tiny_golden.py test/tiny
test: $(B)/test_tiny $(B)/test_memory $(B)/tokcheck test/tiny/model.bin
	./$(B)/test_tiny test/tiny
	./$(B)/test_memory test/tiny
$(B)/k:
	mkdir -p $@
clean:
	trash build build-cpu m5 m5-cpu || true
.PHONY: all test clean FORCE
