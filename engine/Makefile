CC = clang
# C only targets armv8.6 (+dotprod); SME/NEON asm comes from B's kernels/ sources, built here into
# build/k so a half-edited kernels/build never breaks the engine. Kernels used: see ARCH.md.
CFLAGS = -O2 -march=armv8.6-a+fp16+dotprod -Wall -Wno-unused-result -I../kernels/include -DHAVE_ASM_KERNELS $(EXTRA)
ASFLAGS = -march=armv9-a+sme2
KS_ASM ?= gemv_nvfp4
KOBJ = $(patsubst %,build/k/%.o,$(KS_ASM)) build/k/quant_act.o
SRC = json.c ops.c model.c vision.c gen.c kernels_asm.c
OBJ = $(patsubst %.c,build/%.o,$(SRC))

all: m5 build/test_tiny
build/%.o: %.c engine.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/k/%.o: ../kernels/%.S | build
	$(CC) $(ASFLAGS) -c $< -o $@
build/k/quant_act.o: ../kernels/quant_act.c | build
	$(CC) $(CFLAGS) -c $< -o $@
m5: build/main.o $(OBJ) $(KOBJ)
	$(CC) $(CFLAGS) $^ -o $@ -lm
build/test_tiny: test/test_tiny.c $(OBJ) $(KOBJ)
	$(CC) $(CFLAGS) $^ -o $@ -lm
test/tiny/model.bin:
	uv run --python 3.13 --with torch --with "transformers>=5" --with numpy test/tiny_golden.py test/tiny
test: build/test_tiny test/tiny/model.bin
	./build/test_tiny test/tiny
build:
	mkdir -p build/k
clean:
	trash build m5
.PHONY: all test clean
