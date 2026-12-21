CC = clang
# C must NOT target SVE (M5 has only streaming SVE): plain armv8.6 for C, sme2 only for .S
CFLAGS = -O2 -march=armv8.6-a+fp16+dotprod -Iinclude -Wall
ASFLAGS = -march=armv9-a+sme2 -Iinclude
ASM = $(wildcard *.S)
OBJ = $(patsubst %.S,build/%.o,$(ASM)) build/quant_act.o build/nm5_mt.o
all: build/smeshare build/probe build/test build/bench build/libnm5k.a
build/%.o: %.S include/nm5_kernels.h include/nm5_asm.inc | build
	$(CC) $(ASFLAGS) -c $< -o $@
build/quant_act.o: quant_act.c | build
	$(CC) $(CFLAGS) -c $< -o $@
build/nm5_mt.o: nm5_mt.c include/nm5_kernels.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/libnm5k.a: $(OBJ)
	ar rcs $@ $^
build/probe: bench/probe.c $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@
build/test: test/test.c test/ref.c $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@ -lm
build/bench: bench/bench.c test/ref.c $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@ -lm
build:
	mkdir -p build
clean:
	trash build
.PHONY: all clean
build/smeshare: bench/smeshare.c $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@
