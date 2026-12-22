# Opt-in ANE bridge (Core ML, public API). `make` -> build/libnm5ane.a, build/anecall
CFLAGS = -O2 -fobjc-arc -Wall
all: build/libnm5ane.a build/anecall
build/nm5_ane.o: nm5_ane.m nm5_ane.h ; mkdir -p build && clang $(CFLAGS) -c nm5_ane.m -o $@
build/libnm5ane.a: build/nm5_ane.o ; ar rcs $@ $^
build/anecall: anecall.c build/libnm5ane.a ; clang -O2 anecall.c build/libnm5ane.a -framework CoreML -framework Foundation -o $@
clean: ; trash build
