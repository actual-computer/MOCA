B = build
all: $(B)/nm5.metallib $(B)/libnm5metal.a $(B)/mbench $(B)/tokbench $(B)/filewrap

$(B)/nm5.air: nm5.metal
	@mkdir -p $(B)
	xcrun -sdk macosx metal -O3 -c $< -o $@
$(B)/nm5.metallib: $(B)/nm5.air
	xcrun -sdk macosx metallib $< -o $@
$(B)/tops_src.h: tops.metal
	@mkdir -p $(B)
	xxd -i $< > $@
$(B)/nm5_metal.o: nm5_metal.m nm5_metal.h $(B)/tops_src.h
	@mkdir -p $(B)
	clang -O2 -fobjc-arc -c $< -o $@
$(B)/vis_src.h: vis.metal
	@mkdir -p $(B)
	xxd -i $< > $@
$(B)/nm5_vis.o: nm5_vis.m nm5_vis.h $(B)/vis_src.h
	clang -O2 -fobjc-arc -c $< -o $@
$(B)/libnm5metal.a: $(B)/nm5_metal.o $(B)/nm5_vis.o
	ar rcs $@ $^
$(B)/mbench: mbench.c $(B)/libnm5metal.a
	clang -O2 -o $@ mbench.c $(B)/libnm5metal.a -framework Metal -framework Foundation

$(B)/tokbench: tokbench.c $(B)/libnm5metal.a
	clang -O2 -o $@ tokbench.c $(B)/libnm5metal.a -framework Metal -framework Foundation

$(B)/filewrap: filewrap.c $(B)/libnm5metal.a
	clang -O2 -o $@ filewrap.c $(B)/libnm5metal.a -framework Metal -framework Foundation

check: all
	cd .. && metal/$(B)/mbench check
bench: all
	cd .. && metal/$(B)/mbench all 10
clean:
	trash $(B)
.PHONY: all check bench clean
