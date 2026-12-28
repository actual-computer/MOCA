// Inspect real libtoks geometry without decoding or allocating Metal buffers.
#include "image.h"
#include <assert.h>
#include <arpa/inet.h>

static void check(unsigned w,unsigned h,int available,unsigned cols,unsigned rows){
    unsigned char png[45]={137,80,78,71,13,10,26,10,0,0,0,13,'I','H','D','R',
                           [24]=8,2,[37]='I','E','N','D'};
    uint32_t dims[]={htonl(w),htonl(h)};
    memcpy(png+16,dims,sizeof dims);
    toks_img_geo geo={0};
    toks_img_ctx *ctx=imageProcessor(png,sizeof png,available,&geo);
    assert(geo.padded_w==cols*32 && geo.padded_h==rows*32);
    toks_img_unload(ctx);
}
int main(int argc,char **argv){
    if(argc==2){check(2048,2048,atoi(argv[1]),64,64);return 0;}
    unsetenv("MOCA_QWEN_IMAGE_TOKENS");
    check(3456,2234,32768,79,51);
    check(1280,800,32768,40,25);
    setenv("MOCA_QWEN_IMAGE_TOKENS","8192",1);
    check(3456,2234,32768,108,70);
    check(2234,3456,32768,70,108);
    check(1280,800,32768,40,25);
    check(8192,4096,32768,128,64);
    check(8192,4096,2048,64,32);
    check(2048,2048,4,2,2);
    puts("image sizing passed");
}
