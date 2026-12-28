#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <toks_img.h>

static toks_img_ctx *imageProcessor(const void *data,size_t size,int available,toks_img_geo *out){
    // One merged token per 32x32 pixels. Cap scratch at 32768 raw patches.
    const char *policy=getenv("MOCA_QWEN_IMAGE_TOKENS");
    int budget=4096;
    if(policy){
        if(!strcmp(policy,"8192"))budget=8192;
        else if(strcmp(policy,"4096")){fprintf(stderr,"MOCA_QWEN_IMAGE_TOKENS must be 4096 or 8192\n");exit(2);}
    }
    if(available<4){fprintf(stderr,"insufficient image context\n");exit(2);}
    if(budget==8192 && budget>available)budget=available;
    unsigned pixels=budget*1024u;
    char config[512];int n=snprintf(config,sizeof config,"{\"image_processor_type\":\"Qwen2VLImageProcessorFast\",\"patch_size\":16,\"temporal_patch_size\":2,\"merge_size\":2,\"min_pixels\":4096,\"max_pixels\":%u,\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5],\"resample\":3}",pixels);
    toks_img_ctx *ctx=NULL;toks_img_geo geo={0};
    if(n<0||(size_t)n>=sizeof config||!data||
       toks_img_load_mem(&ctx,config,n,NULL)<0||
       toks_img_inspect(ctx,data,size,NULL,&geo)<0||
       (uint64_t)geo.padded_w*geo.padded_h>pixels||
       geo.rgb_bytes!=3ull*geo.padded_w*geo.padded_h||!geo.rgb_bytes||
       geo.padded_w%32||geo.padded_h%32){
        fprintf(stderr,"invalid image or processor\n");exit(1);
    }
    *out=geo;
    return ctx;
}
