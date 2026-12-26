#include <toks_img.h>
static QShard projector;
static Buf projectorMap;
static View visual;
static unsigned imageWidth,imageHeight,imageStart;
static View vt(int layer,const char *part){
    char name[128];if(layer<0)snprintf(name,sizeof name,"%s",part);else snprintf(name,sizeof name,"v.blk.%d.%s",layer,part);
    const QTensor *t=q_find(&projector,name);if(!t){fprintf(stderr,"missing %s\n",name);exit(1);}
    return (View){projectorMap,t->offset,t};
}
#define V(s) vt(layer,s)
#define P(s) vt(-1,s)
static void matrix(View,View,View,unsigned);
static void vision(const char *dir,const char *image){
    char path[4096];snprintf(path,sizeof path,"%s/mmproj-qwen3.8-27b-BF16.gguf",dir);
    if(!q_open(&projector,path)){fprintf(stderr,"cannot open %s\n",path);exit(1);}
    size_t pg=getpagesize();projectorMap=[dev newBufferWithBytesNoCopy:(void *)projector.data length:(projector.length+pg-1)&~(pg-1) options:0 deallocator:nil];
    const char config[]="{\"image_processor_type\":\"Qwen2VLImageProcessorFast\",\"patch_size\":16,\"temporal_patch_size\":2,\"merge_size\":2,\"min_pixels\":4096,\"max_pixels\":4194304,\"image_mean\":[0.5,0.5,0.5],\"image_std\":[0.5,0.5,0.5],\"resample\":3}";
    toks_img_ctx *ctx=NULL;toks_img_geo geo={0};
    NSData *data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:image]];
    if(!projectorMap||!data||toks_img_load_mem(&ctx,config,sizeof config-1,NULL)<0||toks_img_inspect(ctx,data.bytes,data.length,NULL,&geo)<0||geo.rgb_bytes>3*4194304||!geo.rgb_bytes||geo.padded_w%32||geo.padded_h%32){fprintf(stderr,"invalid image or processor\n");exit(1);}
    View rgb=allocv(geo.rgb_bytes/4);if(toks_img_encode_rgb(ctx,data.bytes,data.length,rgb.b.contents,geo.rgb_bytes,&geo)<0)exit(1);toks_img_unload(ctx);
    if(getenv("Q38_DUMP_RGB")){FILE *f=fopen(getenv("Q38_DUMP_RGB"),"wb");uint32_t hw[]={geo.padded_w,geo.padded_h};if(!f||fwrite(hw,4,2,f)!=2||fwrite(rgb.b.contents,1,geo.rgb_bytes,f)!=geo.rgb_bytes||fclose(f))exit(3);}
    uint32_t grid[]={geo.padded_w/16,geo.padded_h/16,getenv("Q38_HALFPIX")?1:0,0};imageWidth=grid[0]/2;imageHeight=grid[1]/2;
    unsigned m=grid[0]*grid[1],cap=(m+127)&~127u;
    View input=allocv(cap*1152),norm=allocv(cap*1152),work=allocv(cap*4304),att=allocv(cap*1152),res=allocv(cap*1152);
    visual=allocv(cap/4*5120);
    id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
#define CHECK38(v,count) do { if(getenv("Q38_CHECK")){ \
    finish(cb); \
    if(cb.error){NSLog(@"%@",cb.error);exit(1);} \
    const float *data38=v.b.contents;float mx=0; \
    for(unsigned j=0;j<(count);j++){if(!isfinite(data38[j])){fprintf(stderr,"nonfinite %s index %u\n",#v,j);exit(9);}mx=fmaxf(mx,fabsf(data38[j]));} \
    fprintf(stderr,"%s absmax %g\n",#v,mx);cb=[queue commandBuffer];enc=begin(cb);} }while(0)
    RUN(patch38,m*1152,grid,rgb,P("v.patch_embd.weight"),P("v.patch_embd.weight.1"),P("v.patch_embd.bias"),P("v.position_embd.weight"),input);
    uint32_t len[]={m,0,0,0},width[]={4304,0,0,0};
    for(int layer=0;layer<27;layer++){
        CHECK38(input,m*1152);RUN(ln38,m*32,NULL,input,V("ln1.weight"),V("ln1.bias"),norm);
        CHECK38(norm,m*1152);matrix(V("attn_qkv.weight"),norm,work,m);RUN(vpos38,m*1728,grid,work,V("attn_qkv.bias"));
        CHECK38(work,m*3456);if(getenv("Q38_OLDVIS"))RUN(visionatt38,m*512,len,work,att);else{profMark(@"vflash38");[enc setComputePipelineState:pipes[@"vflash38"]];[enc setBuffer:work.b offset:0 atIndex:0];[enc setBuffer:att.b offset:0 atIndex:1];[enc setBytes:&m length:4 atIndex:2];[enc dispatchThreadgroups:MTLSizeMake((m+31)/32,16,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];}CHECK38(att,m*1152);matrix(V("attn_out.weight"),att,res,m);
        RUN(residual38,m*1152,NULL,input,res,V("attn_out.bias"));
        CHECK38(input,m*1152);RUN(ln38,m*32,NULL,input,V("ln2.weight"),V("ln2.bias"),norm);
        CHECK38(norm,m*1152);matrix(V("ffn_up.weight"),norm,work,m);CHECK38(work,m*4304);RUN(gelu38,m*4304,width,work,V("ffn_up.bias"));
        CHECK38(work,m*4304);matrix(V("ffn_down.weight"),work,res,m);CHECK38(res,m*1152);RUN(residual38,m*1152,NULL,input,res,V("ffn_down.bias"));
    }
    RUN(ln38,m*32,NULL,input,P("v.post_ln.weight"),P("v.post_ln.bias"),norm);
    matrix(P("mm.0.weight"),norm,work,m/4);width[0]=4608;if(getenv("Q38_TANHMERGE"))RUN(gelu38,m*1152,width,work,P("mm.0.bias"));else RUN(gelue38,m*1152,width,work,P("mm.0.bias"));
    matrix(P("mm.2.weight"),work,visual,m/4);RUN(vbias38,m/4*5120,NULL,visual,P("mm.2.bias"));
    finish(cb);
    fprintf(stderr,"vision %ux%u %.4f s GPU\n",imageWidth,imageHeight,cb.GPUEndTime-cb.GPUStartTime);
}
