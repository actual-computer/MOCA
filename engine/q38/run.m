#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <unistd.h>
#include "gguf.h"
#include <mach/mach_time.h>
typedef id<MTLBuffer> Buf;
typedef struct { Buf b; size_t off; const QTensor *t; } View;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputeCommandEncoder> enc;
static NSMutableDictionary *pipes;
static QShard shards[2];
static Buf maps[2];
static View allocv(size_t n){Buf b=[dev newBufferWithLength:n*4 options:0];if(!b)abort();return (View){b,0,NULL};}
static View at(View v,size_t offset){v.off+=offset;return v;}
static View lookup(int l,const char *suffix){
    char name[128];if(l<0)snprintf(name,sizeof name,"%s",suffix);else snprintf(name,sizeof name,"blk.%d.%s",l,suffix);
    for(int i=0;i<2;i++){
        const QTensor *t=q_find(&shards[i],name);
        if(t)return (View){maps[i],t->offset,t};
    }
    fprintf(stderr,"missing %s\n",name);exit(2);
}
static unsigned groupSize=256;
static BOOL uncached;
static View tensor(int l,const char *suffix){
    static View cache[65][64];static const char *names[65][64];
    if(uncached)return lookup(l,suffix);
    int row=l+1;
    for(int i=0;i<64;i++){
        if(names[row][i]==suffix)return cache[row][i];
        if(!names[row][i]){
            names[row][i]=suffix;cache[row][i]=lookup(l,suffix);return cache[row][i];
        }
    }
    return lookup(l,suffix);
}
#include "prof.inc"
static void dispatch(NSString *name,unsigned threads,unsigned group,const uint32_t *cfg,int count,View *views){
    profMark(name);
    [enc setComputePipelineState:pipes[name]];
    for(int j=0;j<count;j++)[enc setBuffer:views[j].b offset:views[j].off atIndex:j];
    if(cfg)[enc setBytes:cfg length:16 atIndex:count];
    [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
#define RUN(name,n,cfg,...) do{View args[]={__VA_ARGS__};dispatch(@#name,n,(n)<256?(n):256,cfg,sizeof(args)/sizeof(View),args);}while(0)
static int draft=-1;
static View altH[64],altS[64];
static void mv(View w,View x,View y){
    const QTensor *t=w.t;uint32_t cfg[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],draft>=0?2:1};
    View args[]={w,x,y};profTag=t->name;dispatch((draft>=0?(t->type==8?@"pair8":t->type==12?@"pair12":@"pair14"):(t->type==8?@"gemv8":t->type==12?@"gemv12":@"gemv14")),32*cfg[1],groupSize,cfg,3,args);profTag=NULL;
}
static View x,n,q,z,a,b,o,tmp,ff,up,logits,history[64],state[64],keys[64],values[64];
static void init(const char *dir,const char *quant,int cap){
    uncached=getenv("Q38_UNCACHED")!=NULL;
    if(getenv("Q38_GROUP")){
        groupSize=atoi(getenv("Q38_GROUP"));
        if(groupSize!=32 && groupSize!=64 && groupSize!=128 && groupSize!=256)exit(2);
    }
    dev=MTLCreateSystemDefaultDevice();queue=[dev newCommandQueue];pipes=[NSMutableDictionary dictionary];
    NSError *err=nil;NSMutableString *src=[NSMutableString string];
    for(NSString *file in @[@"quant.metal",@"decode.metal",@"prefill.metal",@"vision.metal",@"mpp.metal"]){NSString *s=[NSString stringWithContentsOfFile:[[[NSProcessInfo.processInfo.arguments firstObject] stringByDeletingLastPathComponent] stringByAppendingPathComponent:file] encoding:NSUTF8StringEncoding error:&err];if(!s){NSLog(@"%@",err);exit(1);}[src appendString:s];}
    MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=(MTLLanguageVersion)0x40000;id<MTLLibrary> lib=[dev newLibraryWithSource:src options:opts error:&err];if(!lib){NSLog(@"%@",err);exit(1);}
    for(NSString *name in lib.functionNames){id ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];if(!ps){NSLog(@"%@",err);exit(1);}pipes[name]=ps;}
    if(!dir)return;
    for(int i=0;i<2;i++){
        char path[4096];snprintf(path,sizeof path,"%s/qwen3.8-27b-%s-%05d-of-00002.gguf",dir,quant,i+1);
        QShard *s=shards+i;if(!q_open(s,path)){fprintf(stderr,"cannot load %s\n",path);exit(1);}
        size_t p=getpagesize();maps[i]=[dev newBufferWithBytesNoCopy:(void *)s->data length:(s->length+p-1)&~(p-1) options:0 deallocator:nil];if(!maps[i])exit(1);
    }
    x=allocv(2*5120);n=allocv(2*5120);q=allocv(2*12288);z=allocv(2*6144);a=allocv(2*48);b=allocv(2*48);o=allocv(2*6144);tmp=allocv(2*5120);ff=allocv(2*17408);up=allocv(2*17408);logits=allocv(2*248320);
    for(int l=0;l<64;l++)if(l%4==3){keys[l]=allocv(cap*1024);values[l]=allocv(cap*1024);}else{history[l]=allocv(30720);state[l]=allocv(6144*128);}
}
#define W(s) tensor(l,s)
static unsigned visionBase,visionGrid;
static double step(int token,int pos,int output){@autoreleasepool {
    id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
    View ew=tensor(-1,"token_embd.weight");uint32_t type[]={ew.t->type,0,0,0};
    RUN(embed,5120,type,at(ew,token*(ew.t->bytes/248320)),x);
    unsigned rows=draft>=0?2:1;
    if(rows==2)RUN(embed,5120,type,at(ew,draft*(ew.t->bytes/248320)),at(x,20480));
    for(int l=0;l<64;l++){
        RUN(rms,rows*32,NULL,x,W("attn_norm.weight"),n);
        if(l%4==3){
            View k=at(keys[l],pos*4096),v=at(values[l],pos*4096);
            mv(W("attn_q.weight"),n,q);mv(W("attn_k.weight"),n,k);mv(W("attn_v.weight"),n,v);
            uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,rows*768,cfg,q,W("attn_q_norm.weight"));
            cfg[0]=256;RUN(rope38,rows*128,cfg,k,W("attn_k_norm.weight"));
            cfg[0]=pos+1;RUN(att38,rows*768,cfg,q,keys[l],values[l],o);
            mv(W("attn_output.weight"),o,tmp);
        }else{
            mv(W("attn_qkv.weight"),n,q);mv(W("attn_gate.weight"),n,z);
            mv(W("ssm_alpha.weight"),n,a);mv(W("ssm_beta.weight"),n,b);
            RUN(conv38,10240,NULL,q,history[l],W("ssm_conv1d.weight"),history[l]);
            RUN(delta38,196608,NULL,q,a,b,W("ssm_dt.bias"),W("ssm_a"),state[l],o,state[l]);
            if(rows==2){
                RUN(conv38,10240,NULL,at(q,40960),history[l],W("ssm_conv1d.weight"),altH[l]);
                RUN(delta38,196608,NULL,at(q,40960),at(a,192),at(b,192),W("ssm_dt.bias"),W("ssm_a"),state[l],at(o,24576),altS[l]);
            }
            RUN(gate38,rows*1536,NULL,o,W("ssm_norm.weight"),z);
            mv(W("ssm_out.weight"),o,tmp);
        }
        RUN(add38,rows*5120,NULL,x,tmp);RUN(rms,rows*32,NULL,x,W("post_attention_norm.weight"),n);
        mv(W("ffn_gate.weight"),n,ff);mv(W("ffn_up.weight"),n,up);RUN(swiglu,rows*17408,NULL,ff,up);
        mv(W("ffn_down.weight"),ff,tmp);RUN(add38,rows*5120,NULL,x,tmp);
    }
    if(output){RUN(rms,rows*32,NULL,x,tensor(-1,"output_norm.weight"),n);mv(tensor(-1,"output.weight"),n,logits);}
    finish(cb);return cb.GPUEndTime-cb.GPUStartTime;
}}
#include "vision.inc"
#include "prompt.inc"
#include "chat.inc"
#include "checks.inc"
int main(int argc,char **argv){@autoreleasepool {
    if(argc==2 && !strcmp(argv[1],"tiny"))return tiny();
    if(argc==4 && !strcmp(argv[3],"mmtest"))return mmtest(argv[1],argv[2]);
    if(argc==4 && !strcmp(argv[3],"rollback"))return rollback(argv[1],argv[2]);
    if(argc==11 && !strcmp(argv[3],"chat"))return chat(argv);
    if(argc==6 && !strcmp(argv[3],"vision")){
        init(argv[1],argv[2],1);vision(argv[1],argv[5]);
        size_t size=(size_t)imageWidth*imageHeight*5120;
        FILE *out=fopen(argv[4],"wb");if(!out||fwrite(visual.b.contents,4,size,out)!=size||fclose(out))return 3;return 0;
    }
    if(argc<6)return 2;
    int gen=atoi(argv[3]);if(gen<1 || gen>65536 || argc>65536)return 2;
    init(argv[1],argv[2],argc+gen+32);
    int pos=argc-6,token=0,ids[65536];double gpu=0;
    for(int i=5;i<argc;i++){
        token=atoi(argv[i]);if(token<0 || token>=248320)return 2;
        ids[i-5]=token;
    }
    double pre=NSProcessInfo.processInfo.systemUptime;
    if(pos)prompt(ids,pos);
    fprintf(stderr,"prefill %d %.4f s\n",pos,NSProcessInfo.processInfo.systemUptime-pre);
    double start=NSProcessInfo.processInfo.systemUptime;
    for(int i=0;i<gen;i++){
        gpu+=step(token,pos++,1);float *v=logits.b.contents;
        if(!i){FILE *f=fopen(argv[4],"wb");if(!f || fwrite(v,4,248320,f)!=248320 || fclose(f))return 3;}
        token=0;for(int j=1;j<248320;j++)if(v[j]>v[token])token=j;
        printf("%d ",token);
    }
    printf("gpu %.3f wall %.3f tok/s\n",gen/gpu,gen/(NSProcessInfo.processInfo.systemUptime-start));return 0;
}}
