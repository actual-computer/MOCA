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
// mincore reports unified-memory mapping residency, not GPU-private physical usage.
static void memoryReport(const char *phase){
    if(!getenv("Q38_MEMORY"))return;
    size_t page=getpagesize(),total=0,resident=0;
    char flags[4096];
    for(int i=0;i<2;i++){
        size_t pages=maps[i].length/page;
        for(size_t start=0;start<pages;start+=sizeof flags){
            size_t n=MIN(sizeof flags,pages-start);
            if(mincore((char *)maps[i].contents+start*page,n*page,flags)){
                perror("Q38_MEMORY mincore");return;
            }
            for(size_t j=0;j<n;j++)resident+=(flags[j]&1);
            total+=n;
        }
    }
    fprintf(stderr,"memory %s metal_allocated=%zu recommended_working_set=%llu resident_pages=%zu/%zu page_bytes=%zu\n",
            phase,(size_t)dev.currentAllocatedSize,(unsigned long long)dev.recommendedMaxWorkingSetSize,resident,total,page);
}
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
static const char *skipKernels;
static void dispatch(NSString *name,unsigned threads,unsigned group,const uint32_t *cfg,int count,View *views){
    if(skipKernels && strstr(skipKernels,name.UTF8String))return;
    profMark(name);
    [enc setComputePipelineState:pipes[name]];
    for(int j=0;j<count;j++)[enc setBuffer:views[j].b offset:views[j].off atIndex:j];
    if(cfg)[enc setBytes:cfg length:16 atIndex:count];
    [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
#define RUN(name,n,cfg,...) do{View args[]={__VA_ARGS__};dispatch(@#name,n,(n)<256?(n):256,cfg,sizeof(args)/sizeof(View),args);}while(0)
static int draft=-1,q4rows=1,fused=1,asyncSlot=-1,halfAct;
static id<MTLCommandBuffer> lastCB;
static View altH[64],altS[64];
static const char *skipList;
static void mv(View w,View x,View y){
    const QTensor *t=w.t;
    if(skipList && strstr(skipList,t->name+(strncmp(t->name,"blk.",4)?0:(strchr(t->name+4,'.')-t->name+1))))return;uint32_t cfg[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],draft>=0?2:1};
    if(draft<0 && t->type==12 && q4rows>1 && cfg[1]%q4rows==0){
        View args[]={w,x,y};profTag=t->name;dispatch(q4rows==4?@"gemv12x4":@"gemv12x2",32*cfg[1]/q4rows,groupSize,cfg,3,args);profTag=NULL;return;
    }
    View args[]={w,x,y};profTag=t->name;dispatch((draft>=0?(t->type==8?@"pair8":t->type==12?@"pair12":@"pair14"):(t->type==8?@"gemv8":t->type==12?@"gemv12":@"gemv14")),32*cfg[1],groupSize,cfg,3,args);profTag=NULL;
}
static View nh,tokSlots,attPart,x,n,q,z,a,b,o,tmp,ff,up,logits,history[64],state[64],keys[64],values[64];
static void init(const char *dir,const char *quant,int cap){
    uncached=getenv("Q38_UNCACHED")!=NULL;skipList=getenv("Q38_SKIP");skipKernels=getenv("Q38_SKIPK");if(getenv("Q38_UNFUSED"))fused=0;halfAct=getenv("Q38_HALFX")!=NULL;if(getenv("Q38_Q4ROWS"))q4rows=atoi(getenv("Q38_Q4ROWS"));
    if(getenv("Q38_GROUP")){
        groupSize=atoi(getenv("Q38_GROUP"));
        if(groupSize!=32 && groupSize!=64 && groupSize!=128 && groupSize!=256)exit(2);
    }
    dev=MTLCreateSystemDefaultDevice();queue=[dev newCommandQueue];pipes=[NSMutableDictionary dictionary];
    NSError *err=nil;NSMutableString *src=[NSMutableString string];
    for(NSString *file in @[@"quant.metal",@"decode.metal",@"prefill.metal",@"vision.metal",@"mpp.metal"]){NSString *s=[NSString stringWithContentsOfFile:[[[NSProcessInfo.processInfo.arguments firstObject] stringByDeletingLastPathComponent] stringByAppendingPathComponent:file] encoding:NSUTF8StringEncoding error:&err];if(!s){NSLog(@"%@",err);exit(1);}[src appendString:s];}
    MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=(MTLLanguageVersion)0x40000;id<MTLLibrary> lib=[dev newLibraryWithSource:src options:opts error:&err];if(!lib){NSLog(@"%@",err);exit(1);}
    // Projections shared by greedy (one row) and verification (two rows) are compiled without
    // fast math: otherwise the two template instances contract differently and spec != greedy.
    MTLCompileOptions *safe=[MTLCompileOptions new];safe.languageVersion=opts.languageVersion;safe.fastMathEnabled=NO;
    id<MTLLibrary> exact=[dev newLibraryWithSource:src options:safe error:&err];if(!exact){NSLog(@"%@",err);exit(1);}
    NSSet *exactNames=[NSSet setWithArray:@[@"gemv8",@"gemv12",@"gemv14",@"pair8",@"pair12",@"pair14",@"mgemv38",@"gateup38"]];
    for(NSString *name in lib.functionNames){id<MTLLibrary> from=[exactNames containsObject:name]&&!getenv("Q38_FASTPROJ")?exact:lib;id ps=[dev newComputePipelineStateWithFunction:[from newFunctionWithName:name] error:&err];if(!ps){NSLog(@"%@",err);exit(1);}pipes[name]=ps;}
    if(!dir)return;
    for(int i=0;i<2;i++){
        char path[4096];snprintf(path,sizeof path,"%s/qwen3.8-27b-%s-%05d-of-00002.gguf",dir,quant,i+1);
        QShard *s=shards+i;if(!q_open(s,path)){fprintf(stderr,"cannot load %s\n",path);exit(1);}
    }
    if(!q_schema(shards,Q_TEXT))exit(1);
    for(int i=0;i<2;i++){
        QShard *s=shards+i;
        size_t p=getpagesize();maps[i]=[dev newBufferWithBytesNoCopy:(void *)s->data length:(s->length+p-1)&~(p-1) options:0 deallocator:nil];if(!maps[i])exit(1);
    }
    if(!getenv("Q38_NOTOUCH")){
        // Separate queue: mapping work overlaps tokenization, image decode and the vision tower.
        static id<MTLCommandQueue> side;side=[dev newCommandQueue];id<MTLCommandBuffer> cb=[side commandBuffer];
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];View sink=allocv(4);
        for(int i=0;i<2;i++){[e setComputePipelineState:pipes[@"touch38"]];[e setBuffer:maps[i] offset:0 atIndex:0];[e setBuffer:sink.b offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(shards[i].length/16384,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];}
        [e endEncoding];double t0=NSProcessInfo.processInfo.systemUptime;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c){if(getenv("Q38_TOUCHLOG"))fprintf(stderr,"touch %.3f s gpu %.3f\n",NSProcessInfo.processInfo.systemUptime-t0,c.GPUEndTime-c.GPUStartTime);}];[cb commit];
    }
    x=allocv(2*5120);n=allocv(2*5120);q=allocv(2*12288);z=allocv(2*6144);a=allocv(2*48);b=allocv(2*48);o=allocv(2*6144);tmp=allocv(2*5120);ff=allocv(2*17408);up=allocv(2*17408);logits=allocv(2*248320);tokSlots=allocv(65600);nh=allocv(5120);attPart=allocv((size_t)2*24*((cap+127)/128+1)*258);
    for(int l=0;l<64;l++)if(l%4==3){keys[l]=allocv(cap*1024);values[l]=allocv(cap*1024);}else{history[l]=allocv(30720);state[l]=allocv(6144*128);}
}
#define W(s) tensor(l,s)

static BOOL skipped(NSString *name){return skipKernels && strstr(skipKernels,name.UTF8String);}
static void addrms(View xv,View t,View w,View y,unsigned rows,unsigned add){
    if(skipped(@"addrms38"))return;
    profMark(@"addrms38");[enc setComputePipelineState:pipes[@"addrms38"]];
    View v[]={xv,t,w,y};for(int j=0;j<4;j++)[enc setBuffer:v[j].b offset:v[j].off atIndex:j];
    uint32_t c[]={add,halfAct,0,0};[enc setBytes:c length:16 atIndex:4];[enc setBuffer:nh.b offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
}
static void mgemv(View *w,int count,View input,View *out,unsigned rows,View hist,View cw,View alt){
    uint32_t cfg[16]={0};unsigned total=0;
    for(int s2=0;s2<count;s2++){const QTensor *t=w[s2].t;cfg[4*s2]=t->dim[0];cfg[4*s2+1]=t->dim[1];cfg[4*s2+2]=t->bytes/t->dim[1];cfg[4*s2+3]=t->type;total+=t->dim[1];}
    if(skipped(@"mgemv38"))return;
    profTag=w[0].t->name;profMark(@"mgemv38");profTag=NULL;[enc setComputePipelineState:pipes[@"mgemv38"]];
    for(int j=0;j<4;j++){View v=w[j<count?j:0];[enc setBuffer:v.b offset:v.off atIndex:j];}
    [enc setBuffer:input.b offset:input.off atIndex:4];
    for(int j=0;j<4;j++){View v=out[j<count?j:0];[enc setBuffer:v.b offset:v.off atIndex:5+j];}
    [enc setBytes:cfg length:64 atIndex:9];
    uint32_t ctl[]={count,rows,hist.b?1:0,0};[enc setBytes:ctl length:16 atIndex:10];
    View e[]={hist.b?hist:input,hist.b?cw:input,alt.b?alt:input};for(int j=0;j<3;j++)[enc setBuffer:e[j].b offset:e[j].off atIndex:11+j];
    [enc dispatchThreads:MTLSizeMake(total*32,1,1) threadsPerThreadgroup:MTLSizeMake(groupSize,1,1)];
}
static void gateup(View g,View u,View input,View out,unsigned rows){
    if(skipped(@"gateup38"))return;
    uint32_t cfg[8];const QTensor *t[]={g.t,u.t};for(int j=0;j<2;j++){cfg[4*j]=t[j]->dim[0];cfg[4*j+1]=t[j]->dim[1];cfg[4*j+2]=t[j]->bytes/t[j]->dim[1];cfg[4*j+3]=t[j]->type;}
    profTag=g.t->name;profMark(@"gateup38");profTag=NULL;[enc setComputePipelineState:pipes[@"gateup38"]];
    View v[]={g,u,input,out};for(int j=0;j<4;j++)[enc setBuffer:v[j].b offset:v[j].off atIndex:j];
    [enc setBytes:cfg length:32 atIndex:4];uint32_t ctl[]={0,rows,halfAct?2:0,0};[enc setBytes:ctl length:16 atIndex:5];[enc setBuffer:nh.b offset:0 atIndex:6];
    [enc dispatchThreads:MTLSizeMake(cfg[1]*32,1,1) threadsPerThreadgroup:MTLSizeMake(getenv("Q38_GUGROUP")?atoi(getenv("Q38_GUGROUP")):groupSize,1,1)];
}
static void deltagate(View qv,View av,View bv,View bias,View neg,View st,View outv,View next,View nw,View zv){
    if(skipped(@"deltagate38"))return;
    profMark(@"deltagate38");[enc setComputePipelineState:pipes[@"deltagate38"]];
    View v[]={qv,av,bv,bias,neg,st,outv,next,nw,zv};for(int j=0;j<10;j++)[enc setBuffer:v[j].b offset:v[j].off atIndex:j];
    [enc dispatchThreadgroups:MTLSizeMake(48,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
}
static unsigned visionBase,visionGrid;
static double step(int token,int pos,int output){@autoreleasepool {
    id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
    View ew=tensor(-1,"token_embd.weight");uint32_t type[]={ew.t->type,0,0,0};
    if(asyncSlot>=0){uint32_t c[]={ew.t->type,(uint32_t)(ew.t->bytes/248320),(uint32_t)asyncSlot,0};RUN(embedi38,5120,c,ew,tokSlots,x);}
    else RUN(embed,5120,type,at(ew,token*(ew.t->bytes/248320)),x);
    unsigned rows=draft>=0?2:1;
    if(rows==2)RUN(embed,5120,type,at(ew,draft*(ew.t->bytes/248320)),at(x,20480));
    if(fused){
        View none={0};
        for(int l=0;l<64;l++){
            addrms(x,tmp,W("attn_norm.weight"),n,rows,l>0);
            if(l%4==3){
                View k=at(keys[l],pos*4096),v=at(values[l],pos*4096);
                View ws[]={W("attn_q.weight"),W("attn_k.weight"),W("attn_v.weight")},os[]={q,k,v};mgemv(ws,3,n,os,rows,none,none,none);
                uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,rows*768,cfg,q,W("attn_q_norm.weight"));
                cfg[0]=256;RUN(rope38,rows*128,cfg,k,W("attn_k_norm.weight"));
                unsigned chunk=128,chunks=(pos+rows+chunk-1)/chunk;uint32_t ac[]={pos+1,chunk,chunks,0};
                if(!skipped(@"attpart38")){
                profMark(@"attpart38");[enc setComputePipelineState:pipes[@"attpart38"]];
                View pa[]={q,keys[l],values[l],attPart};for(int j=0;j<4;j++)[enc setBuffer:pa[j].b offset:pa[j].off atIndex:j];
                [enc setBytes:ac length:16 atIndex:4];[enc dispatchThreadgroups:MTLSizeMake(chunks,24,rows) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                profMark(@"attjoin38");[enc setComputePipelineState:pipes[@"attjoin38"]];
                View pj[]={q,attPart,o};for(int j=0;j<3;j++)[enc setBuffer:pj[j].b offset:pj[j].off atIndex:j];
                [enc setBytes:ac length:16 atIndex:3];[enc dispatchThreadgroups:MTLSizeMake(24,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                mv(W("attn_output.weight"),o,tmp);
            }else{
                View ws[]={W("attn_qkv.weight"),W("attn_gate.weight"),W("ssm_alpha.weight"),W("ssm_beta.weight")},os[]={q,z,a,b};
                mgemv(ws,4,n,os,rows,history[l],W("ssm_conv1d.weight"),rows==2?altH[l]:none);
                deltagate(q,a,b,W("ssm_dt.bias"),W("ssm_a"),state[l],o,state[l],W("ssm_norm.weight"),z);
                if(rows==2)deltagate(at(q,40960),at(a,192),at(b,192),W("ssm_dt.bias"),W("ssm_a"),state[l],at(o,24576),altS[l],W("ssm_norm.weight"),at(z,24576));
                mv(W("ssm_out.weight"),o,tmp);
            }
            addrms(x,tmp,W("post_attention_norm.weight"),n,rows,1);
            gateup(W("ffn_gate.weight"),W("ffn_up.weight"),n,ff,rows);
            mv(W("ffn_down.weight"),ff,tmp);
        }
        if(output){addrms(x,tmp,tensor(-1,"output_norm.weight"),n,rows,1);mv(tensor(-1,"output.weight"),n,logits);}
        else{
            // Keep x the final residual for the MTP head.
            View nn=n;addrms(x,tmp,tensor(-1,"output_norm.weight"),nn,rows,1);
        }
    }else
    for(int l=0;l<64;l++){
        RUN(rms,rows*32,NULL,x,W("attn_norm.weight"),n);
        if(l%4==3){
            View k=at(keys[l],pos*4096),v=at(values[l],pos*4096);
            mv(W("attn_q.weight"),n,q);mv(W("attn_k.weight"),n,k);mv(W("attn_v.weight"),n,v);
            uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,rows*768,cfg,q,W("attn_q_norm.weight"));
            cfg[0]=256;RUN(rope38,rows*128,cfg,k,W("attn_k_norm.weight"));
            if(getenv("Q38_OLDATT")){cfg[0]=pos+1;RUN(att38,rows*768,cfg,q,keys[l],values[l],o);}
            else{
                unsigned chunk=128,chunks=(pos+rows+chunk-1)/chunk;uint32_t ac[]={pos+1,chunk,chunks,0};
                profMark(@"attpart38");[enc setComputePipelineState:pipes[@"attpart38"]];
                View pa[]={q,keys[l],values[l],attPart};for(int j=0;j<4;j++)[enc setBuffer:pa[j].b offset:pa[j].off atIndex:j];
                [enc setBytes:ac length:16 atIndex:4];[enc dispatchThreadgroups:MTLSizeMake(chunks,24,rows) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                profMark(@"attjoin38");[enc setComputePipelineState:pipes[@"attjoin38"]];
                View pj[]={q,attPart,o};for(int j=0;j<3;j++)[enc setBuffer:pj[j].b offset:pj[j].off atIndex:j];
                [enc setBytes:ac length:16 atIndex:3];[enc dispatchThreadgroups:MTLSizeMake(24,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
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
    if(!fused && output){RUN(rms,rows*32,NULL,x,tensor(-1,"output_norm.weight"),n);mv(tensor(-1,"output.weight"),n,logits);}
    if(asyncSlot>=0){
        profMark(@"argmax38");[enc setComputePipelineState:pipes[@"argmax38"]];[enc setBuffer:logits.b offset:0 atIndex:0];[enc setBuffer:tokSlots.b offset:0 atIndex:1];
        uint32_t c[]={(uint32_t)asyncSlot+1,0,0,0};[enc setBytes:c length:16 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        [enc endEncoding];enc=nil;[cb commit];lastCB=cb;return 0;
    }
    finish(cb);return cb.GPUEndTime-cb.GPUStartTime;
}}
// Greedy decode with the next step encoded while the current one runs. Returns tokens made.
// The step after a stop token may already be queued; it only advances scratch state.
static int greedy(int token,int pos,int limit,int *out,double *gpu,int stop){
    int *slots=tokSlots.b.contents;slots[0]=token;int made=0;id<MTLCommandBuffer> prev=nil;
    for(int i=0;i<=limit;i++){
        id<MTLCommandBuffer> cur=nil;
        if(i<limit && i<65536){asyncSlot=i;step(0,pos+i,1);asyncSlot=-1;cur=lastCB;}
        if(prev){
            [prev waitUntilCompleted];if(prev.error){NSLog(@"%@",prev.error);exit(1);}
            if(gpu)*gpu+=prev.GPUEndTime-prev.GPUStartTime;
            int t=slots[i];out[made++]=t;
            if(stop && (t==248046 || t==248044)){if(cur)[cur waitUntilCompleted];return made;}
        }
        prev=cur;
    }
    return made;
}
#define q_open(s,path) q_open_aux(s,path,Q_VISION)
#include "vision.inc"
#undef q_open
#ifdef Q38_TRI_BENCH
#include "tri.inc"
#endif
#include "prompt.inc"
#define q_open(s,path) q_open_aux(s,path,Q_MTP)
#include "chat.inc"
#undef q_open
#include "checks.inc"
int main(int argc,char **argv){@autoreleasepool {
    if(argc==2 && !strcmp(argv[1],"tiny"))return tiny();
    if(argc==6 && !strcmp(argv[3],"gemvbench"))return gemvbench(argv[1],argv[2],argv[4],argv[5]);
    if(argc==4 && !strcmp(argv[3],"mmtest"))return mmtest(argv[1],argv[2]);
    if(argc==4 && !strcmp(argv[3],"rollback"))return rollback(argv[1],argv[2]);
    if(argc==11 && !strcmp(argv[3],"chat"))return chat(argv);
    if(argc==6 && !strcmp(argv[3],"vision")){
        init(argv[1],argv[2],1);vision(argv[1],argv[5],32768);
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
    memoryReport("initialized");
    if(pos && getenv("Q38_WARM")){
        // Touch every weight page once, then restore an empty recurrent state.
        prompt(ids,pos);
        for(int l=0;l<64;l++)if(l%4!=3){memset(history[l].b.contents,0,30720*4);memset(state[l].b.contents,0,6144*128*4);}
    }
    double pre=NSProcessInfo.processInfo.systemUptime;gpuSeconds=0;
    if(pos)prompt(ids,pos);
    fprintf(stderr,"prefill %d %.4f s gpu %.4f s\n",pos,NSProcessInfo.processInfo.systemUptime-pre,gpuSeconds);
    memoryReport("prefilled");
    double start=NSProcessInfo.processInfo.systemUptime;
    if(!getenv("Q38_SYNC")){
        gpu+=step(token,pos++,1);float *v=logits.b.contents;
        {FILE *f=fopen(argv[4],"wb");if(!f || fwrite(v,4,248320,f)!=248320 || fclose(f))return 3;}
        token=0;for(int j=1;j<248320;j++)if(v[j]>v[token])token=j;
        printf("%d ",token);
        static int made[65536];int count=gen>1?greedy(token,pos,gen-1,made,&gpu,0):0;
        for(int i=0;i<count;i++)printf("%d ",made[i]);
    }else
    for(int i=0;i<gen;i++){
        gpu+=step(token,pos++,1);float *v=logits.b.contents;
        if(!i){FILE *f=fopen(argv[4],"wb");if(!f || fwrite(v,4,248320,f)!=248320 || fclose(f))return 3;}
        token=0;for(int j=1;j<248320;j++)if(v[j]>v[token])token=j;
        printf("%d ",token);
    }
    printf("gpu %.3f wall %.3f tok/s\n",gen/gpu,gen/(NSProcessInfo.processInfo.systemUptime-start));return 0;
}}
