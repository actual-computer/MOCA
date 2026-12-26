// One active coordinate gives a closed-form delta update and equal attention scores.
static int tiny(void){
    init(NULL,NULL,0);
    View data=allocv(10240),zero=allocv(48),s=allocv(6144*128),out=allocv(6144);
    float *p=data.b.contents;p[0]=p[2048]=1;p[4096]=2;
    View query=allocv(12288),k=allocv(2048),v=allocv(2048),y=allocv(6144);
    p=v.b.contents;p[0]=2;p[1024]=6;
    uint32_t cfg[]={2,0,0,0};
    id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
    RUN(delta38,196608,NULL,data,zero,zero,zero,zero,s,out,s);
    RUN(att38,768,cfg,query,k,v,y);
    finish(cb);
    if(cb.error || !(fabs(((float *)out.b.contents)[0]-1/sqrt(128))<1e-6) || ((float *)y.b.contents)[0]!=2)return 1;
    puts("DeltaNet and gated attention goldens passed");return 0;
}
static NSData *snapshot(int pos,int row){
    NSMutableData *d=[NSMutableData data];
    for(int l=0;l<64;l++){
        if(l%4==3){
            [d appendBytes:keys[l].b.contents length:pos*4096];
            [d appendBytes:values[l].b.contents length:pos*4096];
        }else{
            [d appendBytes:history[l].b.contents length:30720*4];
            [d appendBytes:state[l].b.contents length:6144*128*4];
        }
    }
    [d appendBytes:(float *)logits.b.contents+row*248320 length:248320*4];return d;
}
static int rollback(const char *dir,const char *quant){
    init(dir,quant,8);if(!mtpInit(dir,8))return 2;
    step(9707,0,1);NSData *first=snapshot(1,0);
    step(11,1,1);NSData *second=snapshot(2,0);
    for(int candidate=10;candidate<=11;candidate++){
        for(int l=0;l<64;l++)if(l%4!=3){
            memset(history[l].b.contents,0,30720*4);memset(state[l].b.contents,0,6144*128*4);
        }
        draft=candidate;step(9707,0,1);
        if(![first isEqualToData:snapshot(1,0)])return 3;
        draft=-1;if(candidate==11)acceptBank();else step(11,1,1);
        if(![second isEqualToData:snapshot(2,candidate==11)])return 4;
    }
    puts("accept and reject: exact history, state, KV and logits");return 0;
}
// Compare the half-activation GEMM against the float-activation MPP path on real tensors.
static int mmtest(const char *dir,const char *quant){
    init(dir,quant,8);
    const char *names[]={"attn_qkv.weight","ffn_gate.weight","ffn_down.weight","attn_gate.weight","ssm_alpha.weight"};
    unsigned rows=200;View in=allocv(rows*17408),a=allocv(rows*17408),b=allocv(rows*17408);
    halfScratch=allocv(256*17408/2);
    for(int t=0;t<5;t++){
        View w=tensor(0,names[t]);unsigned K=w.t->dim[0],N=w.t->dim[1];
        float *p=in.b.contents;for(unsigned i=0;i<rows*K;i++)p[i]=sinf(i*0.37f)+0.1f*cosf(i*1.3f);
        id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
        halfGemm=0;matrix(w,in,a,rows);halfGemm=1;matrix(w,in,b,rows);halfGemm=0;finish(cb);
        double e=0,s=0;float *x=a.b.contents,*y=b.b.contents;
        for(unsigned i=0;i<rows*N;i++){e+=(x[i]-y[i])*(double)(x[i]-y[i]);s+=x[i]*(double)x[i];}
        printf("%s type %u K %u N %u relL2 %g a0 %g b0 %g\n",names[t],w.t->type,K,N,sqrt(e/s),x[0],y[0]);
    }
    return 0;
}
// Bandwidth of one projection family over all layers (distinct weights, no cache reuse).
static int gemvbench(const char *dir,const char *quant,const char *suffix,const char *kernel){
    init(dir,quant,8);double best=1e9;size_t bytes=0;
    for(int rep=0;rep<7;rep++){
        id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);bytes=0;
        for(int l=0;l<64;l++){
            const QTensor *t0=NULL;for(int i=0;i<2&&!t0;i++){char nm[128];snprintf(nm,sizeof nm,"blk.%d.%s",l,suffix);t0=q_find(&shards[i],nm);}
            if(!t0)continue;{const char *f=getenv("Q38_BTYPE");if(f&&(int)t0->type!=atoi(f))continue;}View w=tensor(l,suffix);bytes+=w.t->bytes;
            if(!strcmp(kernel,"default"))mv(w,n,ff);
            else{const QTensor *t=w.t;uint32_t cfg[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],1};View args[]={w,n,ff};
                unsigned nr=strstr(kernel,"x4")?4:strstr(kernel,"x2")?2:1;dispatch(@(kernel),32*cfg[1]/nr,groupSize,cfg,3,args);}
        }
        finish(cb);double s=cb.GPUEndTime-cb.GPUStartTime;if(s<best)best=s;
    }
    printf("%s %s %.1f MB best %.3f ms %.1f GB/s\n",suffix,kernel,bytes/1e6,best*1e3,bytes/best/1e9);return 0;
}
