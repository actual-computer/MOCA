// Chunk-local scratch is separate from the greedy path. Padding never advances state.
static View halfScratch;
static int halfGemm;
static void matrix(View w,View input,View result,unsigned rows){
    const QTensor *t=w.t;
    if(halfGemm){
        uint32_t shape[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],t->type};
        RUN(tohalf38,rows*shape[0]/4,NULL,input,halfScratch);
        profTag=t->name;profMark(@"gemm38");profTag=NULL;
        [enc setComputePipelineState:pipes[@"gemm38"]];
        [enc setBuffer:w.b offset:w.off atIndex:0];[enc setBuffer:halfScratch.b offset:0 atIndex:1];
        [enc setBuffer:result.b offset:result.off atIndex:2];[enc setBytes:shape length:16 atIndex:3];[enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((shape[1]+63)/64,(rows+127)/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    uint32_t shape[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],t->type};
    if(!getenv("Q38_SIMD") && !getenv("Q38_OLDVIS")){
        uint32_t shape[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],t->type};
        profTag=t->name;profMark(@"gemmf38");profTag=NULL;
        [enc setComputePipelineState:pipes[@"gemmf38"]];
        [enc setBuffer:w.b offset:w.off atIndex:0];[enc setBuffer:input.b offset:input.off atIndex:1];
        [enc setBuffer:result.b offset:result.off atIndex:2];[enc setBytes:shape length:16 atIndex:3];[enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((shape[1]+63)/64,(rows+127)/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    BOOL mpp=!getenv("Q38_SIMD");
    profTag=t->name;profMark(mpp?@"mpp38":@"mm38");profTag=NULL;
    [enc setComputePipelineState:pipes[mpp?@"mpp38":@"mm38"]];
    [enc setBuffer:w.b offset:w.off atIndex:0];
    [enc setBuffer:input.b offset:input.off atIndex:1];
    [enc setBuffer:result.b offset:result.off atIndex:2];
    [enc setBytes:shape length:16 atIndex:3];
    if(mpp)[enc setBytes:&rows length:4 atIndex:4];
    MTLSize tiles=mpp?MTLSizeMake((shape[1]+63)/64,(rows+63)/64,1):MTLSizeMake(shape[1]/16,(rows+31)/32,1);
    [enc dispatchThreadgroups:tiles threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
static void prompt(const int *ids,unsigned length){
    enum { BLOCK=256 };
    View input=allocv(BLOCK*5120),norm=allocv(BLOCK*5120),query=allocv(BLOCK*12288),gate=allocv(BLOCK*6144),result=allocv(BLOCK*6144),res=allocv(BLOCK*5120),alpha=allocv(BLOCK*48),beta=allocv(BLOCK*48),f=allocv(BLOCK*17408),u=allocv(BLOCK*17408);
    View ew=tensor(-1,"token_embd.weight");
    halfGemm=!getenv("Q38_OLDMM");if(halfGemm && !halfScratch.b)halfScratch=allocv(BLOCK*17408/2);
    for(unsigned pos=0;pos<length;pos+=BLOCK)@autoreleasepool {
        unsigned m=MIN(length-pos,BLOCK);
        uint32_t nr[]={m,0,0,0},type[]={ew.t->type,0,0,0};
        id<MTLCommandBuffer> cb=[queue commandBuffer];enc=begin(cb);
        for(unsigned j=0;j<m;j++){
            if(ids[pos+j]==-1){
                if(pos+j<imageStart || pos+j-imageStart>=imageWidth*imageHeight)exit(2);
                memcpy((char *)input.b.contents+j*20480,(char *)visual.b.contents+(pos+j-imageStart)*20480,20480);
            }else RUN(embed,5120,type,at(ew,ids[pos+j]*(ew.t->bytes/248320)),at(input,j*20480));
        }
        for(int l=0;l<64;l++){
            RUN(rms,32*m,NULL,input,W("attn_norm.weight"),norm);
            if(l%4==3){
                View k=at(keys[l],pos*4096),v=at(values[l],pos*4096);
                matrix(W("attn_q.weight"),norm,query,m);matrix(W("attn_k.weight"),norm,k,m);matrix(W("attn_v.weight"),norm,v,m);
                uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,768*m,cfg,query,W("attn_q_norm.weight"));
                cfg[0]=256;RUN(rope38,128*m,cfg,k,W("attn_k_norm.weight"));
                if(getenv("Q38_OLDATT")){cfg[0]=pos+1;RUN(att38,768*m,cfg,query,keys[l],values[l],result);}
                else{
                    uint32_t fc[]={pos,m,0,0};BOOL fm=!getenv("Q38_SIMDATT");profMark(fm?@"flashmpp38":@"flash38");[enc setComputePipelineState:pipes[fm?@"flashmpp38":@"flash38"]];
                    View fa[]={query,keys[l],values[l],result};for(int j=0;j<4;j++)[enc setBuffer:fa[j].b offset:fa[j].off atIndex:j];
                    [enc setBytes:fc length:16 atIndex:4];if(fm)[enc dispatchThreadgroups:MTLSizeMake((m+31)/32,24,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];else [enc dispatchThreadgroups:MTLSizeMake((m+7)/8,4,1) threadsPerThreadgroup:MTLSizeMake(192,1,1)];
                }
                matrix(W("attn_output.weight"),result,res,m);
            }else{
                matrix(W("attn_qkv.weight"),norm,query,m);matrix(W("attn_gate.weight"),norm,gate,m);
                matrix(W("ssm_alpha.weight"),norm,alpha,m);matrix(W("ssm_beta.weight"),norm,beta,m);
                RUN(convscan38,10240,nr,query,history[l],W("ssm_conv1d.weight"));
                RUN(scan38,196608,nr,query,alpha,beta,W("ssm_dt.bias"),W("ssm_a"),state[l],result);
                RUN(gate38,1536*m,NULL,result,W("ssm_norm.weight"),gate);
                matrix(W("ssm_out.weight"),result,res,m);
            }
            RUN(add38,5120*m,NULL,input,res);RUN(rms,32*m,NULL,input,W("post_attention_norm.weight"),norm);
            matrix(W("ffn_gate.weight"),norm,f,m);matrix(W("ffn_up.weight"),norm,u,m);
            RUN(swiglu,17408*m,NULL,f,u);matrix(W("ffn_down.weight"),f,res,m);RUN(add38,5120*m,NULL,input,res);
        }
        finish(cb);
    }
    halfGemm=0;
}
