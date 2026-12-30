// Chunk-local scratch is separate from the greedy path. Padding never advances state.
static View halfScratch;
static int halfGemm;
static void halfMatricesEx(View *ws,View *rs,int count,View input,unsigned rows,BOOL convert){
    // One half copy of the activations feeds every weight; column tiles are concatenated.
    uint32_t cfg[16]={0},tiles=0;
    for(int j=0;j<count;j++){const QTensor *t=ws[j].t;cfg[4*j]=t->dim[0];cfg[4*j+1]=t->dim[1];cfg[4*j+2]=t->bytes/t->dim[1];cfg[4*j+3]=t->type;tiles+=(cfg[4*j+1]+63)/64;}
    for(int j=count;j<4;j++)cfg[4*j+1]=1u<<30;
    if(convert)RUN(tohalf38,rows*cfg[0]/4,NULL,input,halfScratch);
    View inBuf=convert?halfScratch:input;
    profTag=ws[0].t->name;profMark(@"gemm38");profTag=NULL;
    [enc setComputePipelineState:pipes[@"gemm38"]];
    [enc setBuffer:ws[0].b offset:ws[0].off atIndex:0];[enc setBuffer:inBuf.b offset:inBuf.off atIndex:1];[enc setBuffer:rs[0].b offset:rs[0].off atIndex:2];
    [enc setBytes:cfg length:64 atIndex:3];uint32_t ctl[]={rows,0,0,0};[enc setBytes:ctl length:16 atIndex:4];
    for(int j=1;j<4;j++){View w2=ws[j<count?j:0],r2=rs[j<count?j:0];[enc setBuffer:w2.b offset:w2.off atIndex:3+2*j];[enc setBuffer:r2.b offset:r2.off atIndex:4+2*j];}
    [enc dispatchThreadgroups:MTLSizeMake(tiles,(rows+127)/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}
static void halfMatrices(View *ws,View *rs,int count,View input,unsigned rows){halfMatricesEx(ws,rs,count,input,rows,YES);}
static void matrix(View w,View input,View result,unsigned rows){
    const QTensor *t=w.t;
    if(halfGemm){View ws[]={w},rs[]={result};halfMatrices(ws,rs,1,input,rows);return;}
    if(!getenv("Q38_SIMD") && !getenv("Q38_OLDVIS")){
        uint32_t shape[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],t->type};
        profTag=t->name;profMark(@"gemmf38");profTag=NULL;
        [enc setComputePipelineState:pipes[@"gemmf38"]];
        [enc setBuffer:w.b offset:w.off atIndex:0];[enc setBuffer:input.b offset:input.off atIndex:1];
        [enc setBuffer:result.b offset:result.off atIndex:2];[enc setBytes:shape length:16 atIndex:3];[enc setBytes:&rows length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((shape[1]+63)/64,(rows+127)/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    uint32_t shape[]={t->dim[0],t->dim[1],t->bytes/t->dim[1],t->type};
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
static void matrices(View *ws,View *rs,int count,View input,unsigned rows){
    if(halfGemm){halfMatrices(ws,rs,count,input,rows);return;}
    // The float path has no half scratch and dispatches one projection at a time.
    for(int j=0;j<count;j++)matrix(ws[j],input,rs[j],rows);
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
            if(halfGemm){
                if(l==0)RUN(rmsh38,32*m,NULL,input,W("attn_norm.weight"),halfScratch);
                else RUN(addrmsh38,32*m,NULL,input,res,W("attn_norm.weight"),halfScratch);
            }else{
                if(l>0)RUN(add38,5120*m,NULL,input,res);
                RUN(rms,32*m,NULL,input,W("attn_norm.weight"),norm);
            }
            if(l%4==3){
                View k=at(keys[l],pos*4096),v=at(values[l],pos*4096);
                {View ws[]={W("attn_q.weight"),W("attn_k.weight"),W("attn_v.weight")},rs[]={query,k,v};if(halfGemm)halfMatricesEx(ws,rs,3,halfScratch,m,NO);else matrices(ws,rs,3,norm,m);}
                uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,768*m,cfg,query,W("attn_q_norm.weight"));
                cfg[0]=256;RUN(rope38,128*m,cfg,k,W("attn_k_norm.weight"));
                if(getenv("Q38_OLDATT")){cfg[0]=pos+1;RUN(att38,768*m,cfg,query,keys[l],values[l],result);}
                else{
                    uint32_t fc[]={pos,m,0,0};BOOL fm=!getenv("Q38_SIMDATT");NSString *fk=@"flashmpp38";profMark(fm?fk:@"flash38");[enc setComputePipelineState:pipes[fm?fk:@"flash38"]];
                    View fa[]={query,keys[l],values[l],result};for(int j=0;j<4;j++)[enc setBuffer:fa[j].b offset:fa[j].off atIndex:j];
                    [enc setBytes:fc length:16 atIndex:4];if(fm)[enc dispatchThreadgroups:MTLSizeMake((m+31)/32,24,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];else [enc dispatchThreadgroups:MTLSizeMake((m+7)/8,4,1) threadsPerThreadgroup:MTLSizeMake(192,1,1)];
                }
                matrix(W("attn_output.weight"),result,res,m);
            }else{
                {View ws[]={W("attn_qkv.weight"),W("attn_gate.weight"),W("ssm_alpha.weight"),W("ssm_beta.weight")},rs[]={query,gate,alpha,beta};if(halfGemm)halfMatricesEx(ws,rs,4,halfScratch,m,NO);else matrices(ws,rs,4,norm,m);}
                RUN(convscan38,10240,nr,query,history[l],W("ssm_conv1d.weight"));
                if(getenv("Q38_OLDSCAN"))RUN(scan38,196608,nr,query,alpha,beta,W("ssm_dt.bias"),W("ssm_a"),state[l],result);
                else{
                    RUN(qknorm38,32*32*m,NULL,query);
#ifdef Q38_TRI_BENCH
                    if(getenv("Q38_TRI"))triScan(nr,query,alpha,beta,W("ssm_dt.bias"),W("ssm_a"),state[l],result);
                    else
#endif
                    RUN(scann38,196608,nr,query,alpha,beta,W("ssm_dt.bias"),W("ssm_a"),state[l],result);
                }
                if(halfGemm){
                    RUN(gateh38,1536*m,NULL,result,W("ssm_norm.weight"),gate,halfScratch);
                    View ws[]={W("ssm_out.weight")},rs[]={res};halfMatricesEx(ws,rs,1,halfScratch,m,NO);
                }else{
                    RUN(gate38,1536*m,NULL,result,W("ssm_norm.weight"),gate);
                    matrix(W("ssm_out.weight"),result,res,m);
                }
            }
            if(halfGemm){
                RUN(addrmsh38,32*m,NULL,input,res,W("post_attention_norm.weight"),halfScratch);
                {
                    View wg=W("ffn_gate.weight"),wu=W("ffn_up.weight");
                    const QTensor *tg=wg.t,*tu=wu.t;
                    uint32_t fcfg[]={tg->dim[0],tg->dim[1],(uint32_t)(tg->bytes/tg->dim[1]),tg->type,tu->dim[0],tu->dim[1],(uint32_t)(tu->bytes/tu->dim[1]),tu->type};
                    profTag=tg->name;profMark(@"ffn_swiglu38");profTag=NULL;
                    [enc setComputePipelineState:pipes[@"ffn_swiglu38"]];
                    [enc setBuffer:wg.b offset:wg.off atIndex:0];[enc setBuffer:wu.b offset:wu.off atIndex:1];
                    [enc setBuffer:halfScratch.b offset:0 atIndex:2];[enc setBuffer:f.b offset:0 atIndex:3];
                    [enc setBytes:fcfg length:32 atIndex:4];[enc setBytes:&m length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((fcfg[1]+31)/32,(m+127)/128,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                }
                {View ws[]={W("ffn_down.weight")},rs[]={res};halfMatricesEx(ws,rs,1,f,m,NO);}
            }else{
                RUN(add38,5120*m,NULL,input,res);RUN(rms,32*m,NULL,input,W("post_attention_norm.weight"),norm);
                {View ws[]={W("ffn_gate.weight"),W("ffn_up.weight")},rs[]={f,u};matrices(ws,rs,2,norm,m);}
                RUN(swiglu,17408*m,NULL,f,u);matrix(W("ffn_down.weight"),f,res,m);
            }
        }
        RUN(add38,5120*m,NULL,input,res);
        finish(cb);
    }
    halfGemm=0;
}
