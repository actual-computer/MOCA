// Only the verification distribution can emit a token. A rejected draft
// leaves KV past the logical end, and never publishes the alternate bank.
static QShard head;
static Buf headMap;
static View mtpKey,mtpValue,concat;
static int used;
static View headWeight(const char *suffix){
    char key[128];snprintf(key,sizeof key,"blk.64.%s",suffix);
    const QTensor *t=q_find(&head,key);if(!t){fprintf(stderr,"missing %s\n",key);exit(1);}
    return (View){headMap,t->offset,t};
}
static int mtpInit(const char *dir,int cap){
    char path[4096];snprintf(path,sizeof path,"%s/mtp-qwen3.8-27b-Q8_0.gguf",dir);
    if(!q_open(&head,path))return 0;
    size_t pg=getpagesize();headMap=[dev newBufferWithBytesNoCopy:(void *)head.data length:(head.length+pg-1)&~(pg-1) options:0 deallocator:nil];
    if(!headMap)return 0;
    mtpKey=allocv(1024*cap);mtpValue=allocv(1024*cap);concat=allocv(10240);
    for(int l=0;l<64;l++)if(l%4!=3){altH[l]=allocv(30720);altS[l]=allocv(6144*128);}
    return 1;
}
static int best(int row){
    const float *scores=(const float *)logits.b.contents+248320*row;int token=0;
    for(int j=1;j<248320;j++)if(scores[j]>scores[token])token=j;
    if(!isfinite(scores[token]))exit(4);
    return token;
}
#define H38(name) headWeight(name)
static int propose(int token,int pos,int row){@autoreleasepool {
    draft=-1;
    id<MTLCommandBuffer> cb=[queue commandBuffer];enc=[cb computeCommandEncoder];
    View ew=tensor(-1,"token_embd.weight");uint32_t type[]={ew.t->type,0,0,0};
    RUN(embed,5120,type,at(ew,token*(ew.t->bytes/248320)),tmp);
    RUN(rms,32,NULL,tmp,H38("nextn.enorm.weight"),concat);
    RUN(rms,32,NULL,at(x,row*20480),H38("nextn.hnorm.weight"),at(concat,20480));
    mv(H38("nextn.eh_proj.weight"),concat,x);
    RUN(rms,32,NULL,x,H38("attn_norm.weight"),n);
    View k=at(mtpKey,used*4096),v=at(mtpValue,used*4096);
    mv(H38("attn_q.weight"),n,q);mv(H38("attn_k.weight"),n,k);mv(H38("attn_v.weight"),n,v);
    uint32_t cfg[]={512,pos,visionBase,visionGrid};RUN(rope38,768,cfg,q,H38("attn_q_norm.weight"));
    cfg[0]=256;RUN(rope38,128,cfg,k,H38("attn_k_norm.weight"));
    cfg[0]=++used;RUN(att38,768,cfg,q,mtpKey,mtpValue,o);
    mv(H38("attn_output.weight"),o,tmp);RUN(add38,5120,NULL,x,tmp);
    RUN(rms,32,NULL,x,H38("post_attention_norm.weight"),n);
    mv(H38("ffn_gate.weight"),n,ff);mv(H38("ffn_up.weight"),n,up);RUN(swiglu,17408,NULL,ff,up);
    mv(H38("ffn_down.weight"),ff,tmp);RUN(add38,5120,NULL,x,tmp);
    RUN(rms,32,NULL,x,H38("nextn.shared_head_norm.weight"),n);
    mv((View){headMap,q_find(&head,"output.weight")->offset,q_find(&head,"output.weight")},n,logits);
    [enc endEncoding];enc=nil;[cb commit];[cb waitUntilCompleted];if(cb.error){NSLog(@"%@",cb.error);exit(1);}
    return best(0);
}}
static void acceptBank(void){
    for(int l=0;l<64;l++)if(l%4!=3){
        View h=history[l],s=state[l];history[l]=altH[l];state[l]=altS[l];altH[l]=h;altS[l]=s;
    }
}
