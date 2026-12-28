#include <toks.h>
#include "mtp.inc"
static int chat(char **args){
    int limit=atoi(args[5]);if(limit<1||limit>32768)return 2;
    toks_ctx *ctx=NULL;if(toks_load(&ctx,args[4],NULL)<0){fprintf(stderr,"failed to load Qwen tokenizer\n");return 1;}
    NSString *prefix=@"";
    if(*args[6])prefix=[NSString stringWithFormat:@"<|im_start|>system\n%s<|im_end|>\n",args[6]];
    NSString *text=[NSString stringWithFormat:@"%@<|im_start|>user\n%@%s<|im_end|>\n<|im_start|>assistant\n%@",prefix,*args[7]?@"<|vision_start|><|image_pad|><|vision_end|>":@"",args[8],atoi(args[9])?@"<think>\n":@"<think>\n\n</think>\n\n"];
    const char *raw=text.UTF8String;size_t bytes=strlen(raw),size=toks_scratch_bytes(ctx,bytes,0);
    void *scratch=malloc(size);uint32_t *tokens=calloc(32768,4);
    if(!scratch||!tokens||toks_scratch_init(ctx,scratch,size,0)<0)return 3;
    int count=toks_encode(ctx,raw,bytes,0,tokens,32768,scratch);free(scratch);
    if(count<=0||tokens[0]!=248045){fprintf(stderr,"invalid Qwen chat prompt or tokenizer\n");return 2;}
    init(args[1],args[2],32768+32);double t0=NSProcessInfo.processInfo.systemUptime;
    if(*args[7])vision(args[1],args[7],32768-limit-count+1);
    double t1=NSProcessInfo.processInfo.systemUptime;
    int ids[32768],pos=0;
    for(int i=0;i<count;i++){
        if(tokens[i]==248056){
            unsigned patches=imageWidth*imageHeight;
            if(!patches||imageStart||pos+patches>=32768)return 2;
            visionBase=imageStart=pos;visionGrid=imageWidth|(imageHeight<<16);
            for(unsigned j=0;j<patches;j++)ids[pos++]=-1;
        }else{if(pos>=32768||tokens[i]>=248320)return 2;ids[pos++]=tokens[i];}
    }
    if(pos+limit>32768||(*args[7]&&!imageStart)){fprintf(stderr,"invalid image or context length\n");return 2;}
    int token=ids[--pos];if(token<0)return 2;prompt(ids,pos);
    double t2=NSProcessInfo.processInfo.systemUptime;
    int made=0,promptCount=pos+1,accepted=0,attempts=0;
    int spec=atoi(args[10]) && mtpInit(args[1],limit);
    if(!spec && !getenv("Q38_SYNC")){
        int *out=calloc(limit+1,sizeof(int));made=greedy(token,pos,limit,out,NULL,1);
        if(made && (out[made-1]==248046 || out[made-1]==248044))made--;
        for(int i=0;i<made;i++)tokens[i]=out[i];free(out);
    }else
    while(made<limit){
        int verify=draft>=0;
        step(token,pos++,1);token=best(0);
        if(token==248046 || token==248044)break;
        tokens[made++]=token;
        int row=0;
        if(verify){
            attempts++;
            if(token==draft && made<limit){
                accepted++;acceptBank();pos++;row=1;token=best(1);
                if(token==248046 || token==248044)break;
                tokens[made++]=token;
            }
        }
        if(attempts>=8 && accepted*4<attempts)spec=0;
        draft=spec && made+1<limit?propose(token,pos,row):-1;
    }
    if(attempts)fprintf(stderr,"mtp accepted %d/%d\n",accepted,attempts);
    size_t cap=made*512+1;uint8_t *out=malloc(cap);if(!out)return 3;
    int64_t len=toks_decode(ctx,tokens,made,0,out,cap);if(len<0)return 3;
    fwrite(out,1,len,stdout);free(out);free(tokens);toks_unload(ctx);
    double gen=NSProcessInfo.processInfo.systemUptime-t2;
    fprintf(stderr,"{\"engine\":\"qwen3.8-27b\",\"prompt_tokens\":%d,\"completion_tokens\":%d,\"img_prep_s\":%f,\"prefill_s\":%f,\"gen_s\":%f,\"tok_s\":%f,\"e2e_s\":%f}\n",promptCount,made,t1-t0,t2-t1,gen,made/gen,t2-t0+gen);
    return 0;
}
