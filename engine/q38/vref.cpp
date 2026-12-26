#include <mtmd-helper.h>
#include <cstdio>
#include <cstring>
#include <cmath>
int main(int argc,char **argv){
    if(argc!=5)return 2;
    llama_backend_init();auto mp=llama_model_default_params();mp.vocab_only=true;
    auto model=llama_model_load_from_file(argv[1],mp);if(!model)return 3;
    auto params=mtmd_context_params_default();params.warmup=false;
    if(getenv("Q38_REF_NO_FLASH"))params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx=mtmd_init_from_file(argv[2],model,params);if(!ctx)return 4;
    auto media=mtmd_helper_bitmap_init_from_file(ctx,argv[3],false,{});if(!media.bitmap)return 5;
    auto chunks=mtmd_input_chunks_init();const char *marker=mtmd_default_marker();
    mtmd_input_text text={marker,strlen(marker),false,true};const mtmd_bitmap *bitmap=media.bitmap;
    if(mtmd_tokenize(ctx,chunks,&text,&bitmap,1))return 6;
    int result=7;
    for(size_t i=0;i<mtmd_input_chunks_size(chunks);i++){
        auto item=mtmd_input_chunks_get(chunks,i);
        if(mtmd_input_chunk_get_type(item)!=MTMD_INPUT_CHUNK_TYPE_IMAGE)continue;
        if(mtmd_encode_chunk(ctx,item))return 8;
        auto ref=mtmd_get_output_embd(ctx);size_t n=mtmd_input_chunk_get_n_tokens(item)*5120;
        if(getenv("Q38_REF_DUMP")){auto d=fopen(getenv("Q38_REF_DUMP"),"wb");if(!d||fwrite(ref,4,n,d)!=n)return 13;fclose(d);}
        auto f=fopen(argv[4],"rb");if(!f)return 9;
        double err=0,norm=0;
        for(size_t j=0;j<n;j++){
            float x;if(fread(&x,4,1,f)!=1)return 10;
            double d=double(x)-ref[j];err+=d*d;norm+=double(ref[j])*ref[j];
        }
        if(fgetc(f)!=EOF)return 11;
        fclose(f);printf("values %zu relL2 %.10g\n",n,sqrt(err/norm));result=sqrt(err/norm)<=1e-3?0:12;
    }
    mtmd_input_chunks_free(chunks);mtmd_bitmap_free(media.bitmap);mtmd_free(ctx);llama_model_free(model);llama_backend_free();return result;
}
