// Test-only: link to a local actual-cpp build. No runtime dependency.
#include <llama.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc,char **argv){
    if(argc<4)return 2;
    llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=999;
    auto m=llama_model_load_from_file(argv[1],mp);if(!m)return 3;
    auto cp=llama_context_default_params();cp.n_ctx=argc>4096?32768:4096;cp.n_batch=cp.n_ctx;
    auto c=llama_init_from_model(m,cp);if(!c)return 4;
    std::vector<llama_token> ids;
    for(int i=3;i<argc;i++)ids.push_back(atoi(argv[i]));
    if(llama_decode(c,llama_batch_get_one(ids.data(),ids.size())))return 5;
    FILE *out=fopen(argv[2],"wb");
    if(!out || fwrite(llama_get_logits_ith(c,-1),4,248320,out)!=248320 || fclose(out))return 6;
    llama_free(c);llama_model_free(m);llama_backend_free();
}
