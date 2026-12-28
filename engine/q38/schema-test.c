#include "gguf.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

// Mutate only heap descriptors; GGUF mappings remain read-only.
static void check(QShard *s, int n, QSchema kind, const char *name, unsigned bad) {
    QTensor *t=NULL;
    for(int i=0;i<n;i++) for(size_t j=0;j<s[i].count;j++)
        if(!strcmp(s[i].tensors[j].name,name)) t=&s[i].tensors[j];
    assert(t);
    QTensor saved=*t;
    t->dim[t->rank-1]++;
    assert(!q_schema(s,kind));
    *t=saved; t->rank++;
    assert(!q_schema(s,kind));
    *t=saved; t->type=bad;
    assert(!q_schema(s,kind));
    *t=saved; t->name[0]='?';
    assert(!q_schema(s,kind));
    *t=saved;
}
// A full block across two rows isn't sufficient: every row must be whole.
static void fixture(unsigned type,uint64_t width,int valid){
    char path[]="./schema-fixture.XXXXXX";
    int fd=mkstemp(path);assert(fd>=0);
    unsigned char buf[1024]={0};
    size_t pos=0;
#define FIELD(x,n) do { uint64_t value=(x); memcpy(buf+pos,&value,n);pos+=n; } while(0)
    FIELD(0x46554747,4);FIELD(3,4);FIELD(1,8);FIELD(0,8);
    FIELD(1,8);FIELD('w',1);FIELD(2,4);FIELD(width,8);FIELD(2,8);
    FIELD(type,4);FIELD(0,8);
#undef FIELD
    assert(write(fd,buf,sizeof buf)==sizeof buf);close(fd);
    QShard shard;
    assert(q_open(&shard,path)==valid);
    q_close(&shard);
    if(valid){
        assert(!q_open_aux(&shard,path,Q_VISION));
        assert(!shard.data && !shard.tensors);
        assert(!q_open_aux(&shard,path,Q_MTP));
    }
    assert(!unlink(path));
}

// Independent, CPU-only positive inventory, no weights or Metal required.
static void draft(void){
#define V(key,k) {.name=key,.rank=1,.dim={k}}
#define M(key,k,n) {.name=key,.rank=2,.dim={k,n},.type=8}
    QTensor tensors[]={
        M("token_embd.weight",5120,248320), M("output.weight",5120,248320),
        V("output_norm.weight",5120), V("blk.64.attn_norm.weight",5120),
        V("blk.64.post_attention_norm.weight",5120),
        V("blk.64.attn_q_norm.weight",256), V("blk.64.attn_k_norm.weight",256),
        M("blk.64.attn_q.weight",5120,12288), M("blk.64.attn_k.weight",5120,1024),
        M("blk.64.attn_v.weight",5120,1024), M("blk.64.attn_output.weight",6144,5120),
        M("blk.64.ffn_gate.weight",5120,17408), M("blk.64.ffn_up.weight",5120,17408),
        M("blk.64.ffn_down.weight",17408,5120), M("blk.64.nextn.eh_proj.weight",10240,5120),
        V("blk.64.nextn.enorm.weight",5120), V("blk.64.nextn.hnorm.weight",5120),
        V("blk.64.nextn.shared_head_norm.weight",5120),
        V("output_norm.weight",5120), // extra duplicate, initially excluded
    };
#undef V
#undef M
    QShard s={.count=18,.tensors=tensors};
    assert(q_schema(&s,Q_MTP));
    check(&s,1,Q_MTP,"blk.64.nextn.eh_proj.weight",13);
    check(&s,1,Q_MTP,"blk.64.attn_q_norm.weight",30);
    s.count++;
    assert(!q_schema(&s,Q_MTP));
}

static void models(const char *dir){
    char path[4096];
    const char *quant[]={"Q4_K_M","Q8_0"};
    for(int i=0;i<2;i++){
        QShard s[2];
        for(int j=0;j<2;j++){
            snprintf(path,sizeof path,"%s/qwen3.8-27b-%s-%05d-of-00002.gguf",dir,quant[i],j+1);
            assert(q_open(s+j,path));
        }
        assert(q_schema(s,Q_TEXT));
        check(s,2,Q_TEXT,"token_embd.weight",14);
        check(s,2,Q_TEXT,"output.weight",13);
        check(s,2,Q_TEXT,"blk.0.ssm_conv1d.weight",1);
        check(s,2,Q_TEXT,"blk.62.ssm_alpha.weight",30);
        check(s,2,Q_TEXT,"blk.63.attn_q.weight",0);
        check(s,2,Q_TEXT,"blk.63.ffn_down.weight",UINT32_MAX);
        check(s,2,Q_TEXT,"blk.64.nextn.eh_proj.weight",1);
        QTensor saved=s[1].tensors[0];
        s[1].tensors[0]=s[0].tensors[0];assert(!q_schema(s,Q_TEXT));
        s[1].tensors[0]=saved;assert(q_schema(s,Q_TEXT));
        printf("%s: %zu tensors passed\n",quant[i],s[0].count+s[1].count);
        q_close(s);q_close(s+1);
    }
    QShard aux;
    snprintf(path,sizeof path,"%s/mmproj-qwen3.8-27b-BF16.gguf",dir);
    assert(q_open_aux(&aux,path,Q_VISION));
    check(&aux,1,Q_VISION,"v.patch_embd.weight.1",30);
    check(&aux,1,Q_VISION,"v.blk.26.ffn_down.weight",1);
    check(&aux,1,Q_VISION,"mm.2.bias",8);
    printf("vision: %zu tensors passed\n",aux.count);q_close(&aux);
    snprintf(path,sizeof path,"%s/mtp-qwen3.8-27b-Q8_0.gguf",dir);
    assert(q_open_aux(&aux,path,Q_MTP));
    check(&aux,1,Q_MTP,"output.weight",12);
    check(&aux,1,Q_MTP,"blk.64.nextn.eh_proj.weight",14);
    check(&aux,1,Q_MTP,"blk.64.attn_k_norm.weight",8);
    printf("MTP: %zu tensors passed\n",aux.count);q_close(&aux);
}
int main(int argc,char **argv){
    draft();
    fixture(8,32,1);fixture(8,16,0);
    for(unsigned type=12;type<=14;type++)fixture(type,128,0);
    fixture(31,256,0);fixture(UINT32_MAX,256,0);
    if(argc==2)models(argv[1]);
    puts("schema tests passed");
}
