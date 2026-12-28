// Fixed kernel contracts, in GGUF (innermost first) dimension order.
#include "gguf.h"
#include <stdio.h>
#include <string.h>

typedef enum { F32, BF16, EMBED, MATRIX } Format;
typedef struct { const char *name; Format format; uint64_t dim[4]; } Spec;
static const Spec global[]={
    {"token_embd.weight",EMBED,{5120,248320}},
    {"output.weight",MATRIX,{5120,248320}},
    {"output_norm.weight",F32,{5120}},
};
static const Spec common[]={
    {"attn_norm.weight",F32,{5120}},
    {"post_attention_norm.weight",F32,{5120}},
    {"ffn_gate.weight",MATRIX,{5120,17408}},
    {"ffn_up.weight",MATRIX,{5120,17408}},
    {"ffn_down.weight",MATRIX,{17408,5120}},
};
static const Spec attention[]={
    {"attn_q.weight",MATRIX,{5120,12288}},
    {"attn_k.weight",MATRIX,{5120,1024}},
    {"attn_v.weight",MATRIX,{5120,1024}},
    {"attn_q_norm.weight",F32,{256}},
    {"attn_k_norm.weight",F32,{256}},
    {"attn_output.weight",MATRIX,{6144,5120}},
};
static const Spec recurrent[]={
    {"attn_qkv.weight",MATRIX,{5120,10240}},
    {"attn_gate.weight",MATRIX,{5120,6144}},
    {"ssm_alpha.weight",MATRIX,{5120,48}},
    {"ssm_beta.weight",MATRIX,{5120,48}},
    {"ssm_conv1d.weight",F32,{4,10240}},
    {"ssm_dt.bias",F32,{48}},
    {"ssm_a",F32,{48}},
    {"ssm_norm.weight",F32,{128}},
    {"ssm_out.weight",MATRIX,{6144,5120}},
};
static const Spec nextn[]={
    {"nextn.enorm.weight",F32,{5120}},
    {"nextn.hnorm.weight",F32,{5120}},
    {"nextn.shared_head_norm.weight",F32,{5120}},
    {"nextn.eh_proj.weight",MATRIX,{10240,5120}},
};
static const Spec projector[]={
    {"v.patch_embd.weight",F32,{16,16,3,1152}},
    {"v.patch_embd.weight.1",F32,{16,16,3,1152}},
    {"v.patch_embd.bias",F32,{1152}},
    {"v.position_embd.weight",F32,{1152,2304}},
    {"v.post_ln.weight",F32,{1152}},
    {"v.post_ln.bias",F32,{1152}},
    {"mm.0.weight",BF16,{4608,4608}},
    {"mm.0.bias",F32,{4608}},
    {"mm.2.weight",BF16,{4608,5120}},
    {"mm.2.bias",F32,{5120}},
};
static const Spec visual[]={
    {"ln1.weight",F32,{1152}}, {"ln1.bias",F32,{1152}},
    {"ln2.weight",F32,{1152}}, {"ln2.bias",F32,{1152}},
    {"attn_qkv.weight",BF16,{1152,3456}}, {"attn_qkv.bias",F32,{3456}},
    {"attn_out.weight",BF16,{1152,1152}}, {"attn_out.bias",F32,{1152}},
    {"ffn_up.weight",BF16,{1152,4304}}, {"ffn_up.bias",F32,{4304}},
    {"ffn_down.weight",BF16,{4304,1152}}, {"ffn_down.bias",F32,{1152}},
};

static int matches(const Spec *spec,const QTensor *t,QSchema kind){
    unsigned rank=1;
    while(rank<4 && spec->dim[rank])rank++;
    if(t->rank!=rank || memcmp(t->dim,spec->dim,sizeof t->dim))return 0;
    switch(spec->format){
        case F32: return t->type==0;
        case BF16: return t->type==30;
        // embed has no Q6_K path. The separate draft head is Q8_0.
        case EMBED: return t->type==8 || (kind==Q_TEXT && t->type==12);
        case MATRIX: return t->type==8 || (kind==Q_TEXT && (t->type==12 || t->type==14));
    }
    return 0;
}

static int require(const QShard *s,QSchema kind,const char *prefix,const Spec *spec,size_t count){
    for(size_t i=0;i<count;i++){
        char name[128];snprintf(name,sizeof name,"%s%s",prefix,spec[i].name);
        const QTensor *t=q_find(s,name);
        if(!t && kind==Q_TEXT)t=q_find(s+1,name);
        if(!t || !matches(spec+i,t,kind)){
            fprintf(stderr,"%s tensor %s\n",t?"incompatible":"missing",name);
            return 0;
        }
    }
    return 1;
}

// q_open already checks row block alignment, byte extents and local uniqueness.
// Requiring the exact inventory also rules out duplicates across shards: each
// distinct required name must occur, and there are no spare descriptors.
int q_schema(const QShard *s,QSchema kind){
    size_t expected=0;
    char prefix[32]="";
#define CHECK(table) do { \
    size_t count=sizeof(table)/sizeof((table)[0]); \
    if(!require(s,kind,prefix,table,count))return 0; \
    expected+=count; \
} while(0)
    if(kind==Q_VISION){
        CHECK(projector);
        for(int l=0;l<27;l++){
            snprintf(prefix,sizeof prefix,"v.blk.%d.",l);
            CHECK(visual);
        }
    }else if(kind==Q_TEXT || kind==Q_MTP){
        CHECK(global);
        // Actual ships block 64 both embedded and in the standalone MTP file.
        for(int l=kind==Q_TEXT?0:64;l<=64;l++){
            snprintf(prefix,sizeof prefix,"blk.%d.",l);
            CHECK(common);
            if(l==64 || l%4==3)CHECK(attention);else CHECK(recurrent);
            if(l==64)CHECK(nextn);
        }
    }else return 0;
#undef CHECK
    if(expected!=s->count+(kind==Q_TEXT?s[1].count:0)){
        fprintf(stderr,"unexpected or duplicate GGUF tensors\n");return 0;
    }
    return 1;
}

int q_open_aux(QShard *s,const char *path,QSchema kind){
    if(kind==Q_TEXT || !q_open(s,path))return 0;
    if(q_schema(s,kind))return 1;
    q_close(s);return 0;
}
