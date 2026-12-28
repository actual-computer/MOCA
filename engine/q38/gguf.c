// GGUF v3, little-endian. The mapping must outlive all Metal buffers.
#include "gguf.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

typedef struct {const uint8_t *p; size_t left;} Cursor;
static const uint8_t *take(Cursor *c, size_t n) {
    if (!c->p || n > c->left) return c->p = NULL;
    const uint8_t *p = c->p;
    c->p += n; c->left -= n;
    return p;
}
static uint64_t num(Cursor *c, size_t n) {
    uint64_t v = 0;
    const void *p = take(c,n);
    if (p) memcpy(&v,p,n);
    return v;
}
static int string(Cursor *c, char *s, size_t capacity) {
    size_t n = num(c,8);
    const void *p = take(c,n);
    if (!p || n >= capacity || memchr(p,0,n)) return 0;
    memcpy(s,p,n); s[n]=0; return 1;
}
static int skip(Cursor *c, uint32_t type, uint64_t n) {
    static const unsigned width[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type == 8) {
        while (n--) if (!take(c,num(c,8))) return 0;
        return 1;
    }
    return type < 13 && width[type] && n <= c->left/width[type] && take(c,n*width[type]);
}
void q_close(QShard *s) {
    if (s->data) munmap((void *)s->data,s->length);
    free(s->tensors); *s=(QShard){0};
}
const QTensor *q_find(const QShard *s, const char *name) {
    for (size_t i=0;i<s->count;i++) if (!strcmp(s->tensors[i].name,name)) return s->tensors+i;
    return NULL;
}
int q_open(QShard *s, const char *path) {
    *s=(QShard){0};
    int fd=open(path,O_RDONLY);
    if (fd<0) return 0;
    struct stat st;
    if (fstat(fd,&st) || st.st_size<24) {close(fd);return 0;}
    void *map=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    if (map==MAP_FAILED) return 0;
    s->data=map; s->length=st.st_size;
    Cursor c={map,s->length};
    if (num(&c,4)!=0x46554747 || num(&c,4)!=3) goto fail;
    size_t nt=num(&c,8), nk=num(&c,8), align=32;
    if (!nt || nt>65536 || nk>65536) goto fail;
    while (nk--) {
        char key[256];
        if (!string(&c,key,sizeof key)) goto fail;
        unsigned type=num(&c,4);
        if (!strcmp(key,"general.alignment")) {
            align=num(&c,4);
            if (type!=4 || align<16 || align>65536 || (align&(align-1))) goto fail;
        } else {
            size_t n=1;
            if (type==9) {type=num(&c,4);n=num(&c,8);}
            if (!skip(&c,type,n)) goto fail;
        }
    }
    s->tensors=calloc(nt,sizeof(QTensor));
    if (!s->tensors) goto fail;
    for (;s->count<nt;s->count++) {
        QTensor *t=s->tensors+s->count;
        if (!string(&c,t->name,sizeof t->name) || q_find(s,t->name)) goto fail;
        t->rank=num(&c,4);
        if (!t->rank || t->rank>4) goto fail;
        size_t elements=1;
        for (unsigned j=0;j<t->rank;j++) {
            size_t d=t->dim[j]=num(&c,8);
            if (!d || d>UINT32_MAX || elements>SIZE_MAX/4/d) goto fail;
            elements*=d;
        }
        t->type=num(&c,4); t->offset=num(&c,8);
        static const unsigned bytes[31]={[0]=4,[1]=2,[8]=34,[12]=144,[13]=176,[14]=210,[30]=2};
        unsigned block=t->type==8?32:t->type>=12 && t->type<=14?256:1;
        if (!c.p || t->type>=31 || !bytes[t->type] || t->dim[0]%block || t->offset%align) goto fail;
        t->bytes=elements/block*bytes[t->type];
    }
    size_t base=(s->length-c.left+align-1)&~(align-1);
    for (size_t i=0;i<nt;i++) {
        QTensor *t=s->tensors+i;
        if (base>s->length || t->offset>s->length-base || t->bytes>s->length-base-t->offset) goto fail;
        t->offset+=base;
    }
    return 1;
fail:
    q_close(s); return 0;
}
#ifdef Q_INVENTORY
#include <stdio.h>
int main(int argc,char **argv) {
    for (int i=1;i<argc;i++) {
        QShard s;
        if (!q_open(&s,argv[i])) {fprintf(stderr,"invalid %s\n",argv[i]);return 1;}
        size_t counts[31]={0}, total=0;
        for (size_t j=0;j<s.count;j++) {
            QTensor *t=s.tensors+j;
            counts[t->type]++;
            if (strcmp(t->name,"token_embd.weight")) total+=t->bytes;
            if (j<3 || !strncmp(t->name,"blk.0.",6) || !strncmp(t->name,"blk.3.",6) || s.count<20)
                printf("%s %u %llu %llu\n",t->name,t->type,t->dim[0],t->dim[1]);
        }
        printf("%s %zu",argv[i],total);
        for(int k=0;k<31;k++) if(counts[k]) printf(" %d:%zu",k,counts[k]);
        puts(""); q_close(&s);
    }
}
#endif
