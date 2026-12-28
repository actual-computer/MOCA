#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv){
 if(argc!=5)return 2;
 unsigned long long weights=0,head=0;
 for(int i=2;i<5;i++){
  QShard s={0};if(!q_open(&s,argv[i]))return 1;
  for(size_t j=0;j<s.count;j++){
   QTensor *t=s.tensors+j;
   if(!strcmp(t->name,"token_embd.weight")){if(i!=4)weights+=t->bytes/248320;continue;}
   if(i==4)head+=t->bytes;
   else if(strncmp(t->name,"blk.64.",7))weights+=t->bytes;
  }
  q_close(&s);
 }
 unsigned long long recurrent=48ULL*(6144*128+30720)*8,kv=16ULL*1024*8*(1+atoi(argv[1]));
 printf("weights=%llu recurrent=%llu kv=%llu draft_weights=%llu greedy_limit=%.3f\n",weights,recurrent,kv,head,587e9/(weights+recurrent+kv));
}
