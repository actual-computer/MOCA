#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "gguf.h"
#include <unistd.h>
#include <sys/mman.h>
static float f16(const uint8_t *p){__fp16 f;memcpy(&f,p,2);return f;}
static float weight(const uint8_t *p,int type,int i){
    if(type==8){p+=34*(i/32);return f16(p)*(int8_t)p[2+i%32];}
    p+=(type==12?144:210)*(i/256);i%=256;
    if(type==12){
        int j=i/32;
        const uint8_t *s=p+4;
        int d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
        int m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
        int q=(p[16+i/64*32+i%32]>>(4*(j%2)))&15;
        return f16(p)*d*q-f16(p+2)*m;
    }
    int l=p[i/128*64+i%64]>>(i%128>=64?4:0);
    int h=p[128+i/128*32+i%32]>>(2*(i/32%4));
    return f16(p+208)*(int8_t)p[192+i/16]*((l&15)+16*(h&3)-32);
}
int main(int argc,char **argv){@autoreleasepool {
    if(argc<2)return 2;
    id<MTLDevice> d=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[d newCommandQueue];
    NSError *err=nil;
    NSString *src=[NSString stringWithContentsOfFile:@"quant.metal" encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib=[d newLibraryWithSource:src options:nil error:&err];
    if(!lib){NSLog(@"%@",err);return 1;}
    for(int arg=1;arg<argc;arg++){@autoreleasepool {
        QShard s;if(!q_open(&s,argv[arg]))return 2;
        size_t page=getpagesize();
        id<MTLBuffer> w=[d newBufferWithBytesNoCopy:(void *)s.data length:(s.length+page-1)&~(page-1) options:MTLResourceStorageModeShared deallocator:^(void *p,NSUInteger n){munmap(p,n);}];
        if(!w)return 3;
        for(int b=0;b<2;b++){
            const QTensor *t=q_find(&s,b?"blk.0.ffn_down.weight":"blk.0.ffn_gate.weight");
            if(!t)return 4;
            uint32_t k=t->dim[0],n=t->dim[1],stride=t->bytes/n,cfg[]={k,n,stride,0};
            id<MTLBuffer> x=[d newBufferWithLength:k*4 options:0], y=[d newBufferWithLength:n*4 options:0];
            float *a=x.contents,*out=y.contents;
            for(uint32_t i=0;i<k;i++)a[i]=sinf(i*.013f)+cosf(i*.0031f);
            id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithFormat:@"gemv%u",t->type]];
            id<MTLComputePipelineState> ps=[d newComputePipelineStateWithFunction:fn error:&err];
            if(!ps){NSLog(@"%@",err);return 5;}
            for(unsigned tg=32;tg<=256;tg*=2){
                double best=1e9;
                for(int trial=0;trial<4;trial++){
                    id<MTLCommandBuffer> cb=[queue commandBuffer];
                    id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
                    [e setComputePipelineState:ps];[e setBuffer:w offset:t->offset atIndex:0];
                    [e setBuffer:x offset:0 atIndex:1];[e setBuffer:y offset:0 atIndex:2];[e setBytes:cfg length:16 atIndex:3];
                    for(int rep=0;rep<32;rep++)[e dispatchThreadgroups:MTLSizeMake(n*32/tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
                    [e endEncoding];[cb commit];[cb waitUntilCompleted];
                    if(cb.error){NSLog(@"%@",cb.error);return 6;}
                    if(trial)best=fmin(best,(cb.GPUEndTime-cb.GPUStartTime)/32);
                }
                double diff=0,ss=0;
                for(unsigned j=0;j<32;j++){
                    unsigned row=j*(n-1)/31;
                    double v=0;
                    for(unsigned i=0;i<k;i++)v+=weight(s.data+t->offset+row*stride,t->type,i)*a[i];
                    diff+=pow(v-out[row],2);ss+=v*v;
                }
                printf("type=%u k=%u tg=%u %.1f GB/s relL2=%.3g\n",t->type,k,tg,t->bytes/best/1e9,sqrt(diff/ss));
                if(!(diff<1e-9*ss))return 7;
            }
        }
        free(s.tensors);
    }}
    return 0;
}}
