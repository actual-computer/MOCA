#include <metal_stdlib>
using namespace metal;
// A SIMD group owns one output. Each lane decodes contiguous vector loads.
inline float scale16(device const uchar *p) { return float(*(device const half *)p); }
inline float q4dot(device const uchar *p,device const float *x,uint lane) {
    uint pair=lane/4, i=lane%4;
    device const uchar *s=p+4;
    uint j=2*pair;
    uint2 a,b;
    if (j<4) {
        a=uint2(s[j],s[j+1])&63u;
        b=uint2(s[j+4],s[j+5])&63u;
    } else {
        uint2 u=uint2(s[j+4],s[j+5]);
        a=(u&15u)|((uint2(s[j-4],s[j-3])>>6)<<4);
        b=(u>>4)|((uint2(s[j],s[j+1])>>6)<<4);
    }
    device const float4 *z=(device const float4 *)x+pair*16+2*i;
    float2 q=0,m=0;
    for(uint u=0;u<2;u++) {
        uchar4 v=((device const uchar4 *)(p+16))[2*lane+u];
        q+=float2(dot(float4(v&15),z[u]),dot(float4(v>>4),z[8+u]));
        m+=float2(dot(float4(1),z[u]),dot(float4(1),z[8+u]));
    }
    return scale16(p)*dot(float2(a),q)-scale16(p+2)*dot(float2(b),m);
}
inline float q6dot(device const uchar *p,device const float *x,uint lane) {
    uint h=lane/16, i=lane%16;
    device const char *s=(device const char *)(p+192)+8*h+i/8;
    ushort a=((device const ushort *)p)[lane+h*16];
    ushort b=((device const ushort *)p)[lane+h*16+16];
    ushort hi=((device const ushort *)(p+128))[lane];
    float v=0;
    for(uint j=0;j<4;j++) {
        ushort lo=(j&1?b:a)>>(j>=2?4:0);
        ushort u=(lo&0x0f0f)|(((hi>>(2*j))&0x0303)<<4);
        float2 q=float2(as_type<uchar2>(u))-32;
        v+=float(s[j*2])*dot(q,((device const float2 *)x)[h*64+j*16+i]);
    }
    return scale16(p+208)*v;
}
template<uint T> inline float mv(device const uchar *w,device const float *x,uint k,uint lane) {
    float sum=0;
    if(T==8) {
        for(uint i=lane;i<k/8;i+=32) {
            device const uchar *p=w+34*(i/4);
            device const short *v=(device const short *)(p+2)+(i%4)*4;
            device const float4 *z=(device const float4 *)x+2*i;
            sum+=scale16(p)*(dot(float4(as_type<char4>(short2(v[0],v[1]))),z[0])+dot(float4(as_type<char4>(short2(v[2],v[3]))),z[1]));
        }
    } else {
        if(T==12) {
            for(uint i=lane/16;i<k/256;i+=2) sum+=q4dot(w+i*144,x+i*256,lane%16);
        } else for(uint i=0;i<k/256;i++) sum+=q6dot(w+i*210,x+i*256,lane);
    }
    return simd_sum(sum);
}
#define GEMV(NAME,T,PAIR) kernel void NAME(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],constant uint4 &cfg [[buffer(3)]],uint2 tid [[thread_position_in_grid]]) { \
    uint row=tid.x/32,lane=tid.x%32; if(row>=cfg.y)return; \
    float out=mv<T>(w+size_t(row)*cfg.z,x+tid.y*cfg.x,cfg.x,lane); \
    if (!lane)y[tid.y*cfg.y+row]=out; \
    if(PAIR){float second=mv<T>(w+size_t(row)*cfg.z,x+cfg.x,cfg.x,lane);if(!lane)y[cfg.y+row]=second;} }
GEMV(gemv8,8,false)
GEMV(gemv12,12,false)
GEMV(gemv14,14,false)
GEMV(pair8,8,true)
GEMV(pair12,12,true)
GEMV(pair14,14,true)
