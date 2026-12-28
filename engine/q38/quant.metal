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
// Q6_K, 16 lanes per block: lane t owns positions 4u..4u+3 of every 32-group in half t/8.
inline float q6dot2(device const uchar *p,device const float *x,uint t){
    uint h=t/8,u=t%8,l=4*u;
    device const ushort *ql0=(device const ushort *)(p+64*h+l),*ql1=(device const ushort *)(p+64*h+32+l);
    device const ushort *qh=(device const ushort *)(p+128+32*h+l);
    uint a=uint(ql0[0])|(uint(ql0[1])<<16),b=uint(ql1[0])|(uint(ql1[1])<<16),c=uint(qh[0])|(uint(qh[1])<<16);
    device const char *sc=(device const char *)(p+192+8*h+u/4);
    device const float4 *z=(device const float4 *)(x+128*h+l);
    float sum=0;
    for(uint q=0;q<4;q++){
        uint lo=((q&1)?b:a)>>((q&2)?4:0);
        uint v=(lo&0x0f0f0f0fu)|(((c>>(2*q))&0x03030303u)<<4);
        float4 f=float4(as_type<uchar4>(v))-32;
        sum+=float(sc[2*q])*dot(f,z[8*q]);
    }
    return scale16(p+208)*sum;
}
// Q4_K, 8 lanes per block: lane t owns 16 qs bytes (32 weights) of group t/2.
inline float q4dot8(device const uchar *p,device const float *x,uint t){
    uint g=t/2,hf=t%2,j=2*g;device const uchar *s=p+4;
    uint2 a,b;
    if(j<4){a=uint2(s[j],s[j+1])&63u;b=uint2(s[j+4],s[j+5])&63u;}
    else{uint2 u=uint2(s[j+4],s[j+5]);a=(u&15u)|((uint2(s[j-4],s[j-3])>>6)<<4);b=(u>>4)|((uint2(s[j],s[j+1])>>6)<<4);}
    device const uchar4 *qv=(device const uchar4 *)(p+16+32*g+16*hf);
    device const float4 *z=(device const float4 *)(x+64*g+16*hf);
    float2 q=0,m=0;
    for(uint u=0;u<4;u++){
        uchar4 v=qv[u];float4 lo=z[u],hi=z[8+u];
        q+=float2(dot(float4(v&15),lo),dot(float4(v>>4),hi));
        m+=float2(lo.x+lo.y+lo.z+lo.w,hi.x+hi.y+hi.z+hi.w);
    }
    return scale16(p)*dot(float2(a),q)-scale16(p+2)*dot(float2(b),m);
}
// Q6_K, 8 lanes per block: lane t owns positions 8u..8u+7 of every 32-group in half t/4.
inline float q6dot8(device const uchar *p,device const float *x,uint t){
    uint h=t/4,u=t%4,l=8*u;
    device const ushort *ql0=(device const ushort *)(p+64*h+l),*ql1=(device const ushort *)(p+64*h+32+l);
    device const ushort *qh=(device const ushort *)(p+128+32*h+l);
    device const char *sc=(device const char *)(p+192+8*h+u/2);
    device const float4 *z=(device const float4 *)(x+128*h+l);
    float sum=0;
    for(uint e=0;e<2;e++){
        uint a=uint(ql0[2*e])|(uint(ql0[2*e+1])<<16),b=uint(ql1[2*e])|(uint(ql1[2*e+1])<<16),c=uint(qh[2*e])|(uint(qh[2*e+1])<<16);
        for(uint q=0;q<4;q++){
            uint lo=((q&1)?b:a)>>((q&2)?4:0);
            uint v=(lo&0x0f0f0f0fu)|(((c>>(2*q))&0x03030303u)<<4);
            sum+=float(sc[2*q])*dot(float4(as_type<uchar4>(v))-32,z[8*q+e]);
        }
    }
    return scale16(p+208)*sum;
}
inline float q4dot8h(device const uchar *p,device const half *x,uint t){
    uint g=t/2,hf=t%2,j=2*g;device const uchar *s=p+4;
    uint2 a,b;
    if(j<4){a=uint2(s[j],s[j+1])&63u;b=uint2(s[j+4],s[j+5])&63u;}
    else{uint2 u=uint2(s[j+4],s[j+5]);a=(u&15u)|((uint2(s[j-4],s[j-3])>>6)<<4);b=(u>>4)|((uint2(s[j],s[j+1])>>6)<<4);}
    device const uchar4 *qv=(device const uchar4 *)(p+16+32*g+16*hf);
    device const half4 *z=(device const half4 *)(x+64*g+16*hf);
    float2 q=0,m=0;
    for(uint u=0;u<4;u++){
        uchar4 v=qv[u];float4 lo=float4(z[u]),hi=float4(z[8+u]);
        q+=float2(dot(float4(v&15),lo),dot(float4(v>>4),hi));
        m+=float2(lo.x+lo.y+lo.z+lo.w,hi.x+hi.y+hi.z+hi.w);
    }
    return scale16(p)*dot(float2(a),q)-scale16(p+2)*dot(float2(b),m);
}
// NX token rows share one weight load. mv<T> is the NX=1 instance, so greedy and
// verification rows run identical arithmetic.
template<uint NX> inline void q4dot8n(device const uchar *p,device const float *x,uint stride,uint t,thread float *out){
    uint g=t/2,hf=t%2,j=2*g;device const uchar *s=p+4;
    uint2 a,b;
    if(j<4){a=uint2(s[j],s[j+1])&63u;b=uint2(s[j+4],s[j+5])&63u;}
    else{uint2 u=uint2(s[j+4],s[j+5]);a=(u&15u)|((uint2(s[j-4],s[j-3])>>6)<<4);b=(u>>4)|((uint2(s[j],s[j+1])>>6)<<4);}
    device const uchar4 *qv=(device const uchar4 *)(p+16+32*g+16*hf);
    uchar4 vv[4];for(uint u=0;u<4;u++)vv[u]=qv[u];
    float d=scale16(p),dm=scale16(p+2);
    for(uint r=0;r<NX;r++){
        device const float4 *z=(device const float4 *)(x+r*stride+64*g+16*hf);
        float2 q=0,m=0;
        for(uint u=0;u<4;u++){
            uchar4 v=vv[u];float4 lo=z[u],hi=z[8+u];
            q+=float2(dot(float4(v&15),lo),dot(float4(v>>4),hi));
            m+=float2(lo.x+lo.y+lo.z+lo.w,hi.x+hi.y+hi.z+hi.w);
        }
        out[r]+=d*dot(float2(a),q)-dm*dot(float2(b),m);
    }
}
template<uint NX> inline void q6dot8n(device const uchar *p,device const float *x,uint stride,uint t,thread float *out){
    uint h=t/4,u=t%4,l=8*u;
    device const ushort *ql0=(device const ushort *)(p+64*h+l),*ql1=(device const ushort *)(p+64*h+32+l);
    device const ushort *qh=(device const ushort *)(p+128+32*h+l);
    device const char *sc=(device const char *)(p+192+8*h+u/2);
    float4 f[2][4];float scl[4];
    for(uint q=0;q<4;q++)scl[q]=float(sc[2*q]);
    for(uint e=0;e<2;e++){
        uint a=uint(ql0[2*e])|(uint(ql0[2*e+1])<<16),b=uint(ql1[2*e])|(uint(ql1[2*e+1])<<16),c=uint(qh[2*e])|(uint(qh[2*e+1])<<16);
        for(uint q=0;q<4;q++){
            uint lo=((q&1)?b:a)>>((q&2)?4:0);
            uint v=(lo&0x0f0f0f0fu)|(((c>>(2*q))&0x03030303u)<<4);
            f[e][q]=float4(as_type<uchar4>(v))-32;
        }
    }
    float d=scale16(p+208);
    for(uint r=0;r<NX;r++){
        device const float4 *z=(device const float4 *)(x+r*stride+128*h+l);
        float sum=0;
        for(uint e=0;e<2;e++)for(uint q=0;q<4;q++)sum+=scl[q]*dot(f[e][q],z[8*q+e]);
        out[r]+=d*sum;
    }
}
template<uint T,uint NX> inline void mvn(device const uchar *w,device const float *x,uint k,uint lane,thread float *out) {
    float sum[NX];for(uint r=0;r<NX;r++)sum[r]=0;
    if(T==8) {
        for(uint i=lane;i<k/8;i+=32) {
            device const uchar *p=w+34*(i/4);
            device const short *v=(device const short *)(p+2)+(i%4)*4;
            float4 w0=float4(as_type<char4>(short2(v[0],v[1]))),w1=float4(as_type<char4>(short2(v[2],v[3])));float d=scale16(p);
            for(uint r=0;r<NX;r++){device const float4 *z=(device const float4 *)(x+r*k)+2*i;sum[r]+=d*(dot(w0,z[0])+dot(w1,z[1]));}
        }
    } else if(T==12) {
        for(uint i=lane/8;i<k/256;i+=4) q4dot8n<NX>(w+i*144,x+i*256,k,lane%8,sum);
    } else {
        for(uint i=lane/8;i<k/256;i+=4) q6dot8n<NX>(w+i*210,x+i*256,k,lane%8,sum);
    }
    for(uint r=0;r<NX;r++)out[r]=simd_sum(sum[r]);
}
template<uint T> inline float mv(device const uchar *w,device const float *x,uint k,uint lane) {
    float o[1];mvn<T,1>(w,x,k,lane,o);return o[0];
}
#define GEMV(NAME,T,PAIR) kernel void NAME(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],constant uint4 &cfg [[buffer(3)]],uint2 tid [[thread_position_in_grid]]) { \
    uint row=tid.x/32,lane=tid.x%32; if(row>=cfg.y)return; \
    if(PAIR){float o[2];mvn<T,2>(w+size_t(row)*cfg.z,x,cfg.x,lane,o);if(!lane){y[row]=o[0];y[cfg.y+row]=o[1];}return;} \
    float out=mv<T>(w+size_t(row)*cfg.z,x+tid.y*cfg.x,cfg.x,lane); \
    if (!lane)y[tid.y*cfg.y+row]=out; }
GEMV(gemv8,8,false)
GEMV(gemv12,12,false)
GEMV(gemv14,14,false)
GEMV(pair8,8,true)
GEMV(pair12,12,true)
GEMV(pair14,14,true)
// Q4_K with NR rows per SIMD group: activations are loaded once per block for all rows.
template<uint NR> inline void q4rows(device const uchar *w,uint stride,device const float *x,uint k,uint lane,thread float *out){
    uint pair=(lane%16)/4,i=lane%4,j=2*pair;
    for(uint r=0;r<NR;r++)out[r]=0;
    for(uint blk=lane/16;blk<k/256;blk+=2){
        device const float4 *z=(device const float4 *)(x+blk*256)+pair*16+2*i;
        float4 z0=z[0],z1=z[1],z8=z[8],z9=z[9];
        float2 m=float2(dot(z0+z1,float4(1)),dot(z8+z9,float4(1)));
        for(uint r=0;r<NR;r++){
            device const uchar *p=w+r*stride+blk*144;device const uchar *s=p+4;
            uint2 a,b;
            if(j<4){a=uint2(s[j],s[j+1])&63u;b=uint2(s[j+4],s[j+5])&63u;}
            else{uint2 u=uint2(s[j+4],s[j+5]);a=(u&15u)|((uint2(s[j-4],s[j-3])>>6)<<4);b=(u>>4)|((uint2(s[j],s[j+1])>>6)<<4);}
            device const uchar4 *qv=(device const uchar4 *)(p+16)+2*(lane%16);
            uchar4 v0=qv[0],v1=qv[1];
            float2 q=float2(dot(float4(v0&15),z0)+dot(float4(v1&15),z1),dot(float4(v0>>4),z8)+dot(float4(v1>>4),z9));
            out[r]+=scale16(p)*dot(float2(a),q)-scale16(p+2)*dot(float2(b),m);
        }
    }
}
template<uint NR> kernel void gemv12n(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],device float *y [[buffer(2)]],constant uint4 &cfg [[buffer(3)]],uint2 tid [[thread_position_in_grid]]){
    uint row=tid.x/32*NR,lane=tid.x%32;if(row>=cfg.y)return;
    float o[NR];q4rows<NR>(w+size_t(row)*cfg.z,cfg.z,x+tid.y*cfg.x,cfg.x,lane,o);
    for(uint r=0;r<NR;r++){float s=simd_sum(o[r]);if(!lane)y[tid.y*cfg.y+row+r]=s;}
}
template [[host_name("gemv12x2")]] kernel void gemv12n<2>(device const uchar *,device const float *,device float *,constant uint4 &,uint2);
template [[host_name("gemv12x4")]] kernel void gemv12n<4>(device const uchar *,device const float *,device float *,constant uint4 &,uint2);
