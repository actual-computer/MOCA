#include <metal_simdgroup_matrix>
// Decode one coefficient per thread into a shared K tile. Keep accumulators FP32.
inline float deq38(device const uchar *p,uint type,uint i){
    if(type==30)return as_type<float>(uint(((device const ushort *)p)[i])<<16);
    if(type==8){p+=34*(i/32);return scale16(p)*float(as_type<char>(p[2+i%32]));}
    if(type==12){
        p+=144*(i/256);uint j=i/32%8;device const uchar *s=p+4;
        uint d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
        uint m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
        return scale16(p)*d*((p[16+i%256/64*32+i%32]>>(4*(j%2)))&15)-scale16(p+2)*m;
    }
    p+=210*(i/256);i%=256;
    uint l=p[i/128*64+i%64]>>(i%128>=64?4:0);
    uint h=p[128+i/128*32+i%32]>>(2*(i/32%4));
    return scale16(p+208)*float(as_type<char>(p[192+i/16]))*float(int((l&15)+16*(h&3))-32);
}
// Rows are padded to 32 by the caller. N multiple of 16, K multiple of 16.
kernel void mm38(device const uchar *w,device const float *x,device float *y,constant uint4 &c,uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float A[32*16],B[16*16];
    uint row=tile.y*32,col=tile.x*16;
    simdgroup_float8x8 acc[2];
    for(uint j=0;j<2;j++)acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for(uint k=0;k<c.x;k+=16){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<512;i+=128)A[i]=x[(row+i/16)*c.x+k+i%16];
        for(uint i=tid;i<256;i+=128)B[i]=deq38(w+size_t(col+i/16)*c.z,c.w,k+i%16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint u=0;u<16;u+=8){
            simdgroup_float8x8 a,b;
            simdgroup_load(a,A+sg*128+u,16);
            for(uint j=0;j<2;j++){
                simdgroup_load(b,B+j*128+u,16,ulong2(0),true);
                simdgroup_multiply_accumulate(acc[j],a,b,acc[j]);
            }
        }
    }
    for(uint j=0;j<2;j++)simdgroup_store(acc[j],y+(row+sg*8)*c.y+col+j*8,c.y);
}
// One SIMD group owns a value channel and retains its entire recurrent column.
kernel void scan38(device const float4 *x,device const float *a,device const float *b,device const float *bias,device const float *neg,device float4 *state,device float *y,constant uint &rows,uint i [[thread_position_in_grid]]){
    uint col=i/32,h=col/128,l=i%32;
    float4 v=state[i];
    for(uint t=0;t<rows;t++){
        float4 q=x[(h%16)*32+l],k=x[512+(h%16)*32+l];
        q*=rsqrt(max(simd_sum(dot(q,q)),1e-12f))*rsqrt(128.0f);
        k*=rsqrt(max(simd_sum(dot(k,k)),1e-12f));
        float u=a[t*48+h]+bias[h];
        v*=exp(neg[h]*(max(u,0.0f)+log(1+exp(-abs(u)))));
        v+=k*(sigmoid38(b[t*48+h])*(x[1024+col/4][col%4]-simd_sum(dot(v,k))));
        float s=simd_sum(dot(v,q));if(!l)y[t*6144+col]=s;
        x+=2560;
    }
    state[i]=v;
}
kernel void convscan38(device float *x,device float *history,device const float4 *w,constant uint &rows,uint i [[thread_position_in_grid]]){
    float3 h=float3(history[i],history[10240+i],history[20480+i]);
    for(uint t=0;t<rows;t++){
        float4 v=float4(h,x[i]);h=v.yzw;float a=dot(w[i],v);x[i]=a*sigmoid38(a);x+=10240;
    }
    history[i]=h.x;history[i+10240]=h.y;history[i+20480]=h.z;
}
