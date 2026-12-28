// Eight time rows per block. D(i,j) is decay from just after j through i.
// Delta = rhs + L Delta, Lij = -beta_i D(i,j) k_i.k_j for j<i.
// Cij = D(i,j) q_i.k_j (j<=i). Store [inverse, C, prefix, beta, suffix].
#include <metal_stdlib>
using namespace metal;
kernel void factors38(device const float4 *x, device const float *a, device const float *b,
                      device const float *bias, device const float *neg, device float *out,
                      constant uint &rows, uint block [[threadgroup_position_in_grid]],
                      uint id [[thread_index_in_threadgroup]]) {
    uint h=block%48, t=block/48*8, i=id/32, lane=id%32;
    uint r=min(t+i,rows-1), p=r*2560+(h%16)*32+lane;
    float4 q=x[p], k=x[p+512];
    float u=a[r*48+h]+bias[h];
    float beta=t+i<rows ? 1/(1+exp(-b[r*48+h])) : 0;
    threadgroup float decay[8], L[64], inv[64];
    if(!lane) decay[i]=t+i<rows ? exp(neg[h]*(max(u,0.f)+log(1+exp(-abs(u))))) : 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out+=block*152;
    float d=1, suffix=1;
    for(int j=7;j>=0;--j){
        if(uint(j)>i){suffix*=decay[j];continue;}
        float4 kj=x[min(t+uint(j),rows-1)*2560+(h%16)*32+lane+512];
        float kk=simd_sum(dot(k,kj)), qk=simd_sum(dot(q,kj));
        if(!lane){
            L[i*8+j]=uint(j)<i ? -beta*d*kk : 0;
            out[64+i*8+j]=d*qk;
        }
        d*=decay[j];
    }
    if(!lane){out[128+i]=d;out[136+i]=beta;out[144+i]=suffix;}
    if(lane<8){
        inv[i*8+lane]=float(i==lane);
        if(lane>i){L[i*8+lane]=0;out[64+i*8+lane]=0;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // L^8=0: (I+L^4)(I+L^2)(I+L) is the exact finite inverse.
    for(int step=0;step<3;step++){
        float v=0, square=0;
        if(id<64){
            v=inv[id];
            for(uint j=0;j<8;j++){
                float l=L[id/8*8+j];
                v+=l*inv[j*8+id%8];square+=l*L[j*8+id%8];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(id<64){inv[id]=v;L[id]=square;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(id<64)out[id]=inv[id];
}

kernel void triangular38(device const float4 *x, device const float *factors,
                         device float4 *state, device float *y, constant uint &rows,
                         uint id [[thread_position_in_grid]]) {
    uint col=id/32, h=col/128, lane=id%32, i=lane%8;
    float4 s=state[id];
    for(uint t=0;t<rows;t+=8){
        device const float *f=factors+(t/8*48+h)*152;
        float4 keys[8];float sk=0,sq=0;
        for(uint j=0;j<8;j++){
            uint p=min(t+j,rows-1)*2560+(h%16)*32+lane;
            keys[j]=x[p+512];
            float a=simd_sum(dot(s,keys[j])), b=simd_sum(dot(s,x[p]));
            if(j==i){sk=a;sq=b;}
        }
        float v=x[min(t+i,rows-1)*2560+1024+col/4][col%4];
        float rhs=f[136+i]*(v-f[128+i]*sk), delta=0;
        for(ushort j=0;j<8;j++)delta+=f[i*8+j]*simd_shuffle(rhs,j);
        float z=f[128+i]*sq;
        s*=f[135];
        for(ushort j=0;j<8;j++){
            float dj=simd_shuffle(delta,j);
            z+=f[64+i*8+j]*dj;
            s+=keys[j]*(f[144+j]*dj);
        }
        if(lane<8 && t+i<rows)y[(t+i)*6144+col]=z;
    }
    state[id]=s;
}
