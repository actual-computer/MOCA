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
// Causal flash attention for a prompt block. A threadgroup owns 8 query tokens of
// one KV head; each of its 6 SIMD groups is one query head (8 rows x 256 dims).
kernel void flash38(device const float *q,device const float *k,device const float *v,device float *y,constant uint4 &cfg,uint2 tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float Sall[6*256],Dall[6*64],Mall[6*8],Lall[6*8];
    threadgroup float *S=Sall+sg*256,*D=Dall+sg*64,*Mr=Mall+sg*8,*Lr=Lall+sg*8;
    uint t0=tg.x*8,g=tg.y,h=g*6+sg;
    device const float *Q=q+t0*12288+h*512;
    uint nkeys=cfg.x+min(t0+8,cfg.y);
    simdgroup_float8x8 O[32];
    for(uint j=0;j<32;j++)O[j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    if(lane<8){Mr[lane]=-INFINITY;Lr[lane]=0;}
    for(uint i=lane;i<64;i+=32)D[i]=0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint kb=0;kb<nkeys;kb+=32){
        for(uint c=0;c<4;c++){
            simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.0f),qa,kt;
            device const float *K=k+(kb+8*c)*1024+g*256;
            for(uint d=0;d<32;d++){
                simdgroup_load(qa,Q+8*d,12288);
                simdgroup_load(kt,K+8*d,1024,ulong2(0),true);
                simdgroup_multiply_accumulate(acc,qa,kt,acc);
            }
            simdgroup_store(acc,S+8*c,32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<8){
            uint r=lane,pos=cfg.x+t0+r;float old=Mr[r],mx=old;
            for(uint j=0;j<32;j++){float s=kb+j<=pos?S[r*32+j]/16:-INFINITY;S[r*32+j]=s;mx=max(mx,s);}
            float a=exp(old-mx),sum=0;
            for(uint j=0;j<32;j++){float p=exp(S[r*32+j]-mx);S[r*32+j]=p;sum+=p;}
            Lr[r]=Lr[r]*a+sum;Mr[r]=mx;D[r*9]=a;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dg,p,vv;simdgroup_load(dg,D,8);
        for(uint j=0;j<32;j++)simdgroup_multiply(O[j],dg,O[j]);
        for(uint kk=0;kk<4;kk++){
            simdgroup_load(p,S+8*kk,32);
            device const float *V=v+(kb+8*kk)*1024+g*256;
            for(uint j=0;j<32;j++){simdgroup_load(vv,V+8*j,1024);simdgroup_multiply_accumulate(O[j],p,vv,O[j]);}
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane<8)D[lane*9]=1/Lr[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dg;simdgroup_load(dg,D,8);
    device float *Y=y+t0*6144+h*256;
    for(uint j=0;j<32;j++){simdgroup_multiply(O[j],dg,O[j]);simdgroup_store(O[j],Y+8*j,6144);}
    simdgroup_barrier(mem_flags::mem_device);
    for(uint i=lane;i<2048;i+=32){uint r=i/256,d=i%256;if(t0+r<cfg.y)Y[r*6144+d]*=sigmoid38(Q[r*12288+256+d]);}
}

// Normalize every key-head q and k once per prompt row (q also takes the 1/sqrt(128) scale).
kernel void qknorm38(device float4 *x,uint i [[thread_position_in_grid]]){
    uint row=i/1024,h=(i/32)%32,l=i%32;device float4 *p=x+row*2560+h*32+l;
    float4 v=*p;float s=rsqrt(max(simd_sum(dot(v,v)),1e-12f));*p=v*(h<16?s*rsqrt(128.0f):s);
}
kernel void scann38(device const float4 *x,device const float *a,device const float *b,device const float *bias,device const float *neg,device float4 *state,device float *y,constant uint &rows,uint i [[thread_position_in_grid]]){
    uint col=i/32,h=col/128,l=i%32;
    float4 v=state[i];
    for(uint t=0;t<rows;t++){
        float4 q=x[(h%16)*32+l],k=x[512+(h%16)*32+l];
        float u=a[t*48+h]+bias[h];
        v*=exp(neg[h]*(max(u,0.0f)+log(1+exp(-abs(u)))));
        v+=k*(sigmoid38(b[t*48+h])*(x[1024+col/4][col%4]-simd_sum(dot(v,k))));
        float s=simd_sum(dot(v,q));if(!l)y[t*6144+col]=s;
        x+=2560;
    }
    state[i]=v;
}
