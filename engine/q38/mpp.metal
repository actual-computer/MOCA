
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// Match MOCA tops.metal's cooperative accumulator convention, but keep activations
// in float and unpack the original GGUF rows instead of using a packed checkpoint.
kernel void mpp38(device const uchar *w,device float *input,device float *out,constant uint4 &cfg,constant uint &rows,uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half bt[4096];
    int r=tile.y*64,c=tile.x*64,K=cfg.x,N=cfg.y;
    tensor<device float,dextents<int32_t,2>,tensor_inline> x(input,dextents<int32_t,2>(K,rows));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> b(bt,dextents<int32_t,2>(64,64));
    constexpr auto spec=matmul2d_descriptor(64,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec,execution_simdgroups<4>> op;
    auto first=x.slice(0,r);
    auto acc=op.get_destination_cooperative_tensor<decltype(first),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i))acc[i]=0;
    for(int k=0;k<K;k+=64){
        for(uint j=tid;j<4096;j+=128){
            uint n=c+j/64,idx=k+j%64;
            bt[j]=n<cfg.y && idx<cfg.x?half(deq38(w+size_t(n)*cfg.z,cfg.w,idx)):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=x.slice(k,r);op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i)){
        auto ij=acc.get_multidimensional_index(i);
        uint row=r+ij[1],col=c+ij[0];if(row<rows && col<cfg.y)out[row*N+col]=acc[i];
    }
}
// Decode 16 consecutive K values of one GGUF row into threadgroup half. k0%16==0.
inline void deq16(device const uchar *row,uint type,uint k0,threadgroup half *dst){
    if(type==30){device const ushort *p=(device const ushort *)row+k0;for(uint i=0;i<16;i++)dst[i]=half(as_type<float>(uint(p[i])<<16));return;}
    if(type==8){device const uchar *p=row+34*(k0/32);float d=scale16(p);device const char *q=(device const char *)(p+2+k0%32);for(uint i=0;i<16;i++)dst[i]=half(d*float(q[i]));return;}
    if(type==12){
        device const uchar *p=row+144*(k0/256);uint i0=k0%256,j=i0/32;device const uchar *s=p+4;
        uint d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
        uint m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
        float D=scale16(p)*d,Mn=scale16(p+2)*m;uint sh=4*(j%2);
        device const uchar4 *q=(device const uchar4 *)(p+16+i0/64*32+i0%32);
        for(uint u=0;u<4;u++){uchar4 v=q[u];float4 f=float4((v>>sh)&15)*D-Mn;for(uint e=0;e<4;e++)dst[4*u+e]=half(f[e]);}
        return;
    }
    device const uchar *p=row+210*(k0/256);uint i0=k0%256;
    float d=scale16(p+208)*float(as_type<char>(p[192+i0/16]));
    device const uchar *L=p+i0/128*64+i0%64,*H=p+128+i0/128*32+i0%32;
    uint ls=i0%128>=64?4:0,hs=2*(i0/32%4);
    // Q6_K blocks are 210 bytes, so byte loads only.
    for(uint e=0;e<16;e++)dst[e]=half(d*float(int(((L[e]>>ls)&15)|(((H[e]>>hs)&3)<<4))-32));
}
kernel void tohalf38(device const float4 *x,device half4 *y,uint i [[thread_position_in_grid]]){y[i]=half4(x[i]);}
// 128 rows x 64 columns per threadgroup, half activations, FP32 accumulation.
// Up to four weights of the same input in one dispatch: column tiles are concatenated.
kernel void gemm38(device const uchar *w0 [[buffer(0)]],device half *input [[buffer(1)]],device float *out0 [[buffer(2)]],constant uint4 *cfgs [[buffer(3)]],constant uint4 &ctl [[buffer(4)]],
    device const uchar *w1 [[buffer(5)]],device float *out1 [[buffer(6)]],device const uchar *w2 [[buffer(7)]],device float *out2 [[buffer(8)]],device const uchar *w3 [[buffer(9)]],device float *out3 [[buffer(10)]],
    uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half bt[4096];
    uint seg=0,tx=tile.x;
    while(seg<3 && tx>=(cfgs[seg].y+63)/64){tx-=(cfgs[seg].y+63)/64;seg++;}
    device const uchar *w=seg==0?w0:seg==1?w1:seg==2?w2:w3;device float *out=seg==0?out0:seg==1?out1:seg==2?out2:out3;
    uint4 cfg=cfgs[seg];uint rows=ctl.x;
    int r=tile.y*128,c=tx*64,K=cfg.x,N=cfg.y;
    tensor<device half,dextents<int32_t,2>,tensor_inline> x(input,dextents<int32_t,2>(K,rows));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> b(bt,dextents<int32_t,2>(64,64));
    constexpr auto spec=matmul2d_descriptor(128,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec,execution_simdgroups<8>> op;
    auto first=x.slice(0,r);
    auto acc=op.get_destination_cooperative_tensor<decltype(first),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i))acc[i]=0;
    uint n=tid/4,part=tid%4;device const uchar *row=w+size_t(c+n)*cfg.z;
    for(int k=0;k<K;k+=64){
        uint k0=k+16*part;threadgroup half *dst=bt+n*64+16*part;
        if(c+int(n)<N && int(k0)<K)deq16(row,cfg.w,k0,dst);else for(uint e=0;e<16;e++)dst[e]=0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=x.slice(k,r);op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i)){
        auto ij=acc.get_multidimensional_index(i);
        int row2=r+ij[1],col=c+ij[0];if(row2<int(rows) && col<N)out[row2*N+col]=acc[i];
    }
}
// Causal prompt attention on the matrix units. One threadgroup: 32 query tokens of one head.
// S = QK^T and O += PV run through matmul2d; the online softmax runs on plain threads.
kernel void flashmpp38(device float *q,device float *k,device float *v,device float *y,constant uint4 &cfg,uint2 tg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float S[32*64],alpha[32],rowMax[32],rowSum[32];
    int r0=tg.x*32,h=tg.y,g=h/6,m=cfg.y,pos0=cfg.x;
    int nkeys=pos0+min(r0+32,m);
    tensor<device float,dextents<int32_t,2>,tensor_inline> Q(q+h*512,dextents<int32_t,2>(256,m),array<int32_t,2>({1,12288}));
    tensor<device float,dextents<int32_t,2>,tensor_inline> K(k+g*256,dextents<int32_t,2>(256,nkeys),array<int32_t,2>({1,1024}));
    tensor<device float,dextents<int32_t,2>,tensor_inline> V(v+g*256,dextents<int32_t,2>(256,nkeys),array<int32_t,2>({1,1024}));
    tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> P(S,dextents<int32_t,2>(64,32));
    constexpr auto sd=matmul2d_descriptor(32,64,256,false,true,false,matmul2d_descriptor::mode::multiply);
    constexpr auto od=matmul2d_descriptor(32,256,64,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<sd,execution_simdgroups<4>> sop;matmul2d<od,execution_simdgroups<4>> oop;
    auto qs=Q.slice(0,r0);auto k0=K.slice(0,0);auto v0=V.slice(0,0);
    auto st=sop.get_destination_cooperative_tensor<decltype(qs),decltype(k0),float>();
    auto ot=oop.get_destination_cooperative_tensor<decltype(P),decltype(v0),float>();
    for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i))ot[i]=0;
    if(tid<32){rowMax[tid]=-INFINITY;rowSum[tid]=0;}
    uint row=tid/4,part=tid%4;
    for(int kb=0;kb<nkeys;kb+=64){
        auto ks=K.slice(0,kb);sop.run(qs,ks,st);
        for(ushort i=0;i<st.get_capacity();i++)if(st.is_valid_element(i)){auto ij=st.get_multidimensional_index(i);S[ij[1]*64+ij[0]]=st[i];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint r=row;int pos=pos0+r0+int(r);float mx=-INFINITY;
            for(uint j=part*16;j<part*16+16;j++){float s=kb+int(j)<=pos?S[r*64+j]*0.0625f:-INFINITY;S[r*64+j]=s;mx=max(mx,s);}
            mx=max(mx,simd_shuffle_xor(mx,1));mx=max(mx,simd_shuffle_xor(mx,2));
            float old=rowMax[r],nm=max(old,mx),sum=0;
            for(uint j=part*16;j<part*16+16;j++){float p=exp(S[r*64+j]-nm);S[r*64+j]=p;sum+=p;}
            sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);
            if(!part){float a=exp(old-nm);alpha[r]=a;rowSum[r]=rowSum[r]*a+sum;rowMax[r]=nm;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i)){auto ij=ot.get_multidimensional_index(i);ot[i]*=alpha[ij[1]];}
        auto vs=V.slice(0,kb);oop.run(P,vs,ot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i)){
        auto ij=ot.get_multidimensional_index(i);int r=ij[1],d=ij[0],t=r0+r;
        if(t<m){float gate=q[t*12288+h*512+256+d];y[t*6144+h*256+d]=ot[i]/rowSum[r]/(1+exp(-gate));}
    }
}
// Float-activation variant for the vision tower (parity): same tiling as gemm38.
kernel void gemmf38(device const uchar *w,device float *input,device float *out,constant uint4 &cfg,constant uint &rows,uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half bt[4096];
    int r=tile.y*128,c=tile.x*64,K=cfg.x,N=cfg.y;
    tensor<device float,dextents<int32_t,2>,tensor_inline> x(input,dextents<int32_t,2>(K,rows));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> b(bt,dextents<int32_t,2>(64,64));
    constexpr auto spec=matmul2d_descriptor(128,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec,execution_simdgroups<8>> op;
    auto first=x.slice(0,r);
    auto acc=op.get_destination_cooperative_tensor<decltype(first),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i))acc[i]=0;
    uint n=tid/4,part=tid%4;device const uchar *row=w+size_t(c+n)*cfg.z;
    for(int k=0;k<K;k+=64){
        uint k0=k+16*part;threadgroup half *dst=bt+n*64+16*part;
        if(c+int(n)<N && int(k0)<K)deq16(row,cfg.w,k0,dst);else for(uint e=0;e<16;e++)dst[e]=0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=x.slice(k,r);op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i)){
        auto ij=acc.get_multidimensional_index(i);
        int row2=r+ij[1],col=c+ij[0];if(row2<int(rows) && col<N)out[row2*N+col]=acc[i];
    }
}
// Vision attention (bidirectional, head_dim 72) on the matrix units, fp32 operands.
#define VK 128
kernel void vflash38(device float *qkv,device float *out,constant uint &len,uint2 tg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float S[32*VK],alpha[32],rowMax[32],rowSum[32];
    int r0=tg.x*32,h=tg.y,n=len;
    tensor<device float,dextents<int32_t,2>,tensor_inline> Q(qkv+h*72,dextents<int32_t,2>(72,n),array<int32_t,2>({1,3456}));
    tensor<device float,dextents<int32_t,2>,tensor_inline> K(qkv+1152+h*72,dextents<int32_t,2>(72,n),array<int32_t,2>({1,3456}));
    tensor<device float,dextents<int32_t,2>,tensor_inline> V(qkv+2304+h*72,dextents<int32_t,2>(72,n),array<int32_t,2>({1,3456}));
    tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> P(S,dextents<int32_t,2>(VK,32));
    constexpr auto sd=matmul2d_descriptor(32,VK,dynamic_length_v<int>,false,true,false,matmul2d_descriptor::mode::multiply);
    constexpr auto od=matmul2d_descriptor(32,72,VK,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<sd,execution_simdgroups<4>> sop;matmul2d<od,execution_simdgroups<4>> oop;
    auto qs=Q.slice(0,r0);auto k0=K.slice(0,0);auto v0=V.slice(0,0);
    auto st=sop.get_destination_cooperative_tensor<decltype(qs),decltype(k0),float>();
    auto ot=oop.get_destination_cooperative_tensor<decltype(P),decltype(v0),float>();
    for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i))ot[i]=0;
    if(tid<32){rowMax[tid]=-INFINITY;rowSum[tid]=0;}
    uint row=tid/4,part=tid%4;const float scale=rsqrt(72.0f);
    for(int kb=0;kb<n;kb+=VK){
        auto ks=K.slice(0,kb);sop.run(qs,ks,st);
        for(ushort i=0;i<st.get_capacity();i++)if(st.is_valid_element(i)){auto ij=st.get_multidimensional_index(i);S[ij[1]*VK+ij[0]]=st[i];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint r=row;float mx=-INFINITY;
            for(uint j=part*(VK/4);j<(part+1)*(VK/4);j++){float s=kb+int(j)<n?S[r*VK+j]*scale:-INFINITY;S[r*VK+j]=s;mx=max(mx,s);}
            mx=max(mx,simd_shuffle_xor(mx,1));mx=max(mx,simd_shuffle_xor(mx,2));
            float old=rowMax[r],nm=max(old,mx),sum=0;
            for(uint j=part*(VK/4);j<(part+1)*(VK/4);j++){float p=exp(S[r*VK+j]-nm);S[r*VK+j]=p;sum+=p;}
            sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,2);
            if(!part){float a=exp(old-nm);alpha[r]=a;rowSum[r]=rowSum[r]*a+sum;rowMax[r]=nm;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i)){auto ij=ot.get_multidimensional_index(i);ot[i]*=alpha[ij[1]];}
        auto vs=V.slice(0,kb);oop.run(P,vs,ot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<ot.get_capacity();i++)if(ot.is_valid_element(i)){
        auto ij=ot.get_multidimensional_index(i);int r=ij[1],d=ij[0],t=r0+r;
        if(t<n)out[t*1152+h*72+d]=ot[i]/rowSum[r];
    }
}
