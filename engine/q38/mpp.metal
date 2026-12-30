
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
// Decode 32 Q4_K weights (low nibbles -> dstLo, high nibbles -> dstLo+32) from 16 qs bytes in one pass.
inline void deq32_q4k(device const uchar *row,uint k,uint part,threadgroup half *dstRow){
    uint g=(k%256)/64+(part>>1),off16=(part&1)*16;
    device const uchar *p=row+144*(k/256);device const uchar *s=p+4;
    uint j0=2*g,j1=j0+1;
    uint d0,m0,d1,m1;
    if(j0<4){
        d0=s[j0]&63;m0=s[j0+4]&63;
        d1=s[j1]&63;m1=s[j1+4]&63;
    }else{
        d0=(s[j0+4]&15)+16*(s[j0-4]>>6);m0=(s[j0+4]>>4)+16*(s[j0]>>6);
        d1=(s[j1+4]&15)+16*(s[j1-4]>>6);m1=(s[j1+4]>>4)+16*(s[j1]>>6);
    }
    float ds=scale16(p),ms=scale16(p+2);
    float D0=ds*d0,Mn0=ms*m0,D1=ds*d1,Mn1=ms*m1;
    device const uchar4 *q=(device const uchar4 *)(p+16+g*32+off16);
    threadgroup half4 *lo=(threadgroup half4 *)(dstRow+(part>>1)*64+off16);
    threadgroup half4 *hi=lo+8;
    for(uint u=0;u<4;u++){
        uchar4 v=q[u];
        lo[u]=half4(float4(v&15)*D0-Mn0);
        hi[u]=half4(float4(v>>4)*D1-Mn1);
    }
}
// Decode 32 Q6_K weights (elements part*16..+15 and +64..+79 of half h) from 16 ql + 16 qh bytes in one pass.
inline void deq32_q6k(device const uchar *row,uint k,uint part,threadgroup half *dstRow){
    device const uchar *p=row+210*(k/256);
    uint h=(k%256)/128;
    float d=scale16(p+208);
    float d0=d*float(as_type<char>(p[192+8*h+part]));
    float d1=d*float(as_type<char>(p[192+8*h+4+part]));
    device const ushort *L=(device const ushort *)(p+64*h+16*part);
    device const ushort *H=(device const ushort *)(p+128+32*h+16*(part&1));
    uint hs0=2*(part>>1),hs1=hs0+4;
    threadgroup half4 *lo=(threadgroup half4 *)(dstRow+16*part);
    threadgroup half4 *hi=lo+16;
    for(uint u=0;u<4;u++){
        uchar4 lv=as_type<uchar4>(ushort2(L[2*u],L[2*u+1]));
        uchar4 hv=as_type<uchar4>(ushort2(H[2*u],H[2*u+1]));
        lo[u]=half4(d0*float4(int4((lv&15)|(((hv>>hs0)&3)<<4))-32));
        hi[u]=half4(d1*float4(int4((lv>>4)|(((hv>>hs1)&3)<<4))-32));
    }
}
// Decode 16 consecutive K values of one GGUF row into threadgroup half. k0%16==0.
inline void deq16(device const uchar *row,uint type,uint k0,threadgroup half *dst){
    threadgroup half4 *dst4=(threadgroup half4 *)dst;
    if(type==30){device const ushort4 *p=(device const ushort4 *)((device const ushort *)row+k0);for(uint u=0;u<4;u++)dst4[u]=half4(as_type<float4>(uint4(p[u])<<16));return;}
    if(type==8){device const uchar *p=row+34*(k0/32);float d=scale16(p);device const char *q=(device const char *)(p+2+k0%32);for(uint u=0;u<4;u++){uint e=4*u;dst4[u]=half4(d*float4(q[e],q[e+1],q[e+2],q[e+3]));}return;}
    if(type==12){
        device const uchar *p=row+144*(k0/256);uint i0=k0%256,j=i0/32;device const uchar *s=p+4;
        uint d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
        uint m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
        float D=scale16(p)*d,Mn=scale16(p+2)*m;uint sh=4*(j%2);
        device const uchar4 *q=(device const uchar4 *)(p+16+i0/64*32+i0%32);
        for(uint u=0;u<4;u++){uchar4 v=q[u];dst4[u]=half4(float4((v>>sh)&15)*D-Mn);}
        return;
    }
    device const uchar *p=row+210*(k0/256);uint i0=k0%256;
    float d=scale16(p+208)*float(as_type<char>(p[192+i0/16]));
    device const uchar *L=p+i0/128*64+i0%64,*H=p+128+i0/128*32+i0%32;
    uint ls=i0%128>=64?4:0,hs=2*(i0/32%4);
    // Q6_K blocks are 210 bytes, so byte loads only.
    for(uint u=0;u<4;u++){
        uint e=4*u;
        uchar4 lv=uchar4(L[e],L[e+1],L[e+2],L[e+3]);
        uchar4 hv=uchar4(H[e],H[e+1],H[e+2],H[e+3]);
        dst4[u]=half4(d*float4(int4(((lv>>ls)&15)|(((hv>>hs)&3)<<4))-32));
    }
}
kernel void tohalf38(device const float4 *x,device half4 *y,uint i [[thread_position_in_grid]]){y[i]=half4(x[i]);}
kernel void rmsh38(device const float4 *x,device const float4 *w,device half4 *y,uint l [[thread_index_in_simdgroup]],uint idx [[thread_position_in_grid]]){
    x+=1280*(idx/32);y+=1280*(idx/32);
    float s=0;for(uint i=l;i<1280;i+=32)s+=dot(x[i],x[i]);
    float a=rsqrt(simd_sum(s)/5120+1e-6f);
    for(uint i=l;i<1280;i+=32)y[i]=half4(x[i]*a*w[i]);
}
kernel void addrmsh38(device float4 *x,device const float4 *r,device const float4 *w,device half4 *y,uint l [[thread_index_in_simdgroup]],uint idx [[thread_position_in_grid]]){
    x+=1280*(idx/32);r+=1280*(idx/32);y+=1280*(idx/32);
    float s=0;for(uint i=l;i<1280;i+=32){float4 v=x[i]+r[i];x[i]=v;s+=dot(v,v);}
    float a=rsqrt(simd_sum(s)/5120+1e-6f);
    for(uint i=l;i<1280;i+=32)y[i]=half4(x[i]*a*w[i]);
}
kernel void swigluh38(device const float4 *x,device const float4 *y,device half4 *o,uint i [[thread_position_in_grid]]){
    float4 v=x[i];o[i]=half4(v*y[i]/(1+exp(-v)));
}
kernel void gateh38(device const float4 *x,device const float4 *w,device const float4 *z,device half4 *o,uint i [[thread_position_in_grid]]){
    float4 v=x[i];v*=rsqrt(simd_sum(dot(v,v))/128+1e-6f);
    o[i]=half4(v*w[i%32]*z[i]/(1+exp(-z[i])));
}
// 128 rows x 64 columns per threadgroup, half activations, FP32 accumulation.
// Up to four weights of the same input in one dispatch: column tiles are concatenated.
kernel void gemm38(device const uchar *w0 [[buffer(0)]],device half *input [[buffer(1)]],device float *out0 [[buffer(2)]],constant uint4 *cfgs [[buffer(3)]],constant uint4 &ctl [[buffer(4)]],
    device const uchar *w1 [[buffer(5)]],device float *out1 [[buffer(6)]],device const uchar *w2 [[buffer(7)]],device float *out2 [[buffer(8)]],device const uchar *w3 [[buffer(9)]],device float *out3 [[buffer(10)]],
    uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half bt[8192];
    uint seg=0,tx=tile.x;
    while(seg<3 && tx>=(cfgs[seg].y+63)/64){tx-=(cfgs[seg].y+63)/64;seg++;}
    device const uchar *w=seg==0?w0:seg==1?w1:seg==2?w2:w3;device float *out=seg==0?out0:seg==1?out1:seg==2?out2:out3;
    uint4 cfg=cfgs[seg];uint rows=ctl.x;
    int r=tile.y*128,c=tx*64,K=cfg.x,N=cfg.y;
    tensor<device half,dextents<int32_t,2>,tensor_inline> x(input,dextents<int32_t,2>(K,rows));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> b(bt,dextents<int32_t,2>(128,64));
    constexpr auto spec=matmul2d_descriptor(128,64,128,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec,execution_simdgroups<8>> op;
    auto first=x.slice(0,r);
    auto acc=op.get_destination_cooperative_tensor<decltype(first),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i))acc[i]=0;
    uint n=tid/4,part=tid%4;device const uchar *row=w+size_t(c+n)*cfg.z;
    for(int k=0;k<K;k+=128){
        if(c+int(n)<N && k+128<=K){
            if(cfg.w==12)deq32_q4k(row,uint(k),part,bt+n*128);
            else if(cfg.w==14)deq32_q6k(row,uint(k),part,bt+n*128);
            else{
                uint k0=k+16*part;threadgroup half *dst=bt+n*128+16*part;
                deq16(row,cfg.w,k0,dst);deq16(row,cfg.w,k0+64,dst+64);
            }
        }else{
            uint k0=k+16*part;threadgroup half *dst=bt+n*128+16*part;
            if(c+int(n)<N && int(k0)<K)deq16(row,cfg.w,k0,dst);else for(uint e=0;e<16;e++)dst[e]=0;
            uint k1=k0+64;threadgroup half *dst1=dst+64;
            if(c+int(n)<N && int(k1)<K)deq16(row,cfg.w,k1,dst1);else for(uint e=0;e<16;e++)dst1[e]=0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=x.slice(k,r);op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i)){
        auto ij=acc.get_multidimensional_index(i);
        int row2=r+ij[1],col=c+ij[0];if(row2<int(rows) && col<N)out[row2*N+col]=acc[i];
    }
}
// Fused FFN gate + up + SwiGLU -> half output (128x64x128 MPP tile: cols 0..31=gate, 32..63=up).
kernel void ffn_swiglu38(device const uchar *wg [[buffer(0)]],device const uchar *wu [[buffer(1)]],device half *input [[buffer(2)]],device half *out [[buffer(3)]],constant uint4 *cfgs [[buffer(4)]],constant uint &rows [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half bt[8192];
    uint4 cg=cfgs[0],cu=cfgs[1];
    int r=tile.y*128,c=tile.x*32,K=cg.x,N=cg.y;
    tensor<device half,dextents<int32_t,2>,tensor_inline> x(input,dextents<int32_t,2>(K,rows));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> b(bt,dextents<int32_t,2>(128,64));
    constexpr auto spec=matmul2d_descriptor(128,64,128,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<spec,execution_simdgroups<8>> op;
    auto first=x.slice(0,r);
    auto acc=op.get_destination_cooperative_tensor<decltype(first),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i))acc[i]=0;
    uint n=tid/4,part=tid%4;
    bool isU=n>=32;uint rn=n&31;
    uint4 myCfg=isU?cu:cg;
    device const uchar *myRow=(isU?wu:wg)+size_t(c+rn)*myCfg.z;
    for(int k=0;k<K;k+=128){
        if(c+int(rn)<N && k+128<=K){
            if(myCfg.w==12)deq32_q4k(myRow,uint(k),part,bt+n*128);
            else if(myCfg.w==14)deq32_q6k(myRow,uint(k),part,bt+n*128);
            else{
                uint k0=k+16*part;threadgroup half *dst=bt+n*128+16*part;
                deq16(myRow,myCfg.w,k0,dst);deq16(myRow,myCfg.w,k0+64,dst+64);
            }
        }else{
            uint k0=k+16*part;threadgroup half *dst=bt+n*128+16*part;
            if(c+int(rn)<N && int(k0)<K)deq16(myRow,myCfg.w,k0,dst);else for(uint e=0;e<16;e++)dst[e]=0;
            uint k1=k0+64;threadgroup half *dst1=dst+64;
            if(c+int(rn)<N && int(k1)<K)deq16(myRow,myCfg.w,k1,dst1);else for(uint e=0;e<16;e++)dst1[e]=0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a=x.slice(k,r);op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *tf=(threadgroup float *)bt;
    uint r0=tid/32,c0=tid%32;
    for(int rb=0;rb<128;rb+=64){
        for(ushort i=0;i<acc.get_capacity();i++)if(acc.is_valid_element(i)){
            auto ij=acc.get_multidimensional_index(i);
            int rr=ij[1]-rb;if(rr>=0 && rr<64)tf[rr*64+ij[0]]=acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint u=0;u<8;u++){
            uint rr=r0+8*u;int row2=r+rb+int(rr),col=c+int(c0);
            if(row2<int(rows) && col<N){float g=tf[rr*64+c0];out[row2*N+col]=half(g*tf[rr*64+32+c0]/(1.0f+exp(-g)));}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
