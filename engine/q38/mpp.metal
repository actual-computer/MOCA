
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
