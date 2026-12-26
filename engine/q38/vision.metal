// Qwen visual positions are enumerated in 2x2 merge order.
inline uint2 grid38(uint t,uint width){return uint2((t/4)%(width/2)*2+t%2,(t/4)/(width/2)*2+(t/2)%2);}
kernel void patch38(device const uchar *rgb,device const float *w0,device const float *w1,device const float *bias,device const float *pe,device float *out,constant uint4 &grid,uint i [[thread_position_in_grid]]){
    uint t=i/1152,c=i%1152;uint2 p=grid38(t,grid.x);
    float2 uv=float2(p)*47.0f/float2(grid.xy-1);uint2 lo=uint2(uv),hi=min(lo+1,47u);float2 d=uv-float2(lo);
    float a=mix(pe[(lo.y*48+lo.x)*1152+c],pe[(lo.y*48+hi.x)*1152+c],d.x);
    float b=mix(pe[(hi.y*48+lo.x)*1152+c],pe[(hi.y*48+hi.x)*1152+c],d.x);
    float y=bias[c]+mix(a,b,d.y);
    for(uint j=0;j<768;j++){
        uint k=((p.y*16+j%256/16)*grid.x*16+p.x*16+j%16)*3+j/256;
        float px=float(rgb[k])/127.5f-1;y+=(w0[c*768+j]+w1[c*768+j])*(grid.z?float(half(px)):px);
    }
    out[i]=y;
}
kernel void ln38(device const float *x,device const float *w,device const float *b,device float *y,uint i [[thread_position_in_grid]]){
    uint l=i%32;x+=i/32*1152;y+=i/32*1152;float s=0;
    for(uint j=l;j<1152;j+=32)s+=x[j];float m=simd_sum(s)/1152;s=0;
    for(uint j=l;j<1152;j+=32){float v=x[j]-m;s+=v*v;}
    float f=rsqrt(simd_sum(s)/1152+1e-6f);for(uint j=l;j<1152;j+=32)y[j]=(x[j]-m)*f*w[j]+b[j];
}
kernel void vpos38(device float *x,device const float *bias,constant uint &width,uint i [[thread_position_in_grid]]){
    uint t=i/1728,j=i%1728,l=j%36,offset=j/36*72+l;
    uint2 p=grid38(t,width);float a=l<18?p.y:p.x;
    float theta=j<1152?a*pow(10000.0f,-float(l%18)/18):0;
    x+=t*3456+offset;float u=x[0]+bias[offset],v=x[36]+bias[offset+36];
    x[0]=u*cos(theta)-v*sin(theta);x[36]=u*sin(theta)+v*cos(theta);
}
kernel void visionatt38(device const float *qkv,device float *out,constant uint &len,uint i [[thread_position_in_grid]]){
    uint t=i/512,h=i%512/32,l=i%32;float3 acc=0;float peak=-INFINITY,sum=0;
    qkv+=h*72;device const float *q=qkv+t*3456;
    for(uint j=0;j<len;j++){
        device const float *k=qkv+j*3456+1152;
        float s=q[l]*k[l]+q[l+32]*k[l+32];if(l<8)s+=q[l+64]*k[l+64];
        s=simd_sum(s)*rsqrt(72.0f);float m=max(peak,s),a=exp(peak-m),b=exp(s-m);
        acc=acc*a+b*float3(k[1152+l],k[1184+l],l<8?k[1216+l]:0);sum=sum*a+b;peak=m;
    }
    out+=t*1152+h*72+l;out[0]=acc.x/sum;out[32]=acc.y/sum;if(l<8)out[64]=acc.z/sum;
}
kernel void residual38(device float *x,device const float *y,device const float *b,uint i [[thread_position_in_grid]]){x[i]+=y[i]+b[i%1152];}
kernel void gelu38(device float *x,device const float *b,constant uint &width,uint i [[thread_position_in_grid]]){
    float v=x[i]+b[i%width];
    x[i]=0.5f*v*(1+tanh(clamp(0.7978845608f*(v+0.044715f*v*v*v),-10.0f,10.0f)));
}
kernel void vbias38(device float *x,device const float *b,uint i [[thread_position_in_grid]]){x[i]+=b[i%5120];}
// Exact GELU for the merger (HF nn.GELU()). erf by Abramowitz-Stegun 7.1.26, |error| < 1.5e-7.
inline float erf38(float x){
    float t=1/(1+0.3275911f*fabs(x));
    float y=1-(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exp(-x*x);
    return copysign(y,x);
}
kernel void gelue38(device float *x,device const float *b,constant uint &width,uint i [[thread_position_in_grid]]){
    float v=x[i]+b[i%width];x[i]=0.5f*v*(1+erf38(v*0.70710678f));
}
