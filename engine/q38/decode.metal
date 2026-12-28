// All vectors are token-major. One SIMD group per normalized head.
inline float sigmoid38(float x){return 1/(1+exp(-x));}
kernel void embed(device const uchar *p,device float *x,constant uint &type,uint i [[thread_position_in_grid]]) {
    if(type==8){p+=34*(i/32);x[i]=scale16(p)*float(as_type<char>(p[2+i%32]));return;}
    p+=144*(i/256); uint j=(i/32)%8;
    device const uchar *s=p+4;
    uint d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
    uint m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
    uint q=(p[16+i%256/64*32+i%32]>>(4*(j%2)))&15;
    x[i]=scale16(p)*d*q-scale16(p+2)*m;
}
kernel void rms(device const float4 *x,device const float4 *w,device float4 *y,uint l [[thread_index_in_simdgroup]],uint idx [[thread_position_in_grid]]) {
    x+=1280*(idx/32);y+=1280*(idx/32);
    float s=0;
    for(uint i=l;i<1280;i+=32)s+=dot(x[i],x[i]);
    float a=rsqrt(simd_sum(s)/5120+1e-6f);
    for(uint i=l;i<1280;i+=32)y[i]=x[i]*a*w[i];
}
kernel void add38(device float *x,device const float *y,uint i [[thread_position_in_grid]]){x[i]+=y[i];}
kernel void swiglu(device float *x,device const float *y,uint i [[thread_position_in_grid]]){x[i]*=sigmoid38(x[i])*y[i];}
kernel void conv38(device float *x,device float *history,device const float4 *w,device float *nextH,uint i [[thread_position_in_grid]]) {
    float4 v=float4(history[i],history[10240+i],history[20480+i],x[i]);
    nextH[i]=v.y;nextH[10240+i]=v.z;nextH[20480+i]=v.w;
    float a=dot(v,w[i]);x[i]=a*sigmoid38(a);
}
kernel void delta38(device const float4 *x,device const float *a,device const float *b,device const float *bias,device const float *neg,device float4 *state,device float *y,device float4 *nextS,uint i [[thread_position_in_grid]]) {
    uint col=i/32,h=col/128,l=i%32;
    float4 q=x[(h%16)*32+l],k=x[512+(h%16)*32+l];
    q*=rsqrt(max(simd_sum(dot(q,q)),1e-12f)/1.0f)*rsqrt(128.0f);
    k*=rsqrt(max(simd_sum(dot(k,k)),1e-12f));
    float u=a[h]+bias[h];
    float4 v=state[i]*exp(neg[h]*(max(u,0.0f)+log(1+exp(-abs(u)))));
    float update=sigmoid38(b[h])*(x[1024+col/4][col%4]-simd_sum(dot(v,k)));
    v+=update*k;nextS[i]=v;
    float o=simd_sum(dot(v,q));if(!l)y[col]=o;
}
kernel void gate38(device float4 *x,device const float4 *w,device const float4 *z,uint i [[thread_position_in_grid]]) {
    float4 v=x[i];v*=rsqrt(simd_sum(dot(v,v))/128+1e-6f);
    x[i]=v*w[i%32]*z[i]/(1+exp(-z[i]));
}
kernel void rope38(device float *x,device const float *w,constant uint4 &cfg,uint i [[thread_position_in_grid]]) {
    uint h=i/32,l=i%32;x+=h*cfg.x;uint t=h/(cfg.x==512?24:4);
    float s=0;for(uint j=l;j<256;j+=32)s+=x[j]*x[j];
    float a=rsqrt(simd_sum(s)/256+1e-6f);
    uint pos=t+cfg.y,width=cfg.w&65535,height=cfg.w>>16;
    if(width && pos>=cfg.z){
        uint index=pos-cfg.z;
        if(index<width*height)pos=cfg.z+(l%3==1?index/width:l%3==2 && l<30?index%width:0);
        else pos=pos-width*height+max(width,height);
    }
    float theta=float(pos)*pow(1e7f,-float(l)/32);
    float u=x[l]*a*w[l],v=x[l+32]*a*w[l+32];
    x[l]=u*cos(theta)-v*sin(theta);x[l+32]=v*cos(theta)+u*sin(theta);
    for(uint j=l+64;j<256;j+=32)x[j]*=a*w[j];
}
kernel void att38(device const float *q,device const float *k,device const float *v,device float *y,constant uint &len,uint i [[thread_position_in_grid]]) {
    uint h=i/32%24,l=i%32,tok=i/768; q+=tok*12288+512*h;y+=tok*6144; k+=256*(h/6);v+=256*(h/6);
    float acc[8]={0};float peak=-INFINITY,sum=0;
    for(uint t=0;t<len+tok;t++) {
        float s=0;for(uint j=l;j<256;j+=32)s+=q[j]*k[1024*t+j];
        s=simd_sum(s)/16;float m=max(peak,s),a=exp(peak-m),b=exp(s-m);
        for(uint j=0;j<8;j++)acc[j]=acc[j]*a+b*v[1024*t+l+32*j];
        sum=sum*a+b;peak=m;
    }
    for(uint j=0;j<8;j++)y[h*256+l+32*j]=acc[j]/sum*sigmoid38(q[256+l+32*j]);
}
// Split-K decode attention: one SIMD group per (key chunk, head, row), then a combine pass.
// cfg.x = keys visible to row 0, cfg.y = chunk length, cfg.z = chunk count.
kernel void attpart38(device const float *q,device const float *k,device const float *v,device float *part,constant uint4 &cfg,uint3 tg [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint c=tg.x,h=tg.y,tok=tg.z,len=cfg.x+tok,start=c*cfg.y,end=min(start+cfg.y,len);
    device float *out=part+((tok*24+h)*cfg.z+c)*258;
    q+=tok*12288+512*h;k+=256*(h/6);v+=256*(h/6);
    float qr[8];for(uint j=0;j<8;j++)qr[j]=q[l+32*j]/16;
    float acc[8]={0};float peak=-INFINITY,sum=0;
    for(uint t=start;t<end;t++){
        float s=0;for(uint j=0;j<8;j++)s+=qr[j]*k[1024*t+l+32*j];
        s=simd_sum(s);float m=max(peak,s),a=exp(peak-m),b=exp(s-m);
        for(uint j=0;j<8;j++)acc[j]=acc[j]*a+b*v[1024*t+l+32*j];
        sum=sum*a+b;peak=m;
    }
    if(!l){out[0]=peak;out[1]=sum;}
    for(uint j=0;j<8;j++)out[2+l+32*j]=acc[j];
}
kernel void attjoin38(device const float *q,device const float *part,device float *y,constant uint4 &cfg,uint2 tg [[threadgroup_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint h=tg.x,tok=tg.y,len=cfg.x+tok,n=(len+cfg.y-1)/cfg.y;
    device const float *p=part+(tok*24+h)*cfg.z*258;
    float peak=-INFINITY;for(uint c=0;c<n;c++)peak=max(peak,p[c*258]);
    float sum=0,acc[8]={0};
    for(uint c=0;c<n;c++){float w=exp(p[c*258]-peak);sum+=w*p[c*258+1];for(uint j=0;j<8;j++)acc[j]+=w*p[c*258+2+l+32*j];}
    q+=tok*12288+512*h;y+=tok*6144+256*h;
    for(uint j=0;j<8;j++)y[l+32*j]=acc[j]/sum*sigmoid38(q[256+l+32*j]);
}
// ---- fused decode kernels ----
inline float mvany(uint type,device const uchar *w,device const float *x,uint k,uint lane){
    return type==8?mv<8>(w,x,k,lane):type==12?mv<12>(w,x,k,lane):mv<14>(w,x,k,lane);
}
inline void mvany2(uint type,device const uchar *w,device const float *x,uint k,uint lane,thread float *o){
    if(type==8)mvn<8,2>(w,x,k,lane,o);else if(type==12)mvn<12,2>(w,x,k,lane,o);else mvn<14,2>(w,x,k,lane,o);
}
// x += t (when add), then y = rms(x) * w. One 1024-thread group per row.
kernel void addrms38(device float4 *x,device const float4 *t,device const float4 *w,device float4 *y,constant uint4 &cfg,device half4 *yh [[buffer(5)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float part[32];
    x+=1280*row;t+=1280*row;y+=1280*row;
    float4 v[2];float s=0;
    for(uint j=0;j<2;j++){uint i=tid+1024*j;if(i<1280){v[j]=x[i];if(cfg.x){v[j]+=t[i];x[i]=v[j];}s+=dot(v[j],v[j]);}}
    s=simd_sum(s);if(!lane)part[sg]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s=simd_sum(part[lane]);
    float a=rsqrt(s/5120+1e-6f);
    for(uint j=0;j<2;j++){uint i=tid+1024*j;if(i<1280){float4 o=v[j]*a*w[i];y[i]=o;if(cfg.y)yh[1280*row+i]=half4(o);}}
}
// Up to four projections of the same input in one dispatch. cfg[s] = {K,N,row stride,type}.
// ctl = {segments, token rows, conv on segment 0, 0}. The conv epilogue matches conv38 exactly.
kernel void mgemv38(device const uchar *w0 [[buffer(0)]],device const uchar *w1 [[buffer(1)]],device const uchar *w2 [[buffer(2)]],device const uchar *w3 [[buffer(3)]],
    device const float *x [[buffer(4)]],device float *y0 [[buffer(5)]],device float *y1 [[buffer(6)]],device float *y2 [[buffer(7)]],device float *y3 [[buffer(8)]],
    constant uint4 *cfg [[buffer(9)]],constant uint4 &ctl [[buffer(10)]],device float *hist [[buffer(11)]],device const float4 *cw [[buffer(12)]],device float *alt [[buffer(13)]],
    uint gid [[thread_position_in_grid]]){
    uint row=gid/32,lane=gid%32,s=0;
    while(s<ctl.x && row>=cfg[s].y){row-=cfg[s].y;s++;}
    if(s>=ctl.x)return;
    device const uchar *w=s==0?w0:s==1?w1:s==2?w2:w3;device float *y=s==0?y0:s==1?y1:s==2?y2:y3;
    uint4 c=cfg[s];
    float out[2];
    if(ctl.y==2)mvany2(c.w,w+size_t(row)*c.z,x,c.x,lane,out);else out[0]=mvany(c.w,w+size_t(row)*c.z,x,c.x,lane);
    if(lane)return;
    if(s==0 && ctl.z){
        uint i=row;float4 v=float4(hist[i],hist[10240+i],hist[20480+i],out[0]);
        float a=dot(v,cw[i]);y[i]=a*sigmoid38(a);
        hist[i]=v.y;hist[10240+i]=v.z;hist[20480+i]=v.w;
        if(ctl.y==2){
            float4 u=float4(v.yzw,out[1]);float b=dot(u,cw[i]);y[c.y+i]=b*sigmoid38(b);
            alt[i]=u.y;alt[10240+i]=u.z;alt[20480+i]=u.w;
        }
        return;
    }
    for(uint r=0;r<ctl.y;r++)y[r*c.y+row]=out[r];
}
// ff = silu(gate x) * (up x), cfg[0]/cfg[1] for gate/up.
kernel void gateup38(device const uchar *wg [[buffer(0)]],device const uchar *wu [[buffer(1)]],device const float *x [[buffer(2)]],device float *y [[buffer(3)]],
    constant uint4 *cfg [[buffer(4)]],constant uint4 &ctl [[buffer(5)]],device const half *xh [[buffer(6)]],uint gid [[thread_position_in_grid]]){
    uint row=gid/32,lane=gid%32;uint4 g=cfg[0],u=cfg[1];if(row>=g.y)return;
    float a[2],b[2];
    if(ctl.y==2){mvany2(g.w,wg+size_t(row)*g.z,x,g.x,lane,a);mvany2(u.w,wu+size_t(row)*u.z,x,u.x,lane,b);}
    else{a[0]=mvany(g.w,wg+size_t(row)*g.z,x,g.x,lane);b[0]=mvany(u.w,wu+size_t(row)*u.z,x,u.x,lane);}
    if(!lane)for(uint r=0;r<ctl.y;r++)y[r*g.y+row]=a[r]*sigmoid38(a[r])*b[r];
}
// DeltaNet update fused with the gated RMS norm: one 1024-thread group per value head and row.
// Each SIMD group owns four value columns. Matches delta38 then gate38 arithmetic.
kernel void deltagate38(device const float4 *x,device const float *a,device const float *b,device const float *bias,device const float *neg,device float4 *state,device float *y,device float4 *nextS,
    device const float4 *nw,device const float4 *z,uint2 tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint l [[thread_index_in_simdgroup]]){
    threadgroup float outv[128];
    uint h=tg.x,tok=tg.y;
    x+=tok*2560;a+=tok*48;b+=tok*48;y+=tok*6144;z+=tok*1536;
    float4 q=x[(h%16)*32+l],k=x[512+(h%16)*32+l];
    q*=rsqrt(max(simd_sum(dot(q,q)),1e-12f)/1.0f)*rsqrt(128.0f);
    k*=rsqrt(max(simd_sum(dot(k,k)),1e-12f));
    float u=a[h]+bias[h];float decay=exp(neg[h]*(max(u,0.0f)+log(1+exp(-abs(u))))),beta=sigmoid38(b[h]);
    for(uint j=0;j<4;j++){
        uint col=h*128+sg*4+j,i=col*32+l;
        float4 v=state[i]*decay;
        float update=beta*(x[1024+col/4][col%4]-simd_sum(dot(v,k)));
        v+=update*k;nextS[i]=v;
        float o=simd_sum(dot(v,q));if(!l)outv[sg*4+j]=o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        float4 v=float4(outv[4*l],outv[4*l+1],outv[4*l+2],outv[4*l+3]);
        v*=rsqrt(simd_sum(dot(v,v))/128+1e-6f);
        uint i=h*32+l;((device float4 *)y)[i]=v*nw[l]*z[i]/(1+exp(-z[i]));
    }
}
// Token-indexed embedding for GPU-resident greedy decode. cfg = {type,row bytes,slot,0}.
kernel void embedi38(device const uchar *base,device const int *slots,device float *x,constant uint4 &cfg,uint i [[thread_position_in_grid]]) {
    device const uchar *p=base+size_t(slots[cfg.z])*cfg.y;
    if(cfg.x==8){p+=34*(i/32);x[i]=scale16(p)*float(as_type<char>(p[2+i%32]));return;}
    p+=144*(i/256); uint j=(i/32)%8;
    device const uchar *s=p+4;
    uint d=j<4?s[j]&63:(s[j+4]&15)+16*(s[j-4]>>6);
    uint m=j<4?s[j+4]&63:(s[j+4]>>4)+16*(s[j]>>6);
    uint q=(p[16+i%256/64*32+i%32]>>(4*(j%2)))&15;
    x[i]=scale16(p)*d*q-scale16(p+2)*m;
}
// First index of the maximum, like the host loop. One 1024-thread group.
kernel void argmax38(device const float *v,device int *slots,constant uint4 &cfg,uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float bv[32];threadgroup int bi[32];
    float best=-INFINITY;int idx=0x7fffffff;
    for(uint j=tid;j<248320;j+=1024){float s=v[j];if(s>best){best=s;idx=j;}}
    for(uint o=16;o;o/=2){float b2=simd_shuffle_down(best,o);int i2=simd_shuffle_down(idx,o);if(b2>best||(b2==best&&i2<idx)){best=b2;idx=i2;}}
    if(!lane){bv[sg]=best;bi[sg]=idx;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        best=bv[lane];idx=bi[lane];
        for(uint o=16;o;o/=2){float b2=simd_shuffle_down(best,o);int i2=simd_shuffle_down(idx,o);if(b2>best||(b2==best&&i2<idx)){best=b2;idx=i2;}}
        if(!lane)slots[cfg.x]=idx;
    }
}

// Read one word per 16 KiB page so the GPU maps every weight page before first use.
kernel void touch38(device const uint *p,device atomic_uint *sink,uint i [[thread_position_in_grid]]){
    if(p[size_t(i)*4096]==0x9e3779b9u)atomic_fetch_add_explicit(sink,1,memory_order_relaxed);
}
