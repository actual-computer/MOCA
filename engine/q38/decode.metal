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
