#define Q38_TRI_BENCH
#define main engineMain
#include "run.m"
#undef main

static float *ptr(View v){return v.b.contents;}
static void fill(View v,float scale){
    for(size_t i=0;i<v.b.length/4;i++)ptr(v)[i]=scale*(2*drand48()-1);
}
static float diff(float *x,float *y,int n){
    float peak=0;
    for(int i=0;i<n;i++){
        float d=fabsf(x[i]-y[i]);if(!isfinite(d))abort();peak=fmaxf(peak,d);
    }
    return peak;
}
static void check(unsigned n){
    enum { S=6144*128 };
    View x=allocv(n*10240),a=allocv(n*48),b=allocv(n*48),bias=allocv(48),neg=allocv(48),initial=allocv(S);
    View s[]={allocv(S),allocv(S)},y[]={allocv(n*6144),allocv(n*6144)};
    fill(initial,.2);fill(x,1);fill(a,4);fill(b,5);fill(bias,1);
    for(int h=0;h<48;h++)ptr(neg)[h]=-(h+1)*.03f;
    uint32_t nr[]={n,0,0,0};double best[]={INFINITY,INFINITY};
    for(int round=0;round<4;round++)for(int k=0;k<2;k++)@autoreleasepool {
        int j=k^(round&1);
        memcpy(ptr(s[j]),ptr(initial),S*4);memset(ptr(y[j]),255,n*6144*4);
        id<MTLCommandBuffer> cb=[queue commandBuffer];enc=[cb computeCommandEncoder];
        if(!round&&!k)RUN(qknorm38,1024*n,NULL,x);
        if(j)triScan(nr,x,a,b,bias,neg,s[j],y[j]);
        else RUN(scann38,196608,nr,x,a,b,bias,neg,s[j],y[j]);
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.error){NSLog(@"%@",cb.error);exit(1);}
        if(round)best[j]=fmin(best[j],1e3*(cb.GPUEndTime-cb.GPUStartTime));
    }
    float dy=diff(ptr(y[0]),ptr(y[1]),6144*n),ds=diff(ptr(s[0]),ptr(s[1]),S),cpu=0;
    for(int h=0;h<48;h++){
        int c=h*128+h*13%128;float v[128];memcpy(v,ptr(initial)+128*c,sizeof v);
        for(unsigned t=0;t<n;t++){
            float *q=ptr(x)+t*10240+h%16*128,*key=q+2048;
            float u=ptr(a)[t*48+h]+ptr(bias)[h];
            float decay=expf(ptr(neg)[h]*log1pf(expf(u))),dot=0,z=0;
            for(int l=0;l<128;l++){v[l]*=decay;dot+=v[l]*key[l];}
            float d=(ptr(x)[t*10240+4096+c]-dot)/(1+expf(-ptr(b)[t*48+h]));
            for(int l=0;l<128;l++){v[l]+=d*key[l];z+=v[l]*q[l];}
            cpu=fmaxf(cpu,diff(&z,ptr(y[1])+t*6144+c,1));
        }
        cpu=fmaxf(cpu,diff(v,ptr(s[1])+c*128,128));
    }
    printf("%u serial/tri ms %.4f %.4f max y/state/cpu %.3g %.3g %.3g\n",n,best[0],best[1],dy,ds,cpu);
    if(fmaxf(cpu,fmaxf(dy,ds))>1e-5)exit(1);
}
int main(int argc,char **argv){@autoreleasepool {
    if(argc>1)return engineMain(argc,argv);
    init(NULL,NULL,0);srand48(38);
    unsigned lengths[]={1,7,8,9,15,17,255,256};
    for(unsigned i=0;i<sizeof lengths/sizeof *lengths;i++)@autoreleasepool{check(lengths[i]);}
    return 0;
}}
