// Q38_PROF=1: one encoder per dispatch, GPU timestamps at encoder boundaries.
// Totals are printed per label (kernel[:tensor]) at exit. Encoder splits add their own cost.
static int profOn=-1;
static id<MTLCounterSampleBuffer> profSB;
static id<MTLCommandBuffer> profCB;
static unsigned profIdx;
static char profLabels[8192][80];
static const char *profTag;
static double profScale=1,profBuffers,profGPU,gpuSeconds;
static NSMutableDictionary<NSString *,NSMutableArray *> *profTotals;
static void profReport(void){
    if(!profTotals.count)return;
    NSArray *keys=[profTotals keysSortedByValueUsingComparator:^NSComparisonResult(NSArray *a,NSArray *b){return [b[0] compare:a[0]];}];
    double all=0;for(NSString *k in keys)all+=[profTotals[k][0] doubleValue];
    fprintf(stderr,"prof %.0f command buffers, encoder sum %.3f ms, command-buffer GPU %.3f ms\n",profBuffers,all*1e3,profGPU*1e3);
    for(NSString *k in keys)fprintf(stderr,"prof %-40s %10.3f ms %6.2f%% n=%d\n",k.UTF8String,[profTotals[k][0] doubleValue]*1e3,100*[profTotals[k][0] doubleValue]/all,[profTotals[k][1] intValue]);
}
static id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> cb){
    if(profOn<0){
        profOn=getenv("Q38_PROF")!=NULL;
        if(profOn){
            for(id<MTLCounterSet> s in dev.counterSets)if([s.name isEqualToString:MTLCommonCounterSetTimestamp]){
                MTLCounterSampleBufferDescriptor *d=[MTLCounterSampleBufferDescriptor new];
                d.counterSet=s;d.sampleCount=4096;d.storageMode=MTLStorageModeShared;
                NSError *err=nil;profSB=[dev newCounterSampleBufferWithDescriptor:d error:&err];
                if(!profSB)NSLog(@"%@",err);
            }
            if(!profSB){profOn=0;}else{
                MTLTimestamp c0,g0,c1,g1;[dev sampleTimestamps:&c0 gpuTimestamp:&g0];usleep(200000);[dev sampleTimestamps:&c1 gpuTimestamp:&g1];
                mach_timebase_info_data_t tb;mach_timebase_info(&tb);
                profScale=(double)(c1-c0)*1e-9/(double)(g1-g0);(void)tb;
                profTotals=[NSMutableDictionary dictionary];atexit(profReport);
            }
        }
    }
    profCB=cb;profIdx=0;
    return [cb computeCommandEncoder];
}
static void profMark(NSString *name){
    if(profOn<=0||!profCB||profIdx>=2048)return;
    [enc endEncoding];
    MTLComputePassDescriptor *d=[MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer=profSB;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex=2*profIdx;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex=2*profIdx+1;
    const char *tag=profTag;
    if(tag && !strncmp(tag,"blk.",4)){tag=strchr(tag+4,'.');tag=tag?tag+1:profTag;}
    if(tag && !strncmp(tag,"v.blk.",6)){tag=strchr(tag+6,'.');tag=tag?tag+1:profTag;}
    snprintf(profLabels[profIdx],80,"%s%s%s",name.UTF8String,tag?":":"",tag?tag:"");
    profIdx++;
    enc=[profCB computeCommandEncoderWithDescriptor:d];
}
static void finish(id<MTLCommandBuffer> cb){
    [enc endEncoding];enc=nil;[cb commit];[cb waitUntilCompleted];
    if(cb.error){NSLog(@"%@",cb.error);exit(1);}
    gpuSeconds+=cb.GPUEndTime-cb.GPUStartTime;
    if(profOn>0 && profIdx){
        NSData *data=[profSB resolveCounterRange:NSMakeRange(0,2*profIdx)];
        const MTLCounterResultTimestamp *t=data.bytes;
        for(unsigned i=0;i<profIdx;i++){
            double s=(double)(t[2*i+1].timestamp-t[2*i].timestamp)*profScale;
            NSString *k=@(profLabels[i]);NSMutableArray *v=profTotals[k];
            if(!v)profTotals[k]=v=[NSMutableArray arrayWithObjects:@0.0,@0,nil];
            v[0]=@([v[0] doubleValue]+s);v[1]=@([v[1] intValue]+1);
        }
        profBuffers++;profGPU+=cb.GPUEndTime-cb.GPUStartTime;
    }
    profCB=nil;profIdx=0;
}
