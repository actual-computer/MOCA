static void triScan(uint32_t *nr,View x,View a,View b,View bias,View neg,View s,View y){
    static View tmp;
    if(!tmp.b){
        NSError *err=nil;
        NSString *src=[NSString stringWithContentsOfFile:@"tri.metal" encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib=src?[dev newLibraryWithSource:src options:nil error:&err]:nil;
        if(!lib){NSLog(@"%@",err);exit(1);}
        for(NSString *name in lib.functionNames){
            id ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if(!ps){NSLog(@"%@",err);exit(1);}pipes[name]=ps;
        }
        tmp=allocv(32*48*152);
    }
    RUN(factors38,((*nr+7)/8)*48*256,nr,x,a,b,bias,neg,tmp);
    RUN(triangular38,196608,nr,x,tmp,s,y);
}
