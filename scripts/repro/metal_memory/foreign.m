#import <Metal/Metal.h>
static id<MTLBuffer> b;
long ext_make(long n){ id<MTLDevice> d=MTLCreateSystemDefaultDevice(); b=[d newBufferWithLength:n options:MTLResourceStorageModeShared]; memset(b.contents,42,n); return (long)b.gpuAddress; }
long ext_host(void){ return (long)b.contents; }
