# F-262: MAX refuses a Metal buffer it did not make ("Invalid source buffer").
# clang -fobjc-arc -dynamiclib foreign.m -o libforeign.dylib -framework Metal -framework Foundation -install_name $PWD/libforeign.dylib
# mojo build --target-accelerator metal:1 foreign.mojo -Xlinker $PWD/libforeign.dylib
from max.gpu.host import DeviceContext, DeviceBuffer
from std.ffi import external_call
from std.memory import UnsafePointer

def main() raises:
    var ctx = DeviceContext(api="metal")
    var n = 1 << 20
    var addr = external_call["ext_make", Int](n)
    var hostp = external_call["ext_host", Int]()
    print("gpu address", addr)
    var out = ctx.enqueue_create_buffer[DType.uint8](n)
    var back = ctx.enqueue_create_host_buffer[DType.uint8](n)
    var o = out.unsafe_ptr()
    var p = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)
    try:
        var ext = DeviceBuffer[DType.uint8](ctx, p, n, owning=False)
        ctx.enqueue_copy(back, ext)
        ctx.synchronize()
        print("copy of a foreign buffer reads", (back.unsafe_ptr() + 5)[], "(42 wanted)")
    except e:
        print("copy failed:", e)
