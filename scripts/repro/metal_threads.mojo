"""One round trip through a DeviceContext() of its own, called from several threads at once (mt.py)."""
from max.gpu.host import DeviceContext

@export
def mt_round(r: Int64, n: Int64) abi("C") -> Int64:
    try:
        var c = DeviceContext()
        var h = c.enqueue_create_host_buffer[DType.uint8](Int(n))
        (h.unsafe_ptr() + 7)[] = UInt8(Int(r) % 251)
        var d = c.enqueue_create_buffer[DType.uint8](Int(n))
        c.enqueue_copy(d, h)
        var b = c.enqueue_create_host_buffer[DType.uint8](Int(n))
        c.enqueue_copy(b, d)
        c.synchronize()
        return 0 if (b.unsafe_ptr() + 7)[] == UInt8(Int(r) % 251) else 1
    except e:
        print(e)
        return 2
