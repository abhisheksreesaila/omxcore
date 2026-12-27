"""Typed pointers from raw addresses, where 0 means "not there".

The engine passes buffers between functions as `Int` addresses, and an address of 0 says a buffer is absent: a column with
no validity bitmap, an output nobody asked for. Since Mojo 1.3 `Pointer(unsafe_from_address=0)` stops the program on a CPU,
even when the pointer is never read. `ptr_at` makes the same pointer without that check, so a function may build the pointer
first and test the address before it reads. It compiles to nothing: the address is used as the pointer.
Code that runs only on a GPU keeps `Pointer(unsafe_from_address=)`, which has no check there."""
from std.memory import Pointer
from std.sys import size_of


@always_inline
def ptr_at[P: ImplicitlyCopyable](address: Int) -> P:
    """`address` as a `P` (a `Pointer` type). `P` must be a pointer type: nothing else has an address's size and meaning."""
    comptime assert size_of[P]() == size_of[Int](), "ptr_at makes a pointer: P is not the size of an address"
    return Pointer(to=address).unsafe_bitcast[P]()[]    # lifetime: ok (copies the address out at once)
