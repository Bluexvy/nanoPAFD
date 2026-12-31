"""CUDA C ABI. IPC mappings stay alive until all peers have detached."""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path

import torch

from ..config import MAX_ROWS

INPUT_BYTES = 2 * (128 + MAX_ROWS * (4096 + 16 + 8)) + 128
OUTPUT_BYTES = 2 * MAX_ROWS * 4096 + 128
WORKSPACE_BYTES = 5384 * 1024


@lru_cache(maxsize=1)
def library():
    p = Path(__file__).resolve()
    installed = p.parents[1] / "libnanopaf.so"
    built = p.parents[2] / "build" / "libnanopaf.so"
    default = installed if installed.is_file() and not built.is_file() else built
    path = Path(os.environ.get("NANOPAF_LIBRARY", default))
    if not path.is_file():
        raise RuntimeError(f"{path} missing. Build with CMake or set NANOPAF_LIBRARY")
    lib = ct.CDLL(str(path))
    lib.paf_error.argtypes = [ct.c_int]
    lib.paf_error.restype = ct.c_char_p

    def check(result, func, args):
        if result:
            raise RuntimeError(f"{func.__name__} failed ({result}): {lib.paf_error(result).decode()}")
        return result

    ptr, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
    for name, args in {
        "layout": [u32] * 4,
        "check_pair": [ct.c_int] * 3,
        "pci": [ct.c_int, ptr],
        "alloc": [ct.POINTER(ptr), ct.c_size_t, ptr],
        "open": [ct.POINTER(ptr), ptr],
        "close": [ptr],
        "free": [ptr],
        "launch": [ptr] * 7 + [u32, ptr],
        "submit": [ptr, u32, u64, u64, u32, u32, u32, ptr, ptr, ptr, ptr],
        "finish": [ptr, u32, u64, u64, u32, ptr, ptr, ptr],
    }.items():
        fn = getattr(lib, f"paf_{name}")
        fn.argtypes, fn.restype, fn.errcheck = args, ct.c_int, check
    try:
        lib.paf_layout(3, INPUT_BYTES, OUTPUT_BYTES, WORKSPACE_BYTES)
    except RuntimeError as exc:
        raise RuntimeError("incompatible native library, rebuild libnanopaf.so for ABI v3") from exc
    lib.paf_snapshot.argtypes = [ptr, u32, ct.POINTER(u64)]
    lib.paf_snapshot.restype = ct.c_int
    lib.paf_snapshot.errcheck = check
    # Graph-specific entry points extend ABI v3. Older libraries still serve
    # eager mode, but cannot safely replay fixed slot generations.
    for name, args in {
        "graph_submit": [ptr, ptr, u32, u32, u32, ptr, ptr, ptr, ptr],
        "graph_finish": [ptr, ptr, u32, u32, ptr, ptr, ptr],
    }.items():
        fn = getattr(lib, f"paf_{name}", None)
        if fn is not None:
            fn.argtypes, fn.restype, fn.errcheck = args, ct.c_int, check
    return lib


def f_kernel(capability):
    """Resolve the F kernel using the same dispatch as the native launch."""
    select = getattr(library(), "paf_f_kernel", None)
    if select is None:  # A pre-Hopper ABI v3 library has only WMMA.
        if os.getenv("NANOPAF_F_KERNEL", "auto") in ("auto", "wmma"):
            return "wmma"
        raise RuntimeError("rebuild libnanopaf.so to select NANOPAF_F_KERNEL")
    select.argtypes, select.restype = [ct.c_int, ct.c_int], ct.c_int
    kernel = select(*capability)
    if kernel == -2:
        raise RuntimeError("NANOPAF_F_KERNEL=hopper needs an SM90 F GPU and -DNANOPAF_HOPPER=ON")
    if kernel not in (0, 1):
        raise ValueError("NANOPAF_F_KERNEL must be auto, wmma or hopper")
    return ("wmma", "hopper")[kernel]


def require_graph_support():
    lib = library()
    if not all(hasattr(lib, name) for name in ("paf_graph_submit", "paf_graph_finish")):
        raise RuntimeError("rebuild libnanopaf.so for CUDA graph support")


def _view(ptr, device, shape):
    # An imported pointer must be used on the *importing* device. A cross-device
    # Tensor.to() would allocate another pool. Never resize or outlive this view.
    make_storage = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if make_storage is None:
        raise RuntimeError("PyTorch does not expose _construct_storage_from_data_pointer")
    storage = make_storage(ptr, device, math.prod(shape) * 2)
    tensor = torch.empty(0, dtype=torch.bfloat16, device=device).set_(storage, 0, shape)
    if tensor.data_ptr() != ptr:
        raise RuntimeError("KV view does not alias its allocation")
    return tensor


class IPCBuffer:
    def __init__(self, nbytes, handle=None):
        self.nbytes, self.owner = nbytes, handle is None
        self.device = torch.device("cuda", torch.cuda.current_device())
        address = ct.c_void_p()
        if self.owner:
            buf = ct.create_string_buffer(64)
            library().paf_alloc(ct.byref(address), nbytes, buf)
            self.handle = buf.raw
        else:
            if len(handle) != 64:
                raise ValueError("invalid CUDA IPC handle")
            library().paf_open(ct.byref(address), ct.create_string_buffer(handle, 64))
        self.ptr = address.value

    def kv_view(self, shape):
        if math.prod(shape) * 2 != self.nbytes:
            raise ValueError("KV shape must match the exported region")
        return _view(self.ptr, self.device, shape)

    def close(self):
        if self.ptr:
            release = library().paf_free if self.owner else library().paf_close
            release(self.ptr)
            self.ptr = None
