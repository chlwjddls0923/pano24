"""The few CUDA driver and NVRTC calls this project needs, through ctypes on the system libraries
(libcuda.so.1, libnvrtc.so.*).  Used when the cuda-python package is not installed.
The driver functions return what cuda-python returns: a tuple (error code, value)."""
import ctypes
import glob
import os
import sys
from ctypes import POINTER, byref, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p

_L = None


class CUdevice_attribute:
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def _lib():
    global _L
    if _L is None:
        L = ctypes.CDLL("libcuda.so.1")
        sig = {
            "cuInit": [c_uint], "cuDeviceGet": [POINTER(c_int), c_int], "cuDevicePrimaryCtxRetain": [POINTER(c_void_p), c_int],
            "cuCtxSetCurrent": [c_void_p], "cuDeviceGetAttribute": [POINTER(c_int), c_int, c_int],
            "cuModuleLoadData": [POINTER(c_void_p), c_char_p], "cuModuleGetFunction": [POINTER(c_void_p), c_void_p, c_char_p],
            "cuStreamCreate": [POINTER(c_void_p), c_uint], "cuStreamSynchronize": [c_void_p],
            "cuMemAlloc_v2": [POINTER(c_uint64), c_size_t], "cuMemFree_v2": [c_uint64],
            "cuMemcpyHtoD_v2": [c_uint64, c_void_p, c_size_t], "cuMemcpyDtoH_v2": [c_void_p, c_uint64, c_size_t],
            "cuMemcpyDtoHAsync_v2": [c_void_p, c_uint64, c_size_t, c_void_p],
            "cuLaunchKernel": [c_void_p] + [c_uint] * 7 + [c_void_p, c_void_p, c_void_p],
        }
        for name, args in sig.items():
            f = getattr(L, name); f.argtypes = args; f.restype = c_int
        _L = L
    return _L


def cuInit(flags):
    return (_lib().cuInit(flags),)


def cuDeviceGet(ordinal):
    d = c_int()
    return (_lib().cuDeviceGet(byref(d), ordinal), d.value)


def cuDevicePrimaryCtxRetain(dev):
    c = c_void_p()
    return (_lib().cuDevicePrimaryCtxRetain(byref(c), int(dev)), c.value)


def cuDevicePrimaryCtxRelease(dev):
    L = _lib()
    f = getattr(L, "cuDevicePrimaryCtxRelease_v2", None) or L.cuDevicePrimaryCtxRelease
    f.argtypes = [c_int]; f.restype = c_int
    return (f(int(dev)),)


def cuCtxSetCurrent(ctx):
    return (_lib().cuCtxSetCurrent(ctx),)


def cuDeviceGetAttribute(attr, dev):
    v = c_int()
    return (_lib().cuDeviceGetAttribute(byref(v), int(attr), int(dev)), v.value)


def cuModuleLoadData(image):
    m = c_void_p()
    return (_lib().cuModuleLoadData(byref(m), image), m.value)


def cuModuleGetFunction(mod, name):
    f = c_void_p()
    return (_lib().cuModuleGetFunction(byref(f), mod, name), f.value)


def cuStreamCreate(flags):
    s = c_void_p()
    return (_lib().cuStreamCreate(byref(s), flags), s.value)


def cuStreamSynchronize(stream):
    return (_lib().cuStreamSynchronize(stream),)


def cuMemAlloc(nbytes):
    p = c_uint64()
    return (_lib().cuMemAlloc_v2(byref(p), nbytes), p.value)


def cuMemFree(dptr):
    return (_lib().cuMemFree_v2(int(dptr)),)


def cuMemcpyHtoD(dst, src, nbytes):
    return (_lib().cuMemcpyHtoD_v2(int(dst), src, nbytes),)


def cuMemcpyDtoH(dst, src, nbytes):
    return (_lib().cuMemcpyDtoH_v2(dst, int(src), nbytes),)


def cuMemcpyDtoHAsync(dst, src, nbytes, stream):
    return (_lib().cuMemcpyDtoHAsync_v2(dst, int(src), nbytes, stream),)


def cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, stream, params, extra):
    return (_lib().cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared, stream, params, extra or None),)


def _nvrtc():
    names = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
    for pat in ["/usr/local/cuda*/lib64/libnvrtc.so*", "/usr/local/cuda*/targets/*/lib/libnvrtc.so*"] + \
               [os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*") for p in sys.path if p]:
        names += sorted(glob.glob(pat), reverse=True)
    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError:
            pass
    raise OSError("libnvrtc not found")


def compile_cubin(src, name, options):
    """CUDA source (bytes) -> cubin (bytes).  Raises RuntimeError with the compiler log on errors."""
    L = _nvrtc()
    L.nvrtcCreateProgram.argtypes = [POINTER(c_void_p), c_char_p, c_char_p, c_int, c_void_p, c_void_p]
    L.nvrtcCompileProgram.argtypes = [c_void_p, c_int, POINTER(c_char_p)]
    for fn in ("nvrtcGetProgramLogSize", "nvrtcGetCUBINSize"):
        getattr(L, fn).argtypes = [c_void_p, POINTER(c_size_t)]
    for fn in ("nvrtcGetProgramLog", "nvrtcGetCUBIN"):
        getattr(L, fn).argtypes = [c_void_p, c_char_p]
    prog = c_void_p()
    if L.nvrtcCreateProgram(byref(prog), src, name, 0, None, None) != 0:
        raise RuntimeError("nvrtcCreateProgram failed")
    opts = (c_char_p * len(options))(*options)
    n = c_size_t()
    if L.nvrtcCompileProgram(prog, len(options), opts) != 0:
        L.nvrtcGetProgramLogSize(prog, byref(n))
        log = ctypes.create_string_buffer(n.value + 1)
        L.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode(errors="replace"))
    if L.nvrtcGetCUBINSize(prog, byref(n)) != 0 or n.value == 0:
        raise RuntimeError("nvrtcGetCUBINSize failed")
    buf = ctypes.create_string_buffer(n.value)
    if L.nvrtcGetCUBIN(prog, buf) != 0:
        raise RuntimeError("nvrtcGetCUBIN failed")
    return buf.raw
