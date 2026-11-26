"""Print the EGL-device <-> CUDA-device mapping used by MuJoCo/robosuite headless rendering.

robosuite picks the EGL device from MUJOCO_EGL_DEVICE_ID, else uses CUDA_VISIBLE_DEVICES as an *EGL* index.
EGL and CUDA enumerate GPUs in different orders on some machines (on our DGX Station EGL k == CUDA 3-k), so
rendering can silently land on another GPU. To co-locate rendering with compute on CUDA device i:
    export MUJOCO_EGL_DEVICE_ID=$(python scripts/setup/egl_devices.py --egl-index-for-cuda i)
"""

import argparse
import ctypes
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from mujoco.egl import egl_ext as EGL  # noqa: E402  (same EGL binding robosuite uses)

EGL_CUDA_DEVICE_NV = 0x323A
EGL_DRM_DEVICE_FILE_EXT = 0x3233


def egl_devices() -> list[dict]:
    lib = ctypes.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.restype = ctypes.c_void_p
    lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    attrib = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))(
        lib.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    )
    string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        lib.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    )
    out = []
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
        handle = ctypes.cast(device, ctypes.c_void_p)
        cuda = ctypes.c_ssize_t(-1)
        has_cuda = bool(attrib(handle, EGL_CUDA_DEVICE_NV, ctypes.byref(cuda)))
        drm = string(handle, EGL_DRM_DEVICE_FILE_EXT)
        out.append({"egl_index": index, "cuda_device": cuda.value if has_cuda else None,
                    "drm": drm.decode() if drm else None})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--egl-index-for-cuda", type=int, metavar="CUDA_INDEX",
                        help="print only the EGL index of this physical CUDA device (PCI bus order)")
    args = parser.parse_args()
    devices = egl_devices()
    if args.egl_index_for_cuda is None:
        for d in devices:
            print(f"EGL {d['egl_index']}: cuda={d['cuda_device']} drm={d['drm']}")
        return
    match = [d["egl_index"] for d in devices if d["cuda_device"] == args.egl_index_for_cuda]
    if not match:
        sys.exit(f"no EGL device for CUDA device {args.egl_index_for_cuda}")
    print(match[0])


if __name__ == "__main__":
    main()
