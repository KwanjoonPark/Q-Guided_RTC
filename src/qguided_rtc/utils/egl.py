"""EGL-device <-> CUDA-device mapping for headless MuJoCo/robosuite rendering.

robosuite renders on the EGL device ``MUJOCO_EGL_DEVICE_ID`` (else it uses ``CUDA_VISIBLE_DEVICES`` as an *EGL*
index), and asserts at import time that ``MUJOCO_EGL_DEVICE_ID`` occurs in ``CUDA_VISIBLE_DEVICES``
(robosuite/utils/binding_utils.py:31-35). EGL and CUDA enumerate GPUs in opposite orders on our DGX Station
(EGL k == CUDA 3-k), so co-locating rendering with compute on physical GPU i needs

    CUDA_VISIBLE_DEVICES="i,e"  MUJOCO_EGL_DEVICE_ID=e        (e = EGL index of GPU i; just "i" if e == i)

The policy uses ``cuda`` = cuda:0 = physical GPU i; the extra visible id only satisfies robosuite's check and is
never used by torch (verify with nvidia-smi).

CLI:  python -m qguided_rtc.utils.egl                      # print the mapping
      python -m qguided_rtc.utils.egl --env-for-gpu 1      # print shell exports for physical GPU 1
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys

EGL_CUDA_DEVICE_NV = 0x323A
EGL_DRM_DEVICE_FILE_EXT = 0x3233


def egl_devices() -> list[dict]:
    """[{egl_index, cuda_device (physical, PCI order) or None, drm}] for every EGL device.

    EGL indices do not depend on CUDA_VISIBLE_DEVICES, but EGL_CUDA_DEVICE_NV reports the *logical* CUDA ordinal
    within CUDA_VISIBLE_DEVICES and nothing for hidden GPUs (verified 2026-11-27). The full physical mapping is
    therefore queried in a child process with CUDA_VISIBLE_DEVICES removed.
    """
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return _query_egl_devices()
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    code = "import json; from qguided_rtc.utils.egl import _query_egl_devices as q; print(json.dumps(q()))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def _query_egl_devices() -> list[dict]:
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from mujoco.egl import egl_ext as EGL  # same EGL binding robosuite uses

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
                    "drm": drm.decode() if drm else None})  # fmt: skip
    return out


def egl_index_for_gpu(gpu: int, devices: list[dict] | None = None) -> int:
    match = [d["egl_index"] for d in (devices or egl_devices()) if d["cuda_device"] == gpu]
    if not match:
        raise LookupError(f"no EGL device for physical CUDA device {gpu}")
    return match[0]


def colocated_env(gpu: int, devices: list[dict] | None = None) -> dict[str, str]:
    """Environment variables that put CUDA compute and EGL rendering on the same physical GPU."""
    egl = egl_index_for_gpu(gpu, devices)
    visible = str(gpu) if egl == gpu else f"{gpu},{egl}"
    return {"CUDA_VISIBLE_DEVICES": visible, "MUJOCO_EGL_DEVICE_ID": str(egl)}


def describe_current_process() -> dict:
    """Physical compute GPU and physical render GPU implied by this process's environment."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    compute = int(visible.split(",")[0]) if visible and visible.split(",")[0].isdigit() else None
    egl_id = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if egl_id is None and visible:  # robosuite falls back to CUDA_VISIBLE_DEVICES (first entry) as EGL index
        egl_id = visible.split(",")[0]
    try:
        devices = egl_devices()
        render = next((d["cuda_device"] for d in devices if str(d["egl_index"]) == str(egl_id)), None)
    except Exception as exc:  # noqa: BLE001 - provenance only
        return {"compute_physical_gpu": compute, "egl_device_index": egl_id, "render_physical_gpu": None,
                "error": repr(exc)}  # fmt: skip
    return {"compute_physical_gpu": compute, "egl_device_index": int(egl_id) if egl_id is not None else None,
            "render_physical_gpu": render, "colocated": compute is not None and compute == render}  # fmt: skip


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--env-for-gpu", type=int, metavar="GPU", help="print exports for physical CUDA device GPU")
    args = cli.parse_args()
    devices = egl_devices()
    if args.env_for_gpu is None:
        for d in devices:
            print(f"EGL {d['egl_index']}: cuda={d['cuda_device']} drm={d['drm']}")
        return
    try:
        env = colocated_env(args.env_for_gpu, devices)
    except LookupError as exc:
        sys.exit(str(exc))
    print(" ".join(f"export {k}={v};" for k, v in env.items()))


if __name__ == "__main__":
    main()
