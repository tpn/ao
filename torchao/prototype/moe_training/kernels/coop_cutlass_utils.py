# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime and toolchain availability guards for ``cuda.coop.cutlass`` kernels.

``cuda-coop-cutlass`` LTO-inlines CUB block and warp collectives into CuTe DSL
kernels and requires:
  * ``nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5``
  * ``cuda-coop-cutlass``
  * ``cuda-python`` and ``apache-tvm-ffi``
  * CUDA 13.1-13.4 NVRTC + nvJitLink 13.x matching the resolved CUDA headers
  * An NVIDIA CUDA GPU with compute capability >= 8.0

All checks in this module are lazy so importing ``torchao`` never imports
``cutlass`` or initializes a CUDA context.
"""

import functools
import importlib.metadata
import importlib.util
import os
from typing import Optional

import torch
from packaging.version import InvalidVersion, Version

from torchao.utils import _lazy_device_check, is_ROCM

_COOP_CUTLASS_RUNTIME_PACKAGES = {
    "cuda.bindings.driver": "cuda-python",
    "cuda.coop.cutlass": "cuda-coop-cutlass",
    "cutlass": "nvidia-cutlass-dsl",
    "cutlass.cute": "nvidia-cutlass-dsl",
    "tvm_ffi": "apache-tvm-ffi",
}

_MIN_CUTLASS_DSL_VERSION = Version("4.9.0.dev1")
_MAX_CUTLASS_DSL_MAJOR = Version("5.0.0")
_MIN_NVRTC_VERSION = (13, 1)
_MAX_NVRTC_VERSION = (13, 4)

COOP_CUTLASS_REQUIREMENTS = (
    "an NVIDIA GPU (SM80+), CUDA 13.1-13.4 NVRTC/nvJitLink, "
    "nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5, cuda-coop-cutlass, "
    "cuda-python, and apache-tvm-ffi"
)


def _missing_coop_cutlass_runtime_packages() -> list[str]:
    """Return missing Python packages required by ``cuda.coop.cutlass`` kernels."""
    missing: list[str] = []
    for module_name, package_name in _COOP_CUTLASS_RUNTIME_PACKAGES.items():
        try:
            spec = importlib.util.find_spec(module_name)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec is None and package_name not in missing:
            missing.append(package_name)
    return missing


def _cutlass_dsl_version_issue() -> str:
    """Validate ``nvidia-cutlass-dsl>=4.9.0.dev1,<5`` without importing ``cutlass``."""
    try:
        raw_version = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        return "missing package: nvidia-cutlass-dsl"
    try:
        parsed = Version(raw_version)
    except InvalidVersion:
        return f"unparseable nvidia-cutlass-dsl version {raw_version!r}"
    if parsed < _MIN_CUTLASS_DSL_VERSION or parsed >= _MAX_CUTLASS_DSL_MAJOR:
        return f"requires nvidia-cutlass-dsl>=4.9.0.dev1,<5, found {raw_version}"
    return ""


@functools.cache
def _coop_cutlass_toolchain_issue() -> str:
    """Validate CUTLASS DSL capabilities and CUDA 13.1-13.4 NVRTC/nvJitLink."""
    missing = _missing_coop_cutlass_runtime_packages()
    if missing:
        return "missing packages: " + ", ".join(sorted(missing))

    version_issue = _cutlass_dsl_version_issue()
    if version_issue:
        return version_issue

    try:
        import cuda.coop.cutlass as coop  # noqa: F401
    except Exception as exc:
        return f"cuda.coop.cutlass runtime validation failed: {exc}"

    # Validate NVRTC (13.1-13.4) and nvJitLink (13.x) toolchain compatibility
    # without initializing a CUDA device context.
    try:
        from cuda.coop.cutlass._compiler._nvrtc import resolve_compile_context

        ctx = resolve_compile_context(())
        nvrtc_ver = tuple(ctx.nvrtc_version)
        if not (_MIN_NVRTC_VERSION <= nvrtc_ver <= _MAX_NVRTC_VERSION):
            return f"requires CUDA 13.1-13.4 NVRTC, found {nvrtc_ver[0]}.{nvrtc_ver[1]}"
    except ImportError:
        try:
            from cuda.bindings import nvrtc

            err, major, minor = nvrtc.nvrtcVersion()
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                return f"nvrtcVersion() returned error {err}"
            if not (_MIN_NVRTC_VERSION <= (major, minor) <= _MAX_NVRTC_VERSION):
                return f"requires CUDA 13.1-13.4 NVRTC, found {major}.{minor}"
        except Exception as exc:
            return f"NVRTC version check failed: {exc}"
    except Exception as exc:
        return f"CUDA 13 NVRTC/nvJitLink toolchain check failed: {exc}"

    return ""


@functools.cache
def _get_nvrtc_supported_archs() -> tuple[int, ...]:
    """Return sorted integer SM targets supported by the preloaded CUDA 13 NVRTC."""
    if _coop_cutlass_toolchain_issue() != "":
        return ()
    try:
        from cuda.bindings import nvrtc

        err, archs = nvrtc.nvrtcGetSupportedArchs()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS or not archs:
            return ()
        return tuple(sorted(int(a) for a in archs))
    except Exception:
        return ()


def resolve_coop_target_arch(
    device_index: Optional[int] = None,
    *,
    require_tcgen05: bool = False,
) -> Optional[str]:
    """Resolve the ``--gpu-arch`` target string for CuTe DSL + ``cuda.coop.cutlass``.

    Handles:
      * Explicit ``CUTE_DSL_ARCH`` environment overrides.
      * Native architecture-accelerated targets (e.g. ``sm_100a``, ``sm_103a``,
        ``sm_120a``, ``sm_121a``) when supported directly by the loaded NVRTC.
      * Same-major family-compatible targets (e.g. ``sm_103f`` on Vera Rubin
        ``SM 10.7`` when running with CUDA 13.2 NVRTC before ``sm_107`` was added
        to ``nvrtcGetSupportedArchs()``), enabling both SIMT ``coop`` collectives
        and ``tcgen05`` UMMA + ``TMEM`` kernels to compile and run out of the box.
    """
    if not torch.cuda.is_available() or is_ROCM():
        return None
    major, minor = torch.cuda.get_device_capability(device_index)
    if (major, minor) < (8, 0):
        return None
    if require_tcgen05 and major not in (10, 11):
        return None
    if _coop_cutlass_toolchain_issue() != "":
        return None

    env_arch = os.environ.get("CUTE_DSL_ARCH", "").strip()
    if env_arch:
        if require_tcgen05 and not env_arch.endswith(("a", "f")):
            return None
        return env_arch

    target_num = major * 10 + minor
    supported = _get_nvrtc_supported_archs()
    if not supported or target_num in supported:
        if require_tcgen05 or major >= 9:
            return f"sm_{target_num}a"
        return f"sm_{target_num}"

    # Newer minor revision within a family-capable major architecture (e.g. SM 10.7
    # Rubin on CUDA 13.2 NVRTC): select the highest supported same-major family target.
    if major >= 10:
        same_major = [a for a in supported if (a // 10 == major) and (a < target_num)]
        if same_major:
            return f"sm_{max(same_major)}f"

    if not require_tcgen05:
        older = [a for a in supported if a < target_num]
        if older:
            return f"sm_{max(older)}"

    return None


def _probe_coop_cutlass_kernels_available() -> bool:
    if not torch.cuda.is_available() or is_ROCM():
        return False
    if torch.cuda.get_device_capability() < (8, 0):
        return False
    if _coop_cutlass_toolchain_issue() != "":
        return False
    return resolve_coop_target_arch() is not None


coop_cutlass_kernels_available = _lazy_device_check(
    _probe_coop_cutlass_kernels_available
)


def coop_cutlass_unavailable_reason() -> str:
    """Return a diagnostic string describing why ``cuda.coop.cutlass`` cannot run,
    or ``""`` when all hardware, CUDA 13 toolchain, and package requirements are met.
    """
    reasons: list[str] = []
    if not torch.cuda.is_available():
        reasons.append("no CUDA device")
    elif is_ROCM():
        reasons.append("ROCm is not supported by cuda.coop.cutlass")
    elif torch.cuda.get_device_capability() < (8, 0):
        cap = torch.cuda.get_device_capability()
        reasons.append(f"requires SM80+, found SM{cap[0]}{cap[1]}")

    toolchain_issue = _coop_cutlass_toolchain_issue()
    if toolchain_issue:
        reasons.append(toolchain_issue)
    elif (
        torch.cuda.is_available()
        and not is_ROCM()
        and resolve_coop_target_arch() is None
    ):
        cap = torch.cuda.get_device_capability()
        reasons.append(
            f"loaded NVRTC does not support SM{cap[0]}{cap[1]} (supported: {_get_nvrtc_supported_archs()})"
        )
    return "; ".join(reasons)


def raise_if_coop_cutlass_unavailable(op_name: str) -> None:
    """Raise ``NotImplementedError`` if ``cuda.coop.cutlass`` kernels cannot run."""
    if not coop_cutlass_kernels_available():
        raise NotImplementedError(
            f"{op_name} requires {COOP_CUTLASS_REQUIREMENTS} "
            f"({coop_cutlass_unavailable_reason()})."
        )


def coop_tcgen05_tmem_kernels_available(device_index: Optional[int] = None) -> bool:
    """True iff ``tcgen05`` UMMA + ``TMEM`` + ``cuda.coop.cutlass`` fusion kernels can run."""
    if not coop_cutlass_kernels_available():
        return False
    return resolve_coop_target_arch(device_index, require_tcgen05=True) is not None


def coop_tcgen05_tmem_unavailable_reason(device_index: Optional[int] = None) -> str:
    """Return a diagnostic string describing why ``tcgen05`` + ``TMEM`` + ``coop`` cannot run."""
    base_reason = coop_cutlass_unavailable_reason()
    if base_reason:
        return base_reason
    major, minor = torch.cuda.get_device_capability(device_index)
    if major not in (10, 11):
        return (
            f"requires a datacenter Blackwell/Rubin (SM 10.x) GPU with tcgen05 TMEM, "
            f"found SM{major}{minor}"
        )
    if resolve_coop_target_arch(device_index, require_tcgen05=True) is None:
        return (
            f"loaded NVRTC/CUTE_DSL_ARCH cannot target tcgen05 on SM{major}{minor} "
            f"(supported: {_get_nvrtc_supported_archs()})"
        )
    return ""


def raise_if_coop_tcgen05_tmem_unavailable(
    op_name: str, device_index: Optional[int] = None
) -> None:
    """Raise ``NotImplementedError`` if ``tcgen05`` + ``TMEM`` + ``coop`` cannot run."""
    if not coop_tcgen05_tmem_kernels_available(device_index):
        raise NotImplementedError(
            f"{op_name} requires a datacenter Blackwell/Rubin (SM 10.x) GPU with tcgen05 TMEM "
            f"and {COOP_CUTLASS_REQUIREMENTS} "
            f"({coop_tcgen05_tmem_unavailable_reason(device_index)})."
        )
