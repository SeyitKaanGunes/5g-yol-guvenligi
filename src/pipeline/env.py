"""Ortam dogrulama yardimcilari."""

from __future__ import annotations

import ctypes
import importlib
import os
import platform
import site
import subprocess
import sys
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class DependencyStatus:
    name: str
    available: bool
    version: str | None
    detail: str


def load_project_env(project_root: str | Path) -> None:
    env_path = Path(project_root) / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def _probe_module(module_name: str) -> DependencyStatus:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", None)
        return DependencyStatus(module_name, True, version, "ok")
    except Exception as exc:  # pragma: no cover - module import detail is environment specific
        return DependencyStatus(module_name, False, None, exc.__class__.__name__)


def _probe_alias(name: str, module_name: str) -> DependencyStatus:
    status = _probe_module(module_name)
    return DependencyStatus(name, status.available, status.version, status.detail)


_DLL_DIRECTORIES: list[object] = []

ONNXRUNTIME_CUDA_PROVIDER_OPTIONS: dict[str, str] = {
    "device_id": "0",
    "cudnn_conv_algo_search": "HEURISTIC",
    "cudnn_conv_use_max_workspace": "1",
    "do_copy_in_default_stream": "1",
    "use_tf32": "1",
}


def _nvidia_site_package_bin_dirs() -> list[Path]:
    bin_dirs: list[Path] = []
    for site_package_dir in site.getsitepackages():
        nvidia_root = Path(site_package_dir) / "nvidia"
        if not nvidia_root.exists():
            continue
        for relative in [
            "cuda_runtime/bin",
            "cuda_nvrtc/bin",
            "cublas/bin",
            "cudnn/bin",
            "cufft/bin",
            "curand/bin",
        ]:
            candidate = nvidia_root / relative
            if candidate.exists():
                bin_dirs.append(candidate)
    return bin_dirs


def ensure_nvidia_dll_search_path() -> list[str]:
    added_dirs: list[str] = []
    if not sys.platform.startswith("win"):
        return added_dirs
    global _DLL_DIRECTORIES
    for bin_dir in _nvidia_site_package_bin_dirs():
        bin_dir_str = str(bin_dir)
        current_path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if bin_dir_str not in current_path_entries:
            os.environ["PATH"] = bin_dir_str + os.pathsep + os.environ.get("PATH", "")
            added_dirs.append(bin_dir_str)
        try:
            _DLL_DIRECTORIES.append(os.add_dll_directory(bin_dir_str))
        except (FileNotFoundError, OSError):
            continue
    return added_dirs


def create_onnxruntime_cuda_session(model_path: str | Path):
    ensure_nvidia_dll_search_path()
    import onnxruntime as ort

    ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
    session = ort.InferenceSession(
        str(model_path),
        providers=[
            ("CUDAExecutionProvider", ONNXRUNTIME_CUDA_PROVIDER_OPTIONS),
            "CPUExecutionProvider",
        ],
    )
    return session


def probe_onnxruntime_cuda_session(model_path: str | Path | None = None) -> dict[str, object]:
    result: dict[str, object] = {
        "providers": [],
        "cuda_provider_available": False,
        "session_uses_cuda": False,
        "missing_dlls": [],
        "detail": "not_checked",
    }
    ensure_nvidia_dll_search_path()
    try:
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - environment specific
        result["detail"] = f"{exc.__class__.__name__}: {exc}"
        return result

    try:
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
    except Exception as exc:  # pragma: no cover - environment specific
        result["detail"] = f"preload_failed: {exc.__class__.__name__}: {exc}"

    providers = list(ort.get_available_providers())
    result["providers"] = providers
    result["cuda_provider_available"] = "CUDAExecutionProvider" in providers

    if sys.platform.startswith("win"):
        missing_dlls: list[str] = []
        for dll_name in ["cublasLt64_12.dll", "cudnn64_9.dll", "cudart64_12.dll", "cufft64_11.dll"]:
            try:
                ctypes.WinDLL(dll_name)
            except OSError:
                missing_dlls.append(dll_name)
        result["missing_dlls"] = missing_dlls

    if model_path is None:
        result["detail"] = "provider_check_only"
        return result

    probe_model_path = Path(model_path)
    if not probe_model_path.exists():
        result["detail"] = f"probe_model_missing: {probe_model_path}"
        return result

    try:
        session = create_onnxruntime_cuda_session(probe_model_path)
        session_providers = list(session.get_providers())
        result["session_uses_cuda"] = bool(session_providers) and session_providers[0] == "CUDAExecutionProvider"
        result["detail"] = "ok" if result["session_uses_cuda"] else f"session_providers={session_providers}"
    except Exception as exc:  # pragma: no cover - environment specific
        result["detail"] = f"session_failed: {exc.__class__.__name__}: {exc}"
    return result


def _probe_gpu() -> dict[str, str | bool]:
    result: dict[str, str | bool] = {
        "nvidia_smi_available": False,
        "cuda_available": False,
        "device_name": "",
    }
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            result["nvidia_smi_available"] = True
            result["device_name"] = completed.stdout.strip().splitlines()[0]
    except FileNotFoundError:
        return result

    try:
        torch = importlib.import_module("torch")
        result["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            result["device_name"] = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    return result


def check_environment(project_root: str | Path) -> dict[str, object]:
    root = Path(project_root)
    dependencies = [
        _probe_module("torch"),
        _probe_module("torchvision"),
        _probe_module("cv2"),
        _probe_module("ultralytics"),
        _probe_module("insightface"),
        _probe_module("lap"),
        _probe_module("onnxruntime"),
        _probe_alias("onnx_paddleocr", "onnx_ocr"),
        _probe_module("roboflow"),
        _probe_module("numpy"),
        _probe_module("pandas"),
        _probe_module("yaml"),
        _probe_module("pydantic"),
    ]
    required_dirs = {
        "configs": (root / "configs").exists(),
        "src": (root / "src").exists(),
        "scripts": (root / "scripts").exists(),
        "tests": (root / "tests").exists(),
    }
    probe_model = root / "artifacts" / "models" / "ocr" / "paddle" / "ch_PP-OCRv5_server_det.onnx"
    if not probe_model.exists():
        probe_model = root / "artifacts" / "models" / "ocr" / "paddle" / "ch_PP-OCRv5_mobile_det.onnx"
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "gpu": _probe_gpu(),
        "onnxruntime_cuda": probe_onnxruntime_cuda_session(probe_model if probe_model.exists() else None),
        "dependencies": [asdict(dependency) for dependency in dependencies],
        "required_dirs": required_dirs,
    }
