"""실행 환경 준비: 화면 없는 그래픽 설정과 패키지 설치. mujoco를 불러오기 전에 실행해야 합니다."""

import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def _installed():
    """requirements.txt의 패키지가 이미 있으면 설치를 건너뜁니다."""
    for line in REQUIREMENTS.read_text().split():
        name, _, version = line.partition("==")
        module = {"pyopengl": "OpenGL"}.get(name, name)
        if module not in sys.modules and importlib.util.find_spec(module) is None:
            return False
        if version:
            from importlib.metadata import version as installed

            if installed(name) != version:
                return False
    return True


def prepare():
    gpu = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    if "MUJOCO_GL" not in os.environ:
        if gpu:
            os.environ["MUJOCO_GL"] = "egl"
            icd = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"   # Colab GPU에서 EGL을 찾게 해 줍니다.
            if not os.path.exists(icd) and os.access(os.path.dirname(icd), os.W_OK):
                with open(icd, "w") as f:
                    f.write('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}')
        else:
            # GPU가 없으면 화면 없이 CPU로 그리는 OSMesa를 씁니다. 느리지만 결과는 볼 수 있습니다.
            try:
                ctypes.CDLL("libOSMesa.so.8")
            except OSError:
                subprocess.run(["apt-get", "-qq", "update"], check=True)
                subprocess.run(["apt-get", "-qq", "install", "-y", "libosmesa6"], check=True)
            os.environ["MUJOCO_GL"] = "osmesa"
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    if not _installed():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQUIREMENTS)], check=True)
    import mujoco

    try:
        with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 32, 32):
            pass
    except Exception as error:
        raise RuntimeError(
            "화면 없는 렌더링을 시작하지 못했습니다. 런타임 유형을 L4 GPU로 바꾸고 처음부터 다시 실행하세요."
        ) from error
    print("그래픽:", os.environ["MUJOCO_GL"], "· GPU:", "있음" if gpu else "없음(CPU)", "· MuJoCo", mujoco.__version__)
    if not gpu:
        print("GPU가 없습니다. 4단계에서 N_TRAIN = 8, EPOCHS = 5로 줄여 실행하세요.")
