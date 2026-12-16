"""수업 자료 읽기: 작업대 모델, 시연 50편의 시작 상태와 명령, 학습 기록."""

import hashlib
import json
import lzma
import shutil
from pathlib import Path

import mujoco
import numpy as np
import torch

__all__ = ["ASSETS", "INFO", "model", "TAPE", "TRAIN", "VAL", "DEVICE"]

ASSETS = Path(__file__).resolve().parent.parent / "assets"
INFO = json.loads((ASSETS / "lesson.json").read_text())
assert mujoco.__version__ == INFO["mujoco"], "station.mjb는 같은 MuJoCo 버전에서만 열립니다."

scene = ASSETS / "station.mjb"
if not scene.is_file():   # 저장소에는 압축해 두었습니다(127 MB → 21 MB). 처음 한 번만 풉니다.
    with lzma.open(ASSETS / "station.mjb.xz") as packed, open(ASSETS / "station.part", "wb") as out:
        shutil.copyfileobj(packed, out)
    (ASSETS / "station.part").rename(scene)
for name, digest in json.loads((ASSETS / "checksums.json").read_text()).items():
    with (ASSETS / name).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, f"{name} 파일이 손상됐습니다. 저장소를 다시 받으세요."

model = mujoco.MjModel.from_binary_path(str(scene))
with np.load(ASSETS / "replay.npz") as f:
    TAPE = {k: f[k] for k in f.files}
TRAIN, VAL = INFO["train"], INFO["val"]   # 학습용 40편, 검증용 10편의 시연 번호
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
