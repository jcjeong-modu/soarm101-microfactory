"""작업대: 명령을 받아 물리를 진행하고 네 카메라 영상과 몸 감각을 돌려줍니다."""

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .kit import TAPE

__all__ = ["VIEWS", "VIEW_TITLES", "FULL", "HZ", "SUBSTEPS", "Station", "mosaic", "caption", "grid", "shrink"]

VIEWS = ("overview", "inspection", "left_wrist_cam", "right_wrist_cam")
VIEW_TITLES = ("Front", "Top", "Left wrist", "Right wrist")
FULL = mujoco.mjtState.mjSTATE_INTEGRATION
HZ, SUBSTEPS = 20, 25  # 명령 20 Hz, 명령 하나에 2 ms 물리 스텝 25번


class Station:
    """작업대 하나. 명령을 받아 물리를 진행하고 네 카메라 영상을 돌려줍니다."""

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.qadr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.vadr = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        lo, hi = model.actuator_ctrlrange.T
        self.mid, self.half = (lo + hi) / 2, (hi - lo) / 2
        self.source = model.body("source_0")
        self.nominal = self.source.pos[:2].copy()
        self.tube = model.body("tube_0").id
        self.judge = None
        self.starts = {}   # (시연 번호, 출발점) → 그 순간의 저장본. 같은 출발점을 다시 쓸 때 시간을 아낍니다.
        # 정책이 보는 160×120 카메라. 그림자·반사·보조 표시는 끕니다.
        self.optical = mujoco.MjData(model)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        quality = model.vis.quality
        samples, quality.offsamples = quality.offsamples, 0
        self.sensor = mujoco.Renderer(model, height=120, width=160, max_geom=1024)
        quality.offsamples = samples
        self.wide = mujoco.Renderer(model, height=480, width=640, max_geom=1024)
        self.cams = [model.camera(name).id for name in VIEWS]

    # ---------- 물리 ----------
    def reset(self, episode):
        """시연 episode의 처음 상태로 되돌립니다. 공급대 위치가 시연마다 조금씩 다릅니다."""
        self.source.pos[:2] = self.nominal + TAPE[f"xy{episode}"] * 0.001
        start = TAPE[f"start{episode}"]
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, start, FULL)
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, start, FULL)
        self.sent = self.d.ctrl.copy()          # 직전에 보낸 12축 목표(rad)
        self.before = self.q.copy()             # 속도 계산용 직전 관절각
        if self.judge:
            self.judge.reset()

    def save(self):
        """지금 순간을 통째로 저장합니다. load로 되돌리면 같은 순간에서 다시 시작할 수 있습니다."""
        state = np.empty(mujoco.mj_stateSize(self.m, FULL))
        mujoco.mj_getState(self.m, self.d, state, FULL)
        return {
            "source": self.source.pos[:2].copy(), "state": state, "sent": self.sent.copy(),
            "before": self.before.copy(), "judge": self.judge.save() if self.judge else None,
        }

    def load(self, saved):
        self.source.pos[:2] = saved["source"]
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, saved["state"], FULL)
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_setState(self.m, self.d, saved["state"], FULL)
        self.sent, self.before = saved["sent"].copy(), saved["before"].copy()
        if self.judge:
            self.judge.load(saved["judge"])

    @property
    def q(self):
        return self.d.qpos[self.qadr].copy()

    def step_raw(self, u):
        """시연에 기록된 형식의 명령: 각 모터의 가동 범위를 -1~1로 나타낸 값 12개."""
        target = self.mid + self.half * np.clip(u, -1.0, 1.0)
        old = self.d.ctrl.copy()
        delta = (target - old) / SUBSTEPS
        for j in range(1, SUBSTEPS + 1):    # 50 ms 동안 직전 목표에서 새 목표까지 고르게 옮깁니다.
            self.d.ctrl[:] = old + j * delta
            mujoco.mj_step(self.m, self.d)
            if self.judge:
                self.judge.step()
        self.sent = target

    def step(self, target):
        """12축 목표 각도(rad)를 보냅니다."""
        target = np.asarray(target, dtype=np.float64)
        assert target.shape == (12,) and np.isfinite(target).all()
        self.step_raw((target - self.mid) / self.half)
        self.sent = target.copy()

    def demo_commands(self, episode):
        return TAPE[f"u{episode}"]

    def demo_targets(self, episode):
        """시연 명령을 목표 각도(rad)로 바꾼 값."""
        return self.mid + self.half * np.clip(TAPE[f"u{episode}"], -1.0, 1.0)

    # ---------- 센서 ----------
    def _refresh(self):
        mujoco.mj_copyData(self.optical, self.m, self.d)
        mujoco.mj_kinematics(self.m, self.optical)
        mujoco.mj_comPos(self.m, self.optical)
        mujoco.mj_camlight(self.m, self.optical)

    def render(self):
        """네 카메라 RGB, 모양 (4, 120, 160, 3)."""
        self._refresh()
        frames = []
        for cam in self.cams:
            self.sensor.update_scene(self.optical, camera=cam, scene_option=self.option)
            self.sensor.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            self.sensor.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            frames.append(self.sensor.render())
        return np.stack(frames)

    def proprio(self):
        """관절각 12 + 직전 목표 12 + 관절 속도 12 = 36개. 매 명령 직전에 한 번만 부릅니다."""
        q = self.q
        row = np.concatenate((q, self.sent, (q - self.before) * HZ)).astype(np.float32)
        self.before = q
        return row

    def picture(self, close=False):
        """사람이 보기 위한 그림입니다. 정책에는 주지 않습니다."""
        self._refresh()
        cam = mujoco.MjvCamera()
        if close:
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [-0.075, 0.005, 0.769], 0.339, 68, -47
        else:
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.0, 0.0, 0.873], 1.16, 93, -25
        self.wide.update_scene(self.optical, camera=cam, scene_option=self.option)
        return self.wide.render()

    def snapshot(self, view):
        """영상 기록용 한 장. "full"은 전경+네 카메라, "wide"와 "close"는 작은 한 장면."""
        if view == "full":
            return np.concatenate((self.picture(), mosaic(self.render())), axis=1)
        return self.picture(close=view == "close")[::2, ::2]


def mosaic(rgb):
    """네 카메라 영상을 2×2로 붙이고 두 배로 키웁니다."""
    grid = np.concatenate((np.concatenate(rgb[:2], 1), np.concatenate(rgb[2:], 1)), 0)
    return grid.repeat(2, 0).repeat(2, 1)


def caption(frame, text):
    """그림 위쪽에 한 줄 설명을 씁니다(영문·숫자만)."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 13], fill=(16, 36, 56))
    draw.text((4, 1), text, fill=(255, 255, 255))
    return np.asarray(image)


def grid(clips, titles, cols=4):
    """여러 영상을 바둑판으로 붙여 한 영상으로 만듭니다. 짧은 영상은 마지막 장면에서 멈춥니다."""
    length = max(len(c) for c in clips)
    blank = np.zeros_like(clips[0][0])
    frames = []
    for i in range(length):
        tiles = [caption(c[min(i, len(c) - 1)], t) for c, t in zip(clips, titles)]
        tiles += [blank] * (-len(tiles) % cols)
        frames.append(np.concatenate([np.concatenate(tiles[k : k + cols], 1) for k in range(0, len(tiles), cols)], 0))
    return frames


def shrink(rgb):
    """(…, 120, 160, 3) → (…, 3, 60, 80). 2×2 픽셀 평균."""
    x = rgb[..., ::2, ::2, :].astype(np.uint16)
    x = x + rgb[..., 1::2, ::2, :] + rgb[..., ::2, 1::2, :] + rgb[..., 1::2, 1::2, :]
    return np.moveaxis((x >> 2).astype(np.uint8), -1, -3)
