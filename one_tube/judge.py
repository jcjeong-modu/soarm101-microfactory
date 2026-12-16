"""채점기: 2 ms마다 물리 상태를 보고 다섯 단계와 실패를 판정하고 점수를 매깁니다."""

import copy

import numpy as np

__all__ = ["SLOT", "STAGES", "POINTS", "HOLD", "ERRORS", "Judge"]

SLOT = np.array([-0.035, -0.045, 0.7895])   # 꽂힌 시험관의 중심이 있어야 할 위치(m)
RACK_TOP, TABLE, HALF_TUBE, BORE = 0.791, 0.75, 0.0375, 0.012
PINCH = np.array([-0.001, 0.0, -0.095])     # 손목 기준 집게 끝의 위치(m)
STAGES = ("lift", "dual", "right", "seat", "home")
POINTS = (1, 1, 2, 3, 1)
HOLD = (26, 26, 126, 351, 50)               # 2 ms 표본 수: 50, 50, 250, 700, 100 ms
ERRORS = ("none", "panel", "camera_obstacle", "drop", "order", "dislodged", "sensor")


class Judge:
    """2 ms마다 물리 상태를 보고 다섯 단계와 실패를 판정합니다. 정책은 이 정보를 받지 못합니다."""

    def __init__(self, lab):
        self.lab = lab
        m = lab.m
        body = np.array([m.body(b).name for b in m.geom_bodyid])
        name = np.array([m.geom(i).name for i in range(m.ngeom)])
        role = np.zeros(m.ngeom, np.int32)
        arm = []
        for j, side in enumerate(("left", "right")):
            role[np.isin(body, [side + "_gripper", side + "_moving_jaw_so101_v1"])] |= 16 << j
            for k, pad in enumerate(("fixed", "moving")):   # 집게의 두 접촉면
                role[np.char.startswith(name, f"{side}_{pad}_jaw_")] |= 1 << (2 * j + k)
            arm.append(np.char.startswith(body, side + "_"))
        role[(role & 48) == 0] |= 64      # 손이 아닌 것(공급대, 작업대, 랙 …)
        role[body != "rack"] |= 256       # 랙이 아닌 것
        role[arm[0]] |= 512               # 왼팔의 일부
        role[m.geom("rack_floor_0").id] |= 128
        tube = body == "tube_0"
        self.tube_bits = np.zeros((m.ngeom, m.ngeom), np.int32)
        self.tube_bits[tube, :] |= role
        self.tube_bits[:, tube] |= role[:, None]
        g = np.zeros((m.ngeom, m.ngeom), np.int32)
        g[np.char.startswith(name, "station_panel_")] |= 1                      # 칸막이 접촉
        g[np.ix_(*arm)] |= 2                                                    # 두 팔끼리 접촉
        mount = np.isin(body, ["left_camera_mount", "right_camera_mount"])
        g[np.ix_(mount, (body == "rack") | np.isin(name, ["work_surface", "floor_plane"]))] |= 4
        g[(role & 48) != 0] |= 8                                                # 손이 무언가에 닿음
        self.global_bits = g | g.T
        self.wrists = [m.body(s + "_gripper").id for s in ("left", "right")]
        self.neutral = np.tile([0, 0, 0, 0, 0, -0.57], 2)
        self.reset()

    def reset(self):
        d = self.lab.d
        self.z0 = d.xpos[self.lab.tube, 2]      # 공급대에 놓였을 때 시험관 높이
        self.time = self.progress = self.fail = 0
        self.grip = self.lift = self.dual = self.solo = 0
        self.guide = self.dwell = self.gap = self.loss = self.home = 0
        self.reward = 0.0
        self.best = [0.0, 0.0, 0.0]             # 접근 보상용 최고 기록
        self.stamps = []                        # 각 단계를 통과한 시각(초)

    KEYS = ("z0", "time", "progress", "fail", "grip", "lift", "dual", "solo", "guide", "dwell", "gap", "loss", "home", "reward", "best", "stamps")

    def save(self):
        """지금까지의 채점 상태를 복사해 둡니다."""
        return {k: copy.deepcopy(getattr(self, k)) for k in self.KEYS}

    def load(self, saved):
        for k, v in saved.items():
            setattr(self, k, copy.deepcopy(v))

    def _near(self, index, distance):
        """가까워진 만큼만 보상. 한 번 얻은 기록을 다시 얻을 수는 없습니다."""
        x = 0.05 / (0.05 + distance)
        if x > self.best[index]:
            if self.best[index] > 0:
                self.reward += 0.5 * (x - self.best[index])
            self.best[index] = x

    def step(self):
        if self.fail:
            return
        lab, d = self.lab, self.lab.d
        self.time += 1
        stage = self.progress
        pairs = d.contact.geom[d.contact.efc_address >= 0]
        b = int(np.bitwise_or.reduce(self.tube_bits[pairs[:, 0], pairs[:, 1]], initial=0))
        flags = int(np.bitwise_or.reduce(self.global_bits[pairs[:, 0], pairs[:, 1]], initial=0))
        q, v = d.qpos[lab.qadr], d.qvel[lab.vadr]
        error = 0
        if flags & 1:
            error = 1
        if flags & 4:
            error = 2
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            error = 6
        home = not flags & 8 and (abs(q - self.neutral) <= 0.08).all() and (abs(v) <= 0.2).all()
        self.home = self.home + 1 if home else 0

        center = d.xpos[lab.tube]
        axis = d.xmat[lab.tube].reshape(3, 3)[:, 1]             # 시험관의 긴 축(마개 쪽)
        tip = center - HALF_TUBE * axis - [SLOT[0], SLOT[1], RACK_TOP]   # 구멍 입구에서 본 바닥 끝
        off = center - SLOT
        hands, pads, free = b & 48, b & 15, not b & 64
        held_left = hands == 16 and pads == 3
        right = hands == 32 and pads == 12 and not b & 512
        self.grip = self.grip + 1 if held_left else 0
        self.lift = self.lift + 1 if free and held_left and center[2] - self.z0 >= 0.030 else 0
        self.dual = self.dual + 1 if free and pads == 15 else 0
        self.solo = self.solo + 1 if free and right and not flags & 2 else 0
        if center[2] < TABLE - 0.04:
            error = 3
        if stage == 5 and self.lift >= 26:
            error = 4
        if stage < 3 or b & 528:
            self.guide = 0
        elif right:  # 오른손이 구멍 위로 세워서 가져왔는가
            self.guide = int(axis[2] >= np.cos(np.radians(20)) and tip[2] <= 0.025 and tip[0] ** 2 + tip[1] ** 2 <= BORE**2)
        inside = bool(
            b & 128 and not b & 256 and axis[2] >= np.cos(np.radians(15))
            and off[0] ** 2 + off[1] ** 2 <= 0.012**2 and abs(off[2]) <= 0.008
        )
        self.dwell = self.dwell + 1 if inside and self.guide else 0
        if stage >= 4:
            self.gap = 0 if inside else self.gap + 1
            if self.gap >= 250 or off[0] ** 2 + off[1] ** 2 > BORE**2 or abs(off[2]) > 0.025:
                error = 5
        if 0 < stage < 4:
            self.loss = self.loss + 1 if hands == 0 and not inside else 0
            if self.loss >= 50 or (center[2] < TABLE + 0.012 and not inside):
                error = 3
        if stage < 2:   # 0: 왼손이 집을 자리로, 1: 오른손이 받을 자리로
            wrist = self.wrists[stage]
            pinch = d.xpos[wrist] + d.xmat[wrist].reshape(3, 3) @ PINCH
            self._near(stage, np.linalg.norm(center + (-0.015, 0.018)[stage] * axis - pinch))
        if stage == 3:  # 시험관 끝이 구멍 입구로
            self._near(2, np.linalg.norm(tip))

        reached = (
            self.lift >= HOLD[0],
            self.dual >= HOLD[1],
            self.solo >= HOLD[2],
            self.dwell >= HOLD[3],
            self.dwell >= HOLD[3] and self.home >= HOLD[4],
            False,
        )[stage]
        if error:
            self.fail = error
            self.reward -= 3.0
        elif reached:
            self.stamps.append(self.time * 0.002)
            self.reward += POINTS[stage]
            self.progress += 1

    def report(self):
        done = ", ".join(f"{n} {t:.3f}s" for n, t in zip(STAGES, self.stamps)) or "-"
        return f"progress {self.progress}/5 · error {ERRORS[self.fail]} · reward {self.reward:+.2f} · {done}"
