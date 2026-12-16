"""실시간 3D 뷰어: 정책을 별도 스레드에서 계속 실행하며 브라우저에 보여 줍니다."""

import copy
import threading
import time as clock

import mujoco
import numpy as np

from .judge import ERRORS, STAGES, Judge
from .kit import ASSETS, DEVICE, TAPE, VAL
from .policy import KINDS, Actor, drive
from .station import FULL, HZ, Station, mosaic

__all__ = ["LiveViewer", "show_viewer"]


class LiveViewer:
    """정책을 별도 스레드에서 계속 실행하며 3D로 보여 줍니다. 학습 계산에는 영향을 주지 않습니다."""

    def __init__(self, policies, port=8081):
        import viser
        from mjviser import ViserMujocoScene

        self.policies = policies                     # 이름 → Actor. 학습 중인 신경망도 넣을 수 있습니다.
        self.model = mujoco.MjModel.from_binary_path(str(ASSETS / "station.mjb"))   # 뷰어 전용 복사본
        self.note = ""                               # 학습 셀이 진행 상황을 적어 줍니다.
        self.error = None
        self.stop = threading.Event()
        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        self.scene = ViserMujocoScene(self.server, self.model, num_envs=1)
        preview = mujoco.MjData(self.model)
        mujoco.mj_setState(self.model, preview, TAPE[f"start{VAL[0]}"], FULL)
        mujoco.mj_forward(self.model, preview)
        self.scene.update_from_mjdata(preview)
        self.server.scene.set_up_direction("+z")
        self.scene.camera_tracking_enabled = False
        self.scene.create_visualization_gui(camera_distance=1.2, camera_azimuth=93, camera_elevation=25)
        gui = self.server.gui
        with gui.add_folder("정책 실행"):
            self.choice = gui.add_dropdown("보여 줄 정책", tuple(policies), initial_value=next(iter(policies)))
            self.start = gui.add_dropdown("출발점", KINDS, initial_value="ready")
            self.pause = gui.add_checkbox("일시정지", initial_value=False)
            self.status = gui.add_markdown("준비 중")
            self.result = gui.add_markdown("끝난 시도 없음")
        with gui.add_folder("정책이 보는 네 카메라"):
            self.image = gui.add_image(np.zeros((240, 320, 3), np.uint8), format="jpeg")
        self.thread = threading.Thread(target=self._guard, name="one-tube-viewer", daemon=True)
        self.thread.start()

    def _guard(self):
        try:
            self._loop()
        except Exception as error:   # 뷰어가 멈춰도 학습은 계속됩니다.
            self.error = error
            self.status.content = f"뷰어가 멈췄습니다: `{error!r}`"

    def _loop(self):
        station = Station(self.model)                # 카메라는 이 스레드 안에서 만들어야 합니다.
        station.judge = Judge(station)
        actor = Actor().to(DEVICE).eval()
        count = 0
        while not self.stop.is_set():
            name, kind = self.choice.value, self.start.value
            actor.load_state_dict(copy.deepcopy(self.policies[name].state_dict()))   # 한 번의 시도 동안은 고정
            note = self.note
            episode = VAL[count % len(VAL)]
            count += 1
            for step in drive(station, actor, episode, KINDS.index(kind), ticks=240):
                began = clock.monotonic()
                self.scene.update_from_mjdata(station.d)
                if step["t"] % 2 == 0:
                    self.image.image = mosaic(station.render())[::2, ::2]
                judge = station.judge
                done = ", ".join(STAGES[: judge.progress]) or "-"
                self.status.content = (
                    f"**{name}** · 출발점 `{kind}` · 시연 {episode}번 위치\n\n{note}\n\n"
                    f"{step['t'] / HZ:4.1f}초 · 통과한 단계: {done} · 점수 {step['score']:+.2f}"
                )
                while self.pause.value and not self.stop.is_set():
                    clock.sleep(0.1)
                if self.stop.is_set() or (self.choice.value, self.start.value) != (name, kind):
                    break
                clock.sleep(max(0.0, 1 / HZ - (clock.monotonic() - began)))
            else:
                judge = station.judge
                self.result.content = (
                    f"직전 시도: **{name}**, `{kind}`에서 출발 → 단계 {step['first']} → {judge.progress}, "
                    f"끝난 이유 `{ERRORS[judge.fail]}`"
                )
                self.stop.wait(1.5)

    def watch(self, name, start="ready"):
        """보여 줄 정책과 출발점을 바꿉니다. 화면 오른쪽 패널에서 직접 골라도 됩니다."""
        self.choice.value, self.start.value = name, start

    def show(self, height=650):
        """이미 떠 있는 뷰어를 지금 셀 아래에 한 번 더 보여 줍니다. 같은 화면이 두 곳에 보이는 것입니다."""
        port = self.server.get_port()
        try:
            from google.colab import output

            output.serve_kernel_port_as_iframe(port, path="/", width="100%", height=str(height), cache_in_notebook=False)
        except ImportError:
            print(f"브라우저에서 http://localhost:{port} 을 여세요.")

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.server.stop()


def show_viewer(policies, previous=None, height=650):
    """뷰어를 띄워 노트북 셀 안에 보여 줍니다. 띄우지 못하면 None을 돌려주고 수업은 계속할 수 있습니다."""
    if previous is not None:
        previous.close()
    try:
        viewer = LiveViewer(policies)
    except Exception as error:
        print("3D 뷰어를 띄우지 못했습니다. 아래 학습 셀의 그림과 영상만으로도 진행할 수 있습니다.\n", repr(error))
        return None
    viewer.show(height)
    return viewer
