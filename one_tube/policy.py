"""정책 신경망(Actor)과, 정책에게 로봇을 맡겨 실행하는 도구."""

from collections import deque

import numpy as np
import torch
from torch import nn

from .judge import ERRORS, Judge
from .kit import ASSETS, DEVICE, INFO, model
from .station import Station, shrink

__all__ = ["RATE", "LOW", "HIGH", "HISTORY", "KINDS", "NEXT", "lab", "Actor", "load_actor", "drive", "rollout", "scoreboard"]

RATE = np.tile([0.12, 0.19, 0.125, 0.15, 0.21, 0.08], 2)   # 50 ms당 허용 변화량(rad)
LOW, HIGH = model.actuator_ctrlrange.T.copy()               # 관절 가동 범위(rad)

lab = Station(model)          # 노트북이 함께 쓰는 작업대 하나
lab.judge = Judge(lab)

HISTORY = 4


class Actor(nn.Module):
    """네 카메라 영상과 몸 감각의 최근 4시점 → 12축 목표의 변화량(rad)."""

    def __init__(self):
        super().__init__()
        layers, n = [], 3
        for c in (12, 20, 24, 24):   # 카메라 한 대를 읽는 작은 CNN. 네 카메라가 같은 가중치를 씁니다.
            layers += [nn.Conv2d(n, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.SiLU()]
            n = c
        self.encoder = nn.Sequential(*layers, nn.Flatten(), nn.Linear(24 * 4 * 5, 32), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(32 * 4, 96), nn.SiLU(), nn.Linear(96, 32), nn.Tanh())
        self.head = nn.Sequential(
            nn.Linear(HISTORY * (32 + 36), 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, 12),
        )
        for key, value in (("rate", RATE), ("low", LOW), ("high", HIGH)):
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32))

    def forward(self, pixels, proprio):
        """pixels [B, 4시점, 4카메라, 3, 60, 80] uint8, proprio [B, 4시점, 36]."""
        b = len(pixels)
        x = pixels.flatten(0, 2).float() / 127.5 - 1
        z = self.fuse(self.encoder(x).reshape(b * HISTORY, -1)).reshape(b, HISTORY, -1)
        return self.head(torch.cat((z, proprio), dim=-1).flatten(1)) * self.rate

    def command(self, sent, delta):
        """실제로 보낼 목표. 변화량 한계와 관절 범위만 적용합니다."""
        return (sent + delta.clamp(-self.rate, self.rate)).clamp(self.low, self.high)

    def bc_loss(self, pixels, proprio, target):
        sent = proprio[:, -1, 12:24]
        desired = self.command(sent, target - sent) - sent
        return ((self(pixels, proprio) - desired) / self.rate).square().mean()


def load_actor(name):
    actor = Actor()
    actor.load_state_dict(torch.load(ASSETS / f"{name}.pt", map_location="cpu", weights_only=True))
    return actor.to(DEVICE).eval()


KINDS = ("ready", "lift", "right", "insert")   # 집기 전, 왼손이 든 직후, 오른손이 막 받은 때, 삽입 직전


def drive(station, actor, episode, kind=0, ticks=120, sigma=None, seed=0):
    """정책 실행의 한 바퀴(관측 → 신경망 → 명령 → 물리)를 차례로 돌리며 기록을 내놓습니다.

    출발점까지는 시연 명령을 재생하고, 그 뒤로는 actor가 자기 관측만 보고 명령을 냅니다.
    sigma를 주면 예측 평균에 탐색 잡음을 더합니다(7단계에서 씁니다).
    """
    rng = torch.Generator().manual_seed(seed)
    start = INFO["starts"][str(episode)][kind]
    if (episode, kind) not in station.starts:   # 출발점까지 시연을 재생하고 그 순간을 저장해 둡니다.
        station.reset(episode)
        seen = []
        for t in range(start):
            prop = station.proprio()
            if t > start - HISTORY:
                seen.append((shrink(station.render()), prop))
            station.step_raw(station.demo_commands(episode)[t])
        station.starts[episode, kind] = station.save(), seen
    saved, seen = station.starts[episode, kind]
    station.load(saved)
    window = deque(seen, maxlen=HISTORY)   # 최근 4시점의 (영상, 몸 감각)
    first, score = station.judge.progress, station.judge.reward
    for t in range(start, start + ticks):
        prop = station.proprio()
        window.append((shrink(station.render()), prop))
        items = [window[0]] * (HISTORY - len(window)) + list(window)   # 처음에는 같은 장면을 반복해 채움
        x = torch.as_tensor(np.stack([image for image, _ in items]))[None].to(DEVICE)
        p = torch.as_tensor(np.stack([body for _, body in items]))[None].to(DEVICE)
        with torch.no_grad():
            mean = actor(x, p)[0]                                   # 신경망이 낸 변화량 12개
            noise = 0 if sigma is None else sigma * torch.randn(12, generator=rng)
            sample = mean + torch.as_tensor(noise, device=DEVICE)
            command = actor.command(p[0, -1, 12:24], sample)        # 한계를 적용한 실제 목표
        before = station.judge.reward
        station.step(command.cpu().numpy())
        yield {
            "t": t - start, "first": first, "score": station.judge.reward - score,
            "pixels": x[0].cpu(), "proprio": p[0].cpu(), "mean": mean.cpu(), "sample": sample.cpu(),
            "command": command.cpu().numpy(), "reward": station.judge.reward - before,
        }
        if station.judge.fail:
            return


def rollout(actor, episode, kind=0, ticks=120, sigma=None, seed=0, video=False, every=2):
    """정책을 한 번 실행하고 결과를 정리합니다.

    video에 "full", "wide", "close" 가운데 하나를 주면 every번에 한 장씩 장면을 모읍니다.
    """
    demo = lab.demo_targets(episode)
    start = INFO["starts"][str(episode)][kind]
    log = {k: [] for k in ("pixels", "proprio", "mean", "sample", "reward", "deviation")}
    frames = []
    for step in drive(lab, actor, episode, kind, ticks, sigma, seed):
        if video and step["t"] % every == 0:
            frames.append(lab.snapshot(video))
        for key in ("pixels", "proprio", "mean", "sample", "reward"):
            log[key].append(step[key])
        log["deviation"].append(float(abs(step["command"] - demo[min(start + step["t"], len(demo) - 1)]).mean()))
    j = lab.judge
    return {
        "episode": episode, "kind": KINDS[kind], "first": step["first"], "progress": j.progress,
        "passed": j.progress > step["first"], "error": ERRORS[j.fail], "score": step["score"],
        "stamps": list(j.stamps), "frames": frames,
        **{k: torch.stack(v) if k in ("pixels", "proprio", "mean", "sample") else np.array(v) for k, v in log.items()},
    }


NEXT = ("lift", "dual", "right", "seat")   # 각 출발점에서 정책이 새로 해내야 할 다음 단계


def scoreboard(actors, episodes, ticks=120):
    """출발점마다 '다음 단계를 새로 통과한 횟수 / 시도 횟수'를 셉니다."""
    print(f"{'start':14s}" + "".join(f"{k:>10s}" for k in KINDS))
    print(f"{'next stage':14s}" + "".join(f"{k:>10s}" for k in NEXT))
    table = {}
    for name, actor in actors.items():
        table[name] = [sum(rollout(actor, e, kind=k, ticks=ticks)["passed"] for e in episodes) for k in range(4)]
        print(f"{name:14s}" + "".join(f"{n:>8d}/{len(episodes)}" for n in table[name]))
    return table
