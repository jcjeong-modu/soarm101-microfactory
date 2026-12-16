"""모방학습 자료: 시연을 재생하며 '그때 본 것'과 '그때 보낸 명령'의 짝을 모읍니다."""

import numpy as np
import torch

from .kit import DEVICE
from .policy import HISTORY, RATE, lab
from .station import shrink

__all__ = ["record", "Windows", "validation", "stay_still"]


def record(episode):
    """시연 한 편을 재생하며 '그때 본 것'과 '그때 보낸 명령'을 짝지어 저장합니다."""
    lab.reset(episode)
    rgb, prop = [], []
    for u in lab.demo_commands(episode):
        rgb.append(shrink(lab.render()))
        prop.append(lab.proprio())
        lab.step_raw(u)
    return np.stack(rgb), np.stack(prop), lab.demo_targets(episode).astype(np.float32)


class Windows:
    """여러 시연을 이어 붙이고, 각 시점의 최근 4시점 묶음을 꺼내 줍니다."""

    def __init__(self, episodes):
        parts = [record(e) for e in episodes]
        self.rgb, self.prop, self.target = (torch.as_tensor(np.concatenate(x)).to(DEVICE) for x in zip(*parts))
        history, first = [], 0
        for rgb, _, _ in parts:
            k = np.arange(len(rgb))[:, None] - np.arange(HISTORY - 1, -1, -1)
            history.append(first + np.maximum(0, k))   # 시연의 첫 시점은 같은 장면을 반복해 채웁니다.
            first += len(rgb)
        self.history = torch.as_tensor(np.concatenate(history)).to(DEVICE)

    def __len__(self):
        return len(self.target)

    def batch(self, idx):
        idx = idx.to(DEVICE)
        h = self.history[idx]
        return self.rgb[h], self.prop[h], self.target[idx]


@torch.no_grad()
def validation(actor, data):
    """시연의 관측을 그대로 넣었을 때의 오차. (정규화 MSE, 축 평균 절대오차 rad)"""
    actor.eval()
    errors = []
    for idx in torch.arange(len(data)).split(256):
        x, p, t = data.batch(idx)
        sent = p[:, -1, 12:24]
        errors.append(actor(x, p) - (actor.command(sent, t - sent) - sent))
    e = torch.cat(errors)
    return float((e / actor.rate).square().mean()), float(e.abs().mean())


@torch.no_grad()
def stay_still(data):
    """아무것도 배우지 않고 '직전 목표를 그대로 유지'만 했을 때의 손실."""
    sent, t = data.prop[:, 12:24], data.target
    rate = torch.as_tensor(RATE, dtype=torch.float32, device=DEVICE)
    return float(((t - sent).clamp(-rate, rate) / rate).square().mean())
