"""노트북의 그래프와 표."""

import matplotlib.pyplot as plt
import numpy as np

from .judge import ERRORS, STAGES
from .kit import INFO
from .policy import KINDS, NEXT, lab, rollout
from .station import HZ

__all__ = ["demo_plot", "demo_clip", "dashboard", "rl_dashboard", "drift_plot", "advantage_plot", "training_log_plot", "dev_table"]


def demo_plot(targets, tape_q, tape_reward, demo_stamps):
    """시연 한 편의 집게 목표와 측정값, 팔 관절 목표, 누적 점수."""
    time = np.arange(len(targets)) / HZ
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time, targets[:, 5], label="left gripper target")
    axes[0].plot(time, targets[:, 11], label="right gripper target")
    axes[0].plot(time, tape_q[:, 5], "--", lw=1, label="left gripper measured")
    axes[0].plot(time, tape_q[:, 11], "--", lw=1, label="right gripper measured")
    axes[0].set_ylabel("gripper (rad)")
    axes[1].plot(time, targets[:, :5], lw=1)
    axes[1].plot(time, targets[:, 6:11], lw=1, ls=":")
    axes[1].set_ylabel("arm targets (rad)")
    axes[2].plot(time, tape_reward, color="k")
    axes[2].set_ylabel("reward so far")
    axes[2].set_xlabel("time (s)")
    for ax in axes:
        for name, t in zip(STAGES, demo_stamps):
            ax.axvline(t, color="tab:red", alpha=0.4)
    for name, t in zip(STAGES, demo_stamps):
        axes[0].text(t, axes[0].get_ylim()[1], name, color="tab:red", ha="center", va="bottom")
    axes[0].legend(loc="lower left", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def demo_clip(episode, ticks, view="wide", every=2):
    """같은 시간 동안의 시연 장면(비교용)."""
    lab.reset(episode)
    frames = []
    for t, u in enumerate(lab.demo_commands(episode)[:ticks]):
        lab.step_raw(u)
        if t % every == 0:
            frames.append(lab.snapshot(view))
    return frames


def dashboard(history, previews, epochs):
    """왼쪽은 손실 그래프, 오른쪽은 가장 최근에 혼자 움직여 본 장면."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
    if history:
        left.semilogy(range(1, len(history) + 1), history, marker=".")
        left.legend(["train", "validation"])
    left.set_xlim(0.5, epochs + 0.5)
    left.set_xlabel("epoch")
    left.set_ylabel("loss (lower is better)")
    right.axis("off")
    if previews:
        epoch = max(previews)
        right.imshow(previews[epoch][-1])
        right.set_title(f"after epoch {epoch}: where the robot is 5 s after it starts on its own")
    plt.close(fig)
    return fig


def rl_dashboard(log, rounds, rollouts):
    """강화학습 회차별 기록. 왼쪽은 평균 보상, 오른쪽은 다음 단계를 통과한 횟수와 실패한 횟수."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
    x = np.arange(1, len(log) + 1)
    if log:
        reward = np.array([r["reward"] for r in log])
        left.plot(x, reward, ".-", color="tab:blue", alpha=0.5, label="each round")
        if len(log) >= 5:   # 흔들림이 커서 5회차 평균을 함께 그립니다.
            left.plot(x[4:], np.convolve(reward, np.ones(5) / 5, mode="valid"), color="tab:blue", lw=2.5, label="average of last 5 rounds")
        left.legend(fontsize=8)
        right.plot(x, [r["passed"] for r in log], ".-", color="tab:green", label="passed the next stage")
        right.plot(x, [r["failed"] for r in log], ".-", color="tab:red", label="failed (drop, collision ...)")
        right.legend(fontsize=8)
    for i, row in enumerate(log):   # 연습 구간이 바뀐 곳에 선을 긋고 구간 이름을 적습니다.
        if i == 0 or row.get("stage") != log[i - 1].get("stage"):
            for ax in (left, right):
                ax.axvline(i + 0.5, color="gray", ls=":")
            right.text(i + 0.7, rollouts + 0.3, str(row.get("stage", "")), fontsize=8, va="top")
    left.axhline(0, color="gray", lw=0.5)
    left.set_ylabel("average reward per attempt")
    right.set_ylabel(f"attempts out of {rollouts}")
    right.set_ylim(-0.5, rollouts + 0.5)
    for ax in (left, right):
        ax.set_xlim(0.5, rounds + 0.5)
        ax.set_xlabel("round")
    plt.close(fig)
    return fig


def drift_plot(actor, episode):
    """정책이 넘겨받은 뒤, 정책의 명령이 같은 시각의 시연 명령에서 얼마나 멀어지는가."""
    plt.figure(figsize=(8, 3))
    for kind in range(4):
        r = rollout(actor, episode, kind=kind, ticks=120)
        plt.plot(np.arange(len(r["deviation"])) / HZ, 1000 * r["deviation"], label=f"start: {KINDS[kind]} (stage {r['first']} -> {r['progress']})")
    plt.xlabel("seconds after the policy takes over")
    plt.ylabel("|command - demo| (mrad)")
    plt.legend(fontsize=8)
    plt.show()


def advantage_plot(runs, advantage):
    """결정 하나하나가 받은 점수(위)와 이점(아래)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    edge = 0
    advantage = advantage.cpu().numpy()
    for r in runs:
        n = len(r["reward"])
        x = np.arange(edge, edge + n)
        top.bar(x, r["reward"], width=1.0, color="tab:blue")
        a = advantage[edge : edge + n]
        bottom.bar(x, a, width=1.0, color=np.where(a >= 0, "tab:green", "tab:red"))
        top.text(edge + n / 2, top.get_ylim()[1], r["kind"], ha="center", va="bottom", fontsize=8)
        edge += n
        for ax in (top, bottom):
            ax.axvline(edge - 0.5, color="gray", lw=0.5)
    top.set_yscale("symlog", linthresh=0.01)
    top.set_ylabel("reward per decision")
    bottom.set_ylabel("advantage\n(green: do more, red: do less)")
    bottom.set_xlabel("decision (8 attempts side by side)")
    plt.tight_layout()
    plt.show()


def training_log_plot():
    """1,024개 작업대로 한 실제 PPO 학습의 회차별 기록."""
    log = INFO["training"]
    if not log:
        print("학습 기록이 들어 있지 않습니다.")
    else:
        u = np.array([r["update"] for r in log])
        fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        axes[0].plot(u, np.array([r["milestones"] for r in log]), lw=1)
        axes[0].set_yscale("symlog", linthresh=10)
        axes[0].legend(STAGES, ncol=5, fontsize=8)
        axes[0].set_ylabel("new milestones\nper update")
        axes[1].plot(u, np.array([r["failures"] for r in log]), lw=1)
        axes[1].legend(ERRORS[1:], ncol=3, fontsize=8)
        axes[1].set_ylabel("failures\nper update")
        axes[2].plot(u, [r["kl"] for r in log], ".", ms=3)
        axes[2].axhline(0.012, color="tab:red", lw=1)
        axes[2].set_yscale("log")
        axes[2].set_ylabel("largest KL\ntried")
        axes[3].semilogy(u, [r["lr"] for r in log])
        axes[3].set_ylabel("actor learning rate")
        axes[3].set_xlabel("PPO update (32,768 decisions each)")
        for ax in axes:
            for edge in np.flatnonzero(np.diff([r["phase"] for r in log])):
                ax.axvline(u[edge] + 0.5, color="gray", ls=":")
        plt.tight_layout()
        plt.show()
        print(f"기록된 갱신 {len(log)}회 · 마지막 회차 {u[-1]} (Phase {log[-1]['phase']})")
        print("되돌린 회차:", [r["update"] for r in log if r["accepted"] == 0])


def dev_table():
    """저장된 가중치를 두 물리 엔진에서 잡음 없이 실행한 연구용 평가."""
    print("연구용 평가: 검증 시연 10편의 각 출발점에서 '다음 단계'를 새로 통과한 횟수\n")
    print(f"{'policy':8s}{'engine':8s}" + "".join(f"{k:>9s}" for k in KINDS) + f"{'16 new places':>16s}")
    print(f"{'':16s}" + "".join(f"{'>' + k:>9s}" for k in NEXT) + f"{'>lift':>16s}")
    for row in INFO["dev"]:
        s = row["summary"]
        cells = "".join(f"{s[k]['new'][i]:>6d}/10" for i, k in enumerate(KINDS))
        print(f"{row['policy']:8s}{row['engine']:8s}{cells}{s['dev']['new'][0]:>13d}/16")
