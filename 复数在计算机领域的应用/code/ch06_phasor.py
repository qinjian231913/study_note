"""第 6 篇：相量——正弦波收成一个箭头。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch06_phasor.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch06_phasor.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch06_my_phasor.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch06_my_phasor.png
# 两路同频正弦：A·cos(ωt + φ)，φ 用度
MY_AMP_A = 1.5
MY_PHASE_A_DEG = 30.0
MY_AMP_B = 1.0
MY_PHASE_B_DEG = -45.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def deg2rad(d: float) -> float:
    return float(np.deg2rad(d))


def phasor(amp: float, phase_deg: float) -> complex:
    """振幅 A、初相 φ（度）→ 相量 P = A e^{iφ}。"""
    a = float(amp)
    ph = deg2rad(phase_deg)
    return complex(a * np.cos(ph), a * np.sin(ph))


def cos_from_phasor(P: complex, omega: float, t: np.ndarray) -> np.ndarray:
    """x(t) = Re{ P e^{iωt} } = |P| cos(ωt + arg(P))。"""
    return np.real(P * np.exp(1j * omega * t))


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=2.8):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实轴（I）")
    ax.set_ylabel("虚轴（Q）")


def draw_axes_labels(ax, lim=2.5):
    ax.text(lim * 0.88, 0.12, "Re / I", color=MUTED, fontsize=10)
    ax.text(0.12, lim * 0.88, "Im / Q", color=MUTED, fontsize=10)


def draw_arrow(ax, z, color, label, lw=2.2, zorder=4, offset=(0.12, 0.12)):
    x, y = float(z.real), float(z.imag)
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
        zorder=zorder,
    )
    ax.scatter([x], [y], s=42, color=color, zorder=zorder + 1, edgecolors="white", linewidths=0.7)
    ax.text(x + offset[0], y + offset[1], label, color=color, fontsize=11, zorder=zorder + 2)


def plot_sine_to_phasor():
    """图 6-1：左边时域正弦，右边收成一根相量箭头。"""
    amp = 1.6
    phase_deg = 40.0
    omega = 2 * np.pi * 1.0  # 1 Hz，示意
    P = phasor(amp, phase_deg)

    t = np.linspace(0, 2.2, 500)
    x = cos_from_phasor(P, omega, t)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), layout="constrained")

    ax = axes[0]
    finish(ax)
    ax.plot(t, x, color=WAVE, lw=2.2, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    # 标出振幅与初相概念
    ax.annotate(
        "",
        xy=(0.05, amp),
        xytext=(0.05, -amp),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.4),
        zorder=4,
    )
    ax.text(0.12, amp * 0.55, f"振幅 A = {amp:g}", color=TEAL, fontsize=10)
    # t=0 处的值 = A cos φ
    x0 = float(np.real(P))
    ax.scatter([0], [x0], s=50, color=INK, zorder=5)
    ax.text(0.08, x0 + 0.18, f"t=0 时 ≈ {x0:.2f}\n(= A cos φ)", color=INK, fontsize=9)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("x(t)")
    ax.set_xlim(0, 2.2)
    ax.set_ylim(-2.4, 2.4)
    ax.set_title(r"$x(t)=A\cos(\omega t+\varphi)$")

    ax = axes[1]
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax, lim=2.4)
    draw_arrow(ax, P, WAVE, rf"$P=A e^{{i\varphi}}$", lw=2.5, offset=(0.12, 0.14))
    # 虚线投影
    ax.plot([P.real, P.real], [0, P.imag], color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=2)
    ax.plot([0, P.real], [P.imag, P.imag], color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=2)
    ax.text(P.real / 2, -0.28, "A cos φ", color=MUTED, fontsize=10, ha="center")
    ax.text(P.real + 0.12, P.imag / 2, "A sin φ", color=MUTED, fontsize=10, va="center")
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.72,
        0.18,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.11,
        f"A = {amp:g}，φ = {phase_deg:g}°\n"
        f"P ≈ {P.real:.3f}{P.imag:+.3f} i",
        transform=ax.transAxes,
        color=INK,
        fontsize=10,
        va="center",
        zorder=9,
    )
    ax.set_title("相量：一根箭头装下 A 和 φ")

    save(fig, "ch06_sine_to_phasor.png")


def plot_same_freq_add():
    """图 6-2：同频两路相量相加 = 时域正弦相加。"""
    Pa = phasor(1.4, 20.0)
    Pb = phasor(1.1, 110.0)
    Ps = Pa + Pb
    omega = 2 * np.pi * 1.0
    t = np.linspace(0, 2.0, 500)
    xa = cos_from_phasor(Pa, omega, t)
    xb = cos_from_phasor(Pb, omega, t)
    xs = cos_from_phasor(Ps, omega, t)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), layout="constrained")

    ax = axes[0]
    finish(ax)
    ax.plot(t, xa, color=MUTED, lw=1.5, label="路 A", zorder=2)
    ax.plot(t, xb, color=TEAL, lw=1.5, label="路 B", zorder=2)
    ax.plot(t, xs, color=WAVE, lw=2.4, label="A+B（时域）", zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("电压 / 电流（示意）")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(-3.0, 3.0)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title("同频：波形直接叠")

    ax = axes[1]
    lim = max(2.6, abs(Ps) * 1.25, abs(Pa) * 1.2, abs(Pb) * 1.2)
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.9)
    draw_arrow(ax, Pa, MUTED, "Pa", lw=1.9, offset=(0.1, -0.28))
    draw_arrow(ax, Pb, TEAL, "Pb", lw=1.9, offset=(0.1, 0.12))
    # 平行四边形：从 Pa 末端画 Pb
    ax.annotate(
        "",
        xy=(Ps.real, Ps.imag),
        xytext=(Pa.real, Pa.imag),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2, mutation_scale=11, linestyle=(0, (3, 3))),
        zorder=3,
    )
    draw_arrow(ax, Ps, WAVE, "Ps = Pa + Pb", lw=2.6, offset=(0.12, 0.12))
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.78,
        0.16,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.10,
        f"|Ps|≈{abs(Ps):.3g}，arg≈{np.rad2deg(np.angle(Ps)):.1f}°\n"
        "箭头相加 = 同频正弦相加",
        transform=ax.transAxes,
        color=INK,
        fontsize=10,
        va="center",
        zorder=9,
    )
    ax.set_title("同频：箭头矢量相加")

    # 核对：时域采样与相量还原一致
    err = float(np.max(np.abs(xs - (xa + xb))))
    print(f"同频叠加时域误差：{err:.2e}（应接近 0）")
    save(fig, "ch06_same_freq_add.png")


def plot_diff_freq():
    """图 6-3：不同频叠加——包络起伏，不能收成一根固定箭头。"""
    omega1 = 2 * np.pi * 3.0
    omega2 = 2 * np.pi * 3.5
    P1 = phasor(1.0, 0.0)
    P2 = phasor(1.0, 0.0)
    t = np.linspace(0, 3.0, 900)
    x1 = cos_from_phasor(P1, omega1, t)
    x2 = cos_from_phasor(P2, omega2, t)
    xs = x1 + x2

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), layout="constrained")

    ax = axes[0]
    finish(ax)
    ax.plot(t, x1, color=MUTED, lw=1.2, alpha=0.85, label="3 Hz", zorder=2)
    ax.plot(t, x2, color=TEAL, lw=1.2, alpha=0.85, label="3.5 Hz", zorder=2)
    ax.plot(t, xs, color=WAVE, lw=2.0, label="相加", zorder=3)
    # 等幅两路拍频包络 ≈ |2 cos(Δω t / 2)|
    env = np.abs(2 * np.cos(0.5 * (omega1 - omega2) * t))
    ax.plot(t, env, color=WAVE, lw=1.2, ls=(0, (4, 3)), alpha=0.7, zorder=2)
    ax.plot(t, -env, color=WAVE, lw=1.2, ls=(0, (4, 3)), alpha=0.7, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("x(t)")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-2.8, 2.8)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title("不同频：出现拍频起伏")

    ax = axes[1]
    setup_plane(ax, lim=2.4)
    draw_axes_labels(ax, lim=2.2)
    # 两根箭头在转，但转速不同——画几个「快照」示意
    snap_t = [0.0, 0.12, 0.24, 0.36]
    for k, tk in enumerate(snap_t):
        z1 = P1 * np.exp(1j * omega1 * tk)
        z2 = P2 * np.exp(1j * omega2 * tk)
        alpha = 0.25 + 0.2 * k
        ax.annotate(
            "",
            xy=(z1.real, z1.imag),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4, mutation_scale=10, alpha=alpha),
            zorder=3,
        )
        ax.annotate(
            "",
            xy=(z2.real, z2.imag),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=10, alpha=alpha),
            zorder=3,
        )
    ax.text(-2.1, 2.0, "转速不同\n相对角一直变", color=INK, fontsize=11)
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.86,
        0.18,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.11,
        "相对相位不停拧\n→ 合箭不能钉死成一根固定相量",
        transform=ax.transAxes,
        color=INK,
        fontsize=10,
        va="center",
        zorder=9,
    )
    ax.set_title("不同频：不能只用一根固定箭头")

    save(fig, "ch06_diff_freq.png")


def plot_mine():
    """「改这里」：两路同频相量叠加。"""
    Pa = phasor(MY_AMP_A, MY_PHASE_A_DEG)
    Pb = phasor(MY_AMP_B, MY_PHASE_B_DEG)
    Ps = Pa + Pb
    omega = 2 * np.pi * 1.0
    t = np.linspace(0, 2.0, 500)
    xa = cos_from_phasor(Pa, omega, t)
    xb = cos_from_phasor(Pb, omega, t)
    xs = cos_from_phasor(Ps, omega, t)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), layout="constrained")

    ax = axes[0]
    finish(ax)
    ax.plot(t, xa, color=MUTED, lw=1.5, label="A", zorder=2)
    ax.plot(t, xb, color=TEAL, lw=1.5, label="B", zorder=2)
    ax.plot(t, xs, color=WAVE, lw=2.4, label="A+B", zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xlabel("时间 t")
    ax.set_ylabel("x(t)")
    ax.set_xlim(0, 2.0)
    ymax = max(2.5, float(np.max(np.abs(xs))) * 1.25)
    ax.set_ylim(-ymax, ymax)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title("你的同频叠加（时域）")

    ax = axes[1]
    lim = max(2.5, abs(Ps) * 1.35, abs(Pa) * 1.25, abs(Pb) * 1.25)
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.9)
    draw_arrow(
        ax,
        Pa,
        MUTED,
        f"A: {MY_AMP_A:g}∠{MY_PHASE_A_DEG:g}°",
        lw=1.9,
        offset=(0.1, -0.28),
    )
    draw_arrow(
        ax,
        Pb,
        TEAL,
        f"B: {MY_AMP_B:g}∠{MY_PHASE_B_DEG:g}°",
        lw=1.9,
        offset=(0.1, 0.12),
    )
    draw_arrow(
        ax,
        Ps,
        WAVE,
        f"和: |P|≈{abs(Ps):.3g}",
        lw=2.6,
        offset=(0.12, 0.12),
    )
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.72,
        0.16,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.10,
        f"Ps ≈ {Ps.real:.3f}{Ps.imag:+.3f} i\n"
        f"arg ≈ {np.rad2deg(np.angle(Ps)):.1f}°",
        transform=ax.transAxes,
        color=INK,
        fontsize=10,
        va="center",
        zorder=9,
    )
    ax.set_title("你的同频叠加（相量）")

    save(fig, "ch06_my_phasor.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 1. 相量定义：A∠φ → A (cosφ + i sinφ)
    P = phasor(2.0, 90.0)
    if abs(P - (0 + 2j)) > 1e-12:
        raise SystemExit(f"自检失败：2∠90° 应得 2i，得到 {P}")

    P0 = phasor(1.5, 0.0)
    if abs(P0 - 1.5) > 1e-12:
        raise SystemExit(f"自检失败：1.5∠0° 应得 1.5，得到 {P0}")

    # 2. 还原：Re{P e^{iωt}} 在 t=0 等于 A cos φ
    amp, ph = 1.7, 35.0
    P = phasor(amp, ph)
    t0 = np.array([0.0])
    x0 = cos_from_phasor(P, 1.0, t0)[0]
    expect = amp * np.cos(deg2rad(ph))
    if abs(x0 - expect) > 1e-12:
        raise SystemExit(f"自检失败：t=0 值 {x0} ≠ A cosφ {expect}")

    # 3. 同频叠加：相量和 ↔ 时域和
    Pa = phasor(1.2, 20.0)
    Pb = phasor(0.8, -50.0)
    Ps = Pa + Pb
    omega = 2.3
    t = np.linspace(0, 4.0, 200)
    xs = cos_from_phasor(Ps, omega, t)
    xa_b = cos_from_phasor(Pa, omega, t) + cos_from_phasor(Pb, omega, t)
    if float(np.max(np.abs(xs - xa_b))) > 1e-10:
        raise SystemExit("自检失败：同频相量加 ≠ 时域加")

    # 4. 不同频：合信号的瞬时「振幅」会变，不能用单根固定相量描述
    # （用包络起伏幅度作粗检：等幅两路拍频，峰可达 2）
    o1, o2 = 2 * np.pi * 2.0, 2 * np.pi * 2.4
    t = np.linspace(0, 5.0, 1000)
    beat = cos_from_phasor(1 + 0j, o1, t) + cos_from_phasor(1 + 0j, o2, t)
    if float(np.max(np.abs(beat))) < 1.8:
        raise SystemExit("自检失败：不同频叠加峰值应接近 2")

    # 5. 「改这里」可算
    _ = phasor(MY_AMP_A, MY_PHASE_A_DEG) + phasor(MY_AMP_B, MY_PHASE_B_DEG)
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_sine_to_phasor()
    plot_same_freq_add()
    plot_diff_freq()
    plot_mine()
    print("课文对照图：ch06_sine_to_phasor.png、ch06_same_freq_add.png、ch06_diff_freq.png")
    print("你的图：ch06_my_phasor.png（只跟随文件顶部的 MY_AMP_* / MY_PHASE_*）")


if __name__ == "__main__":
    main()
