"""第 7 篇：频谱里的复数——幅度与相位。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch07_spectrum_complex.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch07_spectrum_complex.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch07_my_bin.png。
课文对照图按固定参数重画，方便和网页正文对得上。

本篇不手写完整 DFT 推导：用 numpy.fft.fft 得到每个桶的复数，
再拆成模长（幅度）与辐角（相位）。算法细节见傅里叶专题。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch07_my_bin.png
# 合成一格频率：x[n] = A · cos(2π k0 n / N + φ)
MY_AMP = 1.2  # 时域振幅 A
MY_PHASE_DEG = 60.0  # 相位 φ（度）；交互习惯用度
MY_BIN_K0 = 2  # 频率格子编号（落在格子上）
MY_N = 32  # 采样点数
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=3.2):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实部 Re（横）")
    ax.set_ylabel("虚部 Im（纵）")


def draw_axes_labels(ax, lim=3.0):
    ax.text(lim * 0.90, 0.12, "Re", color=MUTED, fontsize=11)
    ax.text(0.12, lim * 0.90, "Im", color=MUTED, fontsize=11)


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


def make_tone(n, k0, amp=1.0, phase_rad=0.0):
    """x[n] = A cos(2π k0 n / N + φ)。"""
    n = int(n)
    t = np.arange(n, dtype=float)
    return amp * np.cos(2.0 * np.pi * k0 * t / n + phase_rad)


def bin_complex(x, k):
    """取 DFT 第 k 个桶（复数）。"""
    X = np.fft.fft(np.asarray(x, dtype=float))
    return complex(X[int(k)])


def mag_phase(z: complex):
    return float(abs(z)), float(np.angle(z))


def plot_bin_anatomy():
    """图 7-1：一个频谱桶 = 复平面上的一根箭头（模长=幅度，辐角=相位）。"""
    # 固定例子：相位约 50° 的复数桶
    r = 2.4
    theta = np.deg2rad(50.0)
    z = r * np.exp(1j * theta)

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=3.2)
    draw_axes_labels(ax, lim=3.0)

    # 投影虚线
    ax.plot([z.real, z.real], [0, z.imag], color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=2)
    ax.plot([0, z.real], [z.imag, z.imag], color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=2)
    ax.text(z.real + 0.08, -0.35, "a = Re", color=MUTED, fontsize=10)
    ax.text(-1.05, z.imag + 0.08, "b = Im", color=MUTED, fontsize=10)

    draw_arrow(ax, z, WAVE, r"$X[k]$", lw=2.5, offset=(0.12, 0.10))

    # 模长标注（沿箭头旁）
    mid = 0.55 * z
    ax.annotate(
        "",
        xy=(mid.real * 1.08, mid.imag * 1.08),
        xytext=(mid.real * 0.35, mid.imag * 0.35),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.6),
        zorder=5,
    )
    ax.text(
        mid.real * 0.55 - 0.55,
        mid.imag * 0.55 + 0.35,
        r"$|X[k]|$ 幅度",
        color=TEAL,
        fontsize=12,
    )

    # 辐角弧
    arc = Arc(
        (0, 0),
        1.6,
        1.6,
        angle=0,
        theta1=0,
        theta2=50,
        color=TEAL,
        lw=1.8,
        ls=(0, (4, 3)),
        zorder=3,
    )
    ax.add_patch(arc)
    ax.text(0.95, 0.28, r"$\arg(X[k])$ 相位", color=TEAL, fontsize=12)

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.62,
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
        f"X[k] ≈ {z.real:.2f} + {z.imag:.2f} i\n"
        f"|X| ≈ {r:.2f}，arg ≈ 50°",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title("频谱一格 = 一根复数箭头")
    save(fig, "ch07_bin_anatomy.png")


def plot_why_two_parts():
    """图 7-2：对齐余弦 → 实部；对齐正弦 → 虚部；合起来一个复数。"""
    N = 32
    k0 = 2
    # 相位 0 的余弦：能量主要在实部
    x_cos = make_tone(N, k0, amp=1.0, phase_rad=0.0)
    # 相位 −90° 的余弦 = 正弦：能量挪到虚部附近
    x_sin = make_tone(N, k0, amp=1.0, phase_rad=-np.pi / 2)

    z_cos = bin_complex(x_cos, k0)
    z_sin = bin_complex(x_sin, k0)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), layout="constrained")

    # 左：余弦 → 实部大
    ax = axes[0]
    lim = max(abs(z_cos) * 1.35, abs(z_sin) * 1.35, 8.0)
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)
    draw_arrow(ax, z_cos, WAVE, "X[k0]", lw=2.4, offset=(0.15, 0.25))
    ax.plot([0, z_cos.real], [0, 0], color=TEAL, lw=2.0, zorder=3)
    ax.text(z_cos.real * 0.45, -lim * 0.12, "实部大", color=TEAL, fontsize=12, ha="center")
    ax.set_title("余弦（φ=0°）：箭头几乎贴实轴")

    # 右：正弦 → 虚部大
    ax = axes[1]
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)
    draw_arrow(ax, z_sin, WAVE, "X[k0]", lw=2.4, offset=(0.20, 0.10))
    ax.plot([0, 0], [0, z_sin.imag], color=TEAL, lw=2.0, zorder=3)
    ax.text(lim * 0.12, z_sin.imag * 0.5, "虚部大", color=TEAL, fontsize=12)
    ax.set_title("正弦（φ=−90°）：箭头几乎贴虚轴")

    fig.suptitle("同一频率、不同起步：桶的朝向在转，长度差不多", color=INK, fontsize=13)
    print(f"余弦桶：{z_cos.real:.3f}{z_cos.imag:+.3f}i，|X|={abs(z_cos):.3f}")
    print(f"正弦桶：{z_sin.real:.3f}{z_sin.imag:+.3f}i，|X|={abs(z_sin):.3f}")
    save(fig, "ch07_why_two_parts.png")


def plot_spectrum_bars():
    """图 7-3：幅度谱柱高 = 各桶模长 |X[k]|；相位另记。"""
    N = 32
    fs = 32.0
    k0 = 3
    x = make_tone(N, k0, amp=1.0, phase_rad=np.deg2rad(35.0))
    X = np.fft.fft(x)
    mags = np.abs(X)
    freqs = np.arange(N) * fs / N

    # 只画到 Nyquist（含）
    half = N // 2
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.0), layout="constrained", sharex=False)

    ax = axes[0]
    finish(ax)
    ax.bar(freqs[: half + 1], mags[: half + 1], width=0.55, color=WAVE, zorder=3, edgecolor="white")
    ax.set_ylabel("|X[k]|（幅度）")
    ax.set_xlabel("频率 fk (Hz)")
    ax.set_title("幅度谱：柱高 = 该桶复数的模长")
    ax.set_xlim(-0.5, half + 0.5)
    # 标注主峰
    peak_f = freqs[k0]
    peak_m = mags[k0]
    ax.annotate(
        f"k={k0}\n|X|≈{peak_m:.1f}",
        xy=(peak_f, peak_m),
        xytext=(peak_f + 3.5, peak_m * 0.75),
        color=TEAL,
        fontsize=11,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4),
    )

    ax = axes[1]
    finish(ax)
    phases = np.angle(X, deg=True)
    # 幅度太小的格子相位无意义，画成浅灰
    mask = mags[: half + 1] > (mags.max() * 0.08)
    colors = [WAVE if m else MUTED for m in mask]
    ax.bar(
        freqs[: half + 1],
        np.where(mask, phases[: half + 1], 0.0),
        width=0.55,
        color=colors,
        zorder=3,
        edgecolor="white",
    )
    ax.set_ylabel("arg(X[k])（度）")
    ax.set_xlabel("频率 fk (Hz)")
    ax.set_title("相位谱：有能量的桶才谈相位（弱桶画成 0）")
    ax.set_xlim(-0.5, half + 0.5)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.annotate(
        f"主峰相位 ≈ {phases[k0]:.0f}°",
        xy=(peak_f, phases[k0]),
        xytext=(peak_f + 4.0, phases[k0] + 25 if phases[k0] < 40 else phases[k0] - 35),
        color=TEAL,
        fontsize=11,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4),
    )

    save(fig, "ch07_spectrum_bars.png")


def plot_phase_matters():
    """图 7-4：幅度相同、相位不同 → 波形起步不同；只留幅度会拼错。"""
    N = 64
    k0 = 2
    amp = 1.0
    t = np.arange(N) / N  # 归一化到约 1 秒感觉

    x0 = make_tone(N, k0, amp=amp, phase_rad=0.0)
    x90 = make_tone(N, k0, amp=amp, phase_rad=-np.pi / 2)

    # 对「正弦」清零相位：幅度留下，相位全 0，再 ifft → 更像余弦
    X_sin = np.fft.fft(x90)
    mag = np.abs(X_sin)
    X_zero_phase = mag.astype(complex)
    x_zero = np.fft.ifft(X_zero_phase).real

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.2), layout="constrained", sharex=True)

    ax = axes[0]
    finish(ax)
    ax.plot(t, x0, color=WAVE, lw=2.2, label="φ = 0°（余弦）")
    ax.set_ylabel("x[n]")
    ax.set_title("同一频率、同一振幅：相位 0°")
    ax.legend(loc="upper right", frameon=False)

    ax = axes[1]
    finish(ax)
    ax.plot(t, x90, color=TEAL, lw=2.2, label="φ = −90°（正弦）")
    ax.set_ylabel("x[n]")
    ax.set_title("幅度谱几乎一样，相位拧了 90°，波峰错开")
    ax.legend(loc="upper right", frameon=False)

    ax = axes[2]
    finish(ax)
    ax.plot(t, x90, color=MUTED, lw=1.4, ls=(0, (4, 3)), label="原波（正弦 φ=−90°）")
    ax.plot(t, x_zero, color=WAVE, lw=2.0, label="只留 |X|、相位清零后再拼")
    ax.set_ylabel("x[n]")
    ax.set_xlabel("归一化时间（约 1 个窗口）")
    ax.set_title("丢掉相位再 ifft：幅度还在，起步被拧回「像余弦」")
    ax.legend(loc="upper right", frameon=False)

    # 核对：两波幅度谱接近
    m0 = np.abs(np.fft.fft(x0))
    m90 = np.abs(np.fft.fft(x90))
    print(f"φ=0 与 φ=−90 幅度谱最大差：{np.max(np.abs(m0 - m90)):.2e}")
    save(fig, "ch07_phase_matters.png")


def plot_mine():
    """「改这里」：你的 A、φ、k0 → 时域波形 + 主桶箭头。"""
    N = int(MY_N)
    k0 = int(MY_BIN_K0)
    if not (0 <= k0 < N):
        raise SystemExit(f"MY_BIN_K0 应在 0..{N-1}，得到 {k0}")
    phase = np.deg2rad(MY_PHASE_DEG)
    x = make_tone(N, k0, amp=float(MY_AMP), phase_rad=phase)
    X = np.fft.fft(x)
    z = complex(X[k0])
    r, th = mag_phase(z)
    th_deg = np.rad2deg(th)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), layout="constrained")

    # 左：时域
    ax = axes[0]
    finish(ax)
    n = np.arange(N)
    ax.plot(n, x, color=WAVE, lw=2.0)
    ax.scatter(n, x, s=18, color=WAVE, zorder=4, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("采样点 n")
    ax.set_ylabel("x[n]")
    ax.set_title(f"你的波：A={MY_AMP:g}，k0={k0}，φ={MY_PHASE_DEG:g}°")

    # 右：主桶
    ax = axes[1]
    lim = max(abs(z) * 1.35, 4.0)
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)
    draw_arrow(
        ax,
        z,
        WAVE,
        f"X[{k0}]",
        lw=2.5,
        offset=(0.12 * lim / 8, 0.12 * lim / 8),
    )
    # 弧
    a1 = 0.0
    a2 = th_deg
    if a2 < 0:
        a1, a2 = a2, 0.0
    arc_r = min(abs(z) * 0.45, lim * 0.35)
    if abs(th_deg) > 1.0:
        arc = Arc(
            (0, 0),
            2 * arc_r,
            2 * arc_r,
            angle=0,
            theta1=a1,
            theta2=a2,
            color=TEAL,
            lw=1.6,
            ls=(0, (4, 3)),
            zorder=3,
        )
        ax.add_patch(arc)

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.72,
        0.20,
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
        0.12,
        f"|X[{k0}]| ≈ {r:.3g}\n"
        f"arg ≈ {th_deg:.1f}°\n"
        f"X ≈ {z.real:.3g}{z.imag:+.3g}i",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title("主频率桶：模长=幅度，辐角=相位")
    save(fig, "ch07_my_bin.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 模长 / 辐角定义
    z = 3 + 4j
    if abs(abs(z) - 5.0) > 1e-12:
        raise SystemExit(f"自检失败：|3+4i| 应为 5，得到 {abs(z)}")
    if abs(np.angle(z) - np.arctan2(4, 3)) > 1e-12:
        raise SystemExit("自检失败：arg(3+4i) 不对")

    # 余弦 φ=0：主桶相位接近 0（允许镜像桶）
    N = 32
    k0 = 2
    x = make_tone(N, k0, amp=1.0, phase_rad=0.0)
    z0 = bin_complex(x, k0)
    if abs(z0) < 1.0:
        raise SystemExit(f"自检失败：余弦主桶幅度过小 {z0}")
    if abs(np.angle(z0, deg=True)) > 5.0:
        raise SystemExit(f"自检失败：余弦主桶相位应近 0°，得到 {np.angle(z0, deg=True)}")

    # 正弦（φ=−90°）：主桶相位接近 −90° 或 +90°（符号约定）
    x_s = make_tone(N, k0, amp=1.0, phase_rad=-np.pi / 2)
    zs = bin_complex(x_s, k0)
    ang = np.angle(zs, deg=True)
    if min(abs(ang + 90.0), abs(ang - 90.0), abs(ang + 90.0 - 360)) > 8.0 and abs(abs(ang) - 90.0) > 8.0:
        # 宽松：应接近 ±90
        if abs(abs(ang) - 90.0) > 8.0:
            raise SystemExit(f"自检失败：正弦主桶相位应近 ±90°，得到 {ang}")

    # 同幅度谱：φ=0 与 φ=−90 的 |X| 几乎相同
    m0 = np.abs(np.fft.fft(x))
    ms = np.abs(np.fft.fft(x_s))
    if np.max(np.abs(m0 - ms)) > 1e-8:
        raise SystemExit("自检失败：同频同幅不同相位，幅度谱应几乎相同")

    # 极式还原：r e^{iθ} = a+bi
    r, th = mag_phase(z0)
    rebuilt = r * np.exp(1j * th)
    if abs(rebuilt - z0) > 1e-10:
        raise SystemExit("自检失败：模长×e^{i相位} 还原不过关")

    # 「改这里」可算
    _ = make_tone(int(MY_N), int(MY_BIN_K0), amp=float(MY_AMP), phase_rad=np.deg2rad(MY_PHASE_DEG))
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_bin_anatomy()
    plot_why_two_parts()
    plot_spectrum_bars()
    plot_phase_matters()
    plot_mine()
    print(
        "课文对照图：ch07_bin_anatomy.png、ch07_why_two_parts.png、"
        "ch07_spectrum_bars.png、ch07_phase_matters.png"
    )
    print("你的图：ch07_my_bin.png（只跟随文件顶部的 MY_AMP / MY_PHASE_DEG / MY_BIN_K0 / MY_N）")


if __name__ == "__main__":
    main()
