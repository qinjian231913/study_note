"""第 8 篇：工程习惯与自己练（收官）。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch08_playground.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch08_playground.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch08_my_lab.png。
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
# 只影响 assets/figures/ch08_my_lab.png
MY_THETA_DEG = 45.0  # 旋转角（度），逆时针为正
MY_POINT = (2.0, 0.5)  # 平面点 z = x + yi
MY_AMP = 1.2  # 相量振幅
MY_PHASE_DEG = -30.0  # 相量相位（度）
MY_BUCKET_RE = 0.8  # 频谱桶实部
MY_BUCKET_IM = -0.6  # 频谱桶虚部
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def as_c(pair) -> complex:
    a, b = pair
    return complex(float(a), float(b))


def parts(z: complex):
    return float(z.real), float(z.imag)


def unit_rot(theta_rad: float) -> complex:
    return complex(np.cos(theta_rad), np.sin(theta_rad))


def rotate_complex(z: complex, theta_rad: float) -> complex:
    return unit_rot(theta_rad) * z


def phasor(amp: float, phase_deg: float) -> complex:
    return amp * unit_rot(np.deg2rad(phase_deg))


def bucket_mag_phase(re: float, im: float):
    z = complex(re, im)
    return abs(z), float(np.rad2deg(np.angle(z)))


def tiny_cleanup(z: complex, tol: float = 1e-12) -> complex:
    """工程习惯：把接近 0 的实/虚部洗成真正的 0。"""
    a = 0.0 if abs(z.real) < tol else float(z.real)
    b = 0.0 if abs(z.imag) < tol else float(z.imag)
    return complex(a, b)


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
    ax.set_xlabel("实轴 a（横）")
    ax.set_ylabel("虚轴 b（纵）")


def draw_axes_labels(ax, lim=3.0):
    ax.text(lim * 0.92, 0.12, "Re", color=MUTED, fontsize=11)
    ax.text(0.12, lim * 0.92, "Im", color=MUTED, fontsize=11)


def draw_arrow(ax, z, color, label, lw=2.2, zorder=4, offset=(0.12, 0.12)):
    x, y = parts(z)
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
        zorder=zorder,
    )
    ax.scatter([x], [y], s=42, color=color, zorder=zorder + 1, edgecolors="white", linewidths=0.7)
    ax.text(x + offset[0], y + offset[1], label, color=color, fontsize=11, zorder=zorder + 2)


def plot_conjugate_symmetry():
    """图 8-1：实信号 DFT 共轭对称示意（N=8，一对桶）。"""
    N = 8
    n = np.arange(N)
    # 带相位的实余弦：能量仍只在 k=1 与 k=7；相位明显相反
    x = np.cos(2 * np.pi * 1 * n / N + np.deg2rad(40.0))
    X = np.fft.fft(x)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    # 左：时域实信号
    ax = axes[0]
    finish(ax)
    ax.stem(n, x, linefmt=WAVE, markerfmt="o", basefmt=MUTED)
    for line in ax.get_lines():
        line.set_color(WAVE)
    ax.set_xlabel("采样点 n")
    ax.set_ylabel("x[n]（实数）")
    ax.set_title("时域：一段实余弦")
    ax.set_xticks(n)
    ax.set_ylim(-1.35, 1.35)

    # 右：频谱幅度 + 共轭对标注
    ax = axes[1]
    finish(ax)
    mags = np.abs(X)
    colors = [WAVE if k in (1, 7) else TEAL for k in range(N)]
    ax.bar(np.arange(N), mags, color=colors, width=0.72, zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("频率桶 k")
    ax.set_ylabel("|X[k]|")
    ax.set_title("频域：k 与 N−k 成对（共轭对称）")
    ax.set_xticks(np.arange(N))

    # 弧线连结 k=1 与 k=7
    ax.annotate(
        "",
        xy=(7, mags[7] + 0.15),
        xytext=(1, mags[1] + 0.15),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.8, connectionstyle="arc3,rad=-0.35"),
        zorder=5,
    )
    ax.text(4, max(mags) * 1.08, r"$X[7]=\overline{X[1]}$", color=TEAL, fontsize=12, ha="center")

    # 相位小注
    ph1 = np.rad2deg(np.angle(X[1]))
    ph7 = np.rad2deg(np.angle(X[7]))
    ax.text(
        0.02,
        0.97,
        f"arg(X[1])≈{ph1:.0f}°\narg(X[7])≈{ph7:.0f}°\n（相位相反）",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf8", edgecolor=GRID_COLOR()),
    )

    fig.suptitle("实信号 → 频谱共轭对称（幅度对称、相位相反）", color=INK, fontsize=13)
    save(fig, "ch08_conjugate_symmetry.png")


def GRID_COLOR():
    return "#e6dccb"


def plot_conj_on_plane():
    """图 8-2：一对共轭桶在复平面上的镜像。"""
    z = 1.5 + 1.0j
    zc = z.conjugate()

    fig, ax = plt.subplots(figsize=(6.8, 6.4), layout="constrained")
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax, lim=2.4)

    # 镜像虚线
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.plot([z.real, zc.real], [z.imag, zc.imag], color=TEAL, lw=1.2, ls=(0, (4, 3)), zorder=2)

    draw_arrow(ax, z, WAVE, r"$X[k]$", lw=2.4, offset=(0.1, 0.12))
    draw_arrow(ax, zc, TEAL, r"$X[N\!-\!k]=\overline{X[k]}$", lw=2.4, offset=(0.1, -0.28))

    ax.annotate(
        "关于实轴镜像",
        xy=(z.real, 0),
        xytext=(z.real + 0.55, 0.35),
        color=MUTED,
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0),
    )

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.62,
        0.18,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=TEAL,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.11,
        f"|X[k]| = |X[N−k]| ≈ {abs(z):.3g}\n"
        f"arg 相反：{np.rad2deg(np.angle(z)):.0f}° 与 {np.rad2deg(np.angle(zc)):.0f}°",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title("共轭 = 对实轴翻折（虚部变号）")
    save(fig, "ch08_conj_mirror.png")


def plot_precision_pitfall():
    """图 8-3：浮点残渣虚部 vs 清洗后。"""
    # 模拟「理论上纯实、数值上带 1e-16 虚部」
    dirty = np.array(
        [
            4.0 + 1.2e-16j,
            0.0 - 3.1e-16j,
            2.0 + 0.5j,
            2.0 - 0.5j + 8e-17j,
            1e-15 + 0j,
        ]
    )
    clean = np.array([tiny_cleanup(z) for z in dirty])
    labels = ["X[0]", "X[4]", "X[1]", "X[7]", "噪声"]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")

    ax = axes[0]
    finish(ax)
    xs = np.arange(len(dirty))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.scatter(xs, np.imag(dirty), color=WAVE, s=70, zorder=4, label="imag（原始）")
    for i, z in enumerate(dirty):
        ax.text(i, np.imag(z) + (2e-17 if np.imag(z) >= 0 else -4e-17), f"{np.imag(z):.1e}", ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("虚部")
    ax.set_title("浮点残渣：理论应为 0 的虚部")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    ax = axes[1]
    finish(ax)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.scatter(xs, np.imag(clean), color=TEAL, s=70, zorder=4)
    for i, z in enumerate(clean):
        ax.text(i, 0.02 if i % 2 == 0 else -0.08, f"{z.imag:g}", ha="center", fontsize=10, color=TEAL)
    # 标出真正保留的虚部
    ax.scatter([2, 3], [clean[2].imag, clean[3].imag], color=WAVE, s=90, zorder=5)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("虚部（清洗后）")
    ax.set_title(r"习惯：|Im| < $10^{-12}$ 就当 0")
    ax.set_ylim(-0.7, 0.7)

    fig.suptitle("数值精度：别把 1e−16 当成「真有虚部」", color=INK, fontsize=13)
    save(fig, "ch08_precision.png")


def plot_three_threads():
    """图 8-4：三条主线回顾示意。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), layout="constrained")

    # 主线 1：复平面点
    ax = axes[0]
    setup_plane(ax, lim=2.4)
    draw_axes_labels(ax, lim=2.2)
    z = 1.4 + 0.9j
    draw_arrow(ax, z, WAVE, r"$a+bi$", lw=2.3)
    ax.set_title("① 会认、会算\n第 0–3 篇")
    ax.text(0.5, -0.18, "复平面 · 四则 · 极式", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    # 主线 2：旋转 + 相量
    ax = axes[1]
    setup_plane(ax, lim=2.4)
    draw_axes_labels(ax, lim=2.2)
    z0 = 1.6 + 0.2j
    zp = rotate_complex(z0, np.deg2rad(50))
    draw_arrow(ax, z0, MUTED, "z", lw=1.8, offset=(0.08, -0.22))
    draw_arrow(ax, zp, WAVE, "z′", lw=2.3)
    p = phasor(1.3, 35)
    draw_arrow(ax, p, TEAL, "相量", lw=1.8, offset=(-0.55, 0.12))
    ax.set_title("② 会转、会表示波\n第 4–6 篇")
    ax.text(0.5, -0.18, "欧拉 · 旋转 · 相量", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    # 主线 3：频谱桶
    ax = axes[2]
    finish(ax)
    ks = np.arange(8)
    mags = np.array([0.2, 1.6, 0.3, 0.15, 0.1, 0.15, 0.3, 1.6])
    colors = [WAVE if k in (1, 7) else TEAL for k in ks]
    ax.bar(ks, mags, color=colors, width=0.7, zorder=3, edgecolor="white")
    ax.set_xlabel("桶 k")
    ax.set_ylabel("|X[k]|")
    ax.set_xticks(ks)
    ax.set_title("③ 接到工程\n第 7–8 篇")
    ax.text(0.5, -0.18, "频谱复数 · 习惯坑", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    fig.suptitle("三条主线收束：认数 → 旋转/相量 → 频谱与习惯", color=INK, fontsize=13)
    save(fig, "ch08_three_threads.png")


def plot_mine():
    """「改这里」综合图：旋转 + 相量 + 频谱桶读数。"""
    theta = np.deg2rad(MY_THETA_DEG)
    z = as_c(MY_POINT)
    zp = rotate_complex(z, theta)
    ph = phasor(MY_AMP, MY_PHASE_DEG)
    mag, ang = bucket_mag_phase(MY_BUCKET_RE, MY_BUCKET_IM)
    bucket = complex(MY_BUCKET_RE, MY_BUCKET_IM)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.4), layout="constrained")

    # 左：旋转
    ax = axes[0]
    lim = max(2.8, abs(z) * 1.35, abs(zp) * 1.35)
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.9)
    draw_arrow(ax, z, MUTED, "z", lw=1.8, offset=(0.08, -0.22))
    draw_arrow(ax, zp, WAVE, "z′", lw=2.4)
    ax.set_title(f"旋转 θ={MY_THETA_DEG:g}°")

    # 中：相量
    ax = axes[1]
    lim2 = max(2.2, abs(ph) * 1.4, 1.5)
    setup_plane(ax, lim=lim2)
    draw_axes_labels(ax, lim=lim2 * 0.9)
    draw_arrow(ax, ph, TEAL, f"{MY_AMP:g}∠{MY_PHASE_DEG:g}°", lw=2.4)
    # 小正弦示意（右侧 inset 感）
    t = np.linspace(0, 2 * np.pi, 200)
    y = MY_AMP * np.cos(t + np.deg2rad(MY_PHASE_DEG))
    ax2 = ax.inset_axes([0.55, 0.55, 0.42, 0.38])
    ax2.plot(t, y, color=WAVE, lw=1.5)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("同频正弦", fontsize=9, color=MUTED)
    for spine in ax2.spines.values():
        spine.set_color(GRID_COLOR())
    ax.set_title("相量")

    # 右：频谱桶
    ax = axes[2]
    lim3 = max(2.2, mag * 1.4, 1.5)
    setup_plane(ax, lim=lim3)
    draw_axes_labels(ax, lim=lim3 * 0.9)
    draw_arrow(ax, bucket, WAVE, "桶", lw=2.4)
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.72,
        0.2,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.05,
        0.12,
        f"|X|≈{mag:.3g}\narg≈{ang:.1f}°",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title("频谱桶读数")

    fig.suptitle("你的综合练习台（改这里）", color=INK, fontsize=13)
    save(fig, "ch08_my_lab.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 共轭对称：实序列 FFT
    N = 8
    n = np.arange(N)
    x = np.cos(2 * np.pi * 1 * n / N + np.deg2rad(40.0))
    if not np.isrealobj(x):
        raise SystemExit("自检失败：演示信号应为实数")
    X = np.fft.fft(x)
    for k in range(1, N // 2):
        if abs(X[N - k] - np.conj(X[k])) > 1e-10:
            raise SystemExit(f"自检失败：共轭对称破损 k={k}")

    # 旋转不改模长
    z = as_c(MY_POINT)
    zp = rotate_complex(z, np.deg2rad(MY_THETA_DEG))
    if abs(abs(z) - abs(zp)) > 1e-12:
        raise SystemExit("自检失败：旋转改变了模长")

    # 相量模长 = 振幅
    ph = phasor(MY_AMP, MY_PHASE_DEG)
    if abs(abs(ph) - abs(MY_AMP)) > 1e-12:
        raise SystemExit("自检失败：相量模长 ≠ 振幅")

    # 桶读数
    mag, ang = bucket_mag_phase(MY_BUCKET_RE, MY_BUCKET_IM)
    expect = complex(MY_BUCKET_RE, MY_BUCKET_IM)
    if abs(mag - abs(expect)) > 1e-12:
        raise SystemExit("自检失败：桶幅度不对")
    if abs(np.deg2rad(ang) - np.angle(expect)) > 1e-12:
        raise SystemExit("自检失败：桶相位不对")

    # 精度清洗
    dirty = 3.0 + 1e-15j
    cleaned = tiny_cleanup(dirty, tol=1e-12)
    if cleaned != 3.0 + 0j:
        raise SystemExit(f"自检失败：清洗未生效 {cleaned}")
    keep = 0.5 + 0.25j
    if tiny_cleanup(keep) != keep:
        raise SystemExit("自检失败：误清洗了真虚部")

    # 共轭镜像
    w = 1.2 - 0.7j
    if w.conjugate() != complex(w.real, -w.imag):
        raise SystemExit("自检失败：共轭定义")

    print("自检通过")


def main():
    use_style()
    self_check()
    plot_conjugate_symmetry()
    plot_conj_on_plane()
    plot_precision_pitfall()
    plot_three_threads()
    plot_mine()
    print(
        "课文对照图：ch08_conjugate_symmetry.png、ch08_conj_mirror.png、"
        "ch08_precision.png、ch08_three_threads.png"
    )
    print("你的图：ch08_my_lab.png（只跟随文件顶部的 MY_* 参数）")


if __name__ == "__main__":
    main()
