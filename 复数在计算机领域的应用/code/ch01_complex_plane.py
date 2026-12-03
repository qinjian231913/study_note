"""第 1 篇：复平面——横实纵虚。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch01_complex_plane.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_complex_plane.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch01_my_point.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch01_my_point.png
MY_A = 2.0  # 实部 a（横轴）
MY_B = 1.5  # 虚部 b（纵轴）；复数 = a + b i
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
    ax.set_xlabel("实轴（Re）")
    ax.set_ylabel("虚轴（Im）")


def draw_axis_names(ax, lim=3.0):
    ax.text(lim * 0.92, 0.12, "实", color=MUTED, fontsize=11)
    ax.text(0.12, lim * 0.92, "虚", color=MUTED, fontsize=11)
    ax.text(-0.28, -0.28, "O", color=MUTED, fontsize=11)


def draw_complex_arrow(ax, a, b, color, label, lw=2.2, zorder=4):
    ax.plot([0, a], [0, b], color=color, lw=lw, zorder=zorder)
    ax.scatter([a], [b], s=56, color=color, zorder=zorder + 1, edgecolors="white", linewidths=0.8)
    ax.annotate(
        "",
        xy=(a, b),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
        zorder=zorder,
    )
    ax.text(a + 0.1, b + 0.12, label, color=color, fontsize=11, zorder=zorder + 2)


def plot_point_on_plane():
    """图 1-1：a+bi 就是平面上的一个点。"""
    a, b = 2.0, 1.5
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=3.2)
    draw_axis_names(ax, lim=3.0)

    # 到实轴、虚轴的投影虚线
    ax.plot([a, a], [0, b], color=TEAL, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.plot([0, a], [b, b], color=TEAL, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.scatter([a], [0], s=36, color=TEAL, zorder=3)
    ax.scatter([0], [b], s=36, color=TEAL, zorder=3)
    ax.text(a, -0.35, f"a = {a:g}", color=TEAL, ha="center", fontsize=11)
    ax.text(-0.55, b, f"b = {b:g}", color=TEAL, va="center", ha="right", fontsize=11)

    draw_complex_arrow(ax, a, b, WAVE, f"z = {a:g} + {b:g}i", lw=2.4)

    ax.set_title("复平面：一个复数 = 一个点")
    save(fig, "ch01_point_on_plane.png")


def plot_real_imag():
    """图 1-2：实部、虚部是两条「坐标读数」。"""
    a, b = 1.8, -1.2
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=3.0)
    draw_axis_names(ax, lim=2.8)

    draw_complex_arrow(ax, a, b, WAVE, "z", lw=2.4)

    # 实部：沿着实轴的橙色段
    ax.annotate(
        "",
        xy=(a, 0),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.0, mutation_scale=12),
        zorder=5,
    )
    ax.text(a / 2, 0.28, "实部 Re(z) = a", color=WAVE, ha="center", fontsize=11)

    # 虚部：沿着虚轴的青色段
    ax.annotate(
        "",
        xy=(0, b),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.0, mutation_scale=12),
        zorder=5,
    )
    ax.text(0.35, b / 2, "虚部 Im(z) = b", color=TEAL, va="center", fontsize=11)

    # 投影虚线
    ax.plot([a, a], [0, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.plot([0, a], [b, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)

    ax.text(
        1.1,
        -2.4,
        f"这里 z = {a:g} + ({b:g})i\n"
        f"Re(z) = {a:g}，Im(z) = {b:g}",
        color=INK,
        fontsize=12,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffdf8", edgecolor=GRID_SAFE, linewidth=1.0),
    )

    ax.set_title("实部管左右，虚部管上下")
    save(fig, "ch01_real_imag.png")


# finish() 用的 GRID 颜色，避免循环导入时硬编码
GRID_SAFE = "#e6dccb"


def plot_conjugate():
    """图 1-3：共轭 = 对实轴做镜面反射。"""
    a, b = 2.0, 1.6
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=3.2)
    draw_axis_names(ax, lim=3.0)

    draw_complex_arrow(ax, a, b, WAVE, f"z = {a:g} + {b:g}i", lw=2.4)
    draw_complex_arrow(ax, a, -b, TEAL, f"共轭 = {a:g} − {b:g}i", lw=2.2)

    # 镜面：实轴加粗提示
    ax.axhline(0, color=WAVE, lw=1.6, alpha=0.35, zorder=1)
    # 竖直连线表示「翻到对面」
    ax.plot([a, a], [b, -b], color=MUTED, lw=1.2, ls=(0, (4, 2)), zorder=2)
    ax.annotate(
        "对实轴反射",
        xy=(a + 0.05, 0),
        xytext=(a + 0.85, 0.55),
        color=MUTED,
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2),
    )

    ax.text(
        -2.6,
        -2.6,
        "共轭：实部不变，虚部变号\n"
        "几何上 = 以实轴为镜子翻过去",
        color=INK,
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffdf8", edgecolor=TEAL, linewidth=1.1),
    )
    ax.set_title("共轭：上下对折")
    save(fig, "ch01_conjugate.png")


def plot_i_powers():
    """图 1-4：乘一次 i 就逆时针转 90°；所以 i² = −1。"""
    fig, ax = plt.subplots(figsize=(7.4, 6.8), layout="constrained")
    setup_plane(ax, lim=2.6)
    draw_axis_names(ax, lim=2.4)

    points = [
        (1.0, 0.0, "1", "i⁰ = 1"),
        (0.0, 1.0, "i", "i¹ = i"),
        (-1.0, 0.0, "−1", "i² = −1"),
        (0.0, -1.0, "−i", "i³ = −i"),
    ]
    colors = [MUTED, TEAL, WAVE, TEAL]
    for (x, y, short, _), color in zip(points, colors):
        ax.scatter([x], [y], s=90, color=color, zorder=5, edgecolors="white", linewidths=1.0)
        ax.plot([0, x], [0, y], color=color, lw=1.8, zorder=3)
        ax.text(x * 1.18 - 0.05, y * 1.18 + 0.08, short, color=color, fontsize=14, fontweight="bold")

    # 逆时针弧：1 → i → −1
    theta = np.linspace(0, np.pi, 80)
    r = 0.55
    ax.plot(r * np.cos(theta), r * np.sin(theta), color=TEAL, lw=1.6, ls=(0, (4, 2)), zorder=2)
    mid = np.pi / 2
    ax.annotate(
        "",
        xy=(r * np.cos(mid + 0.25), r * np.sin(mid + 0.25)),
        xytext=(r * np.cos(mid - 0.25), r * np.sin(mid - 0.25)),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=11),
    )
    ax.text(0.7, 0.7, "×i\n转 90°", color=TEAL, fontsize=11, ha="center")

    ax.text(
        0.0,
        -2.25,
        "从 1 连乘两次 i：先到 i，再到 −1。\n所以 i² = −1 不是魔法，是「转两下」的结果。",
        color=INK,
        fontsize=11,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffdf8", edgecolor=WAVE, linewidth=1.1),
    )
    ax.set_title("虚数单位 i：每次乘 i，逆时针转 90°")
    save(fig, "ch01_i_powers.png")


def plot_mine():
    """「改这里」只影响这一张。"""
    a = float(MY_A)
    b = float(MY_B)
    lim = max(3.0, abs(a) + 0.8, abs(b) + 0.8)

    fig, ax = plt.subplots(figsize=(7.0, 6.6), layout="constrained")
    setup_plane(ax, lim=lim)
    draw_axis_names(ax, lim=lim * 0.92)

    draw_complex_arrow(ax, a, b, WAVE, f"z = {a:g} + {b:g}i", lw=2.4)
    draw_complex_arrow(ax, a, -b, TEAL, f"共轭 = {a:g} + ({-b:g})i", lw=1.8)
    ax.plot([a, a], [0, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.plot([0, a], [b, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)

    ax.set_title(f"你的复数：a = {a:g}，b = {b:g}")
    save(fig, "ch01_my_point.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 基本拆分
    z = complex(MY_A, MY_B)
    if abs(z.real - MY_A) > 1e-12 or abs(z.imag - MY_B) > 1e-12:
        raise SystemExit("自检失败：实部/虚部拆分不对")

    # 共轭
    conj = z.conjugate()
    if abs(conj.real - MY_A) > 1e-12 or abs(conj.imag - (-MY_B)) > 1e-12:
        raise SystemExit(f"自检失败：共轭应为 a−bi，得到 {conj}")

    # i² = −1
    i = 1j
    if abs(i * i - (-1 + 0j)) > 1e-12:
        raise SystemExit(f"自检失败：i² 应为 −1，得到 {i * i}")

    # 乘 i 转 90°：1 → i → −1 → −i → 1
    seq = [1 + 0j]
    for _ in range(4):
        seq.append(seq[-1] * 1j)
    expected = [1 + 0j, 1j, -1 + 0j, -1j, 1 + 0j]
    for got, want in zip(seq, expected):
        if abs(got - want) > 1e-12:
            raise SystemExit(f"自检失败：乘 i 序列期望 {want}，得到 {got}")

    # 课文固定点
    demo = 2 + 1.5j
    if abs(demo.real - 2.0) > 1e-12 or abs(demo.imag - 1.5) > 1e-12:
        raise SystemExit("自检失败：演示点 2+1.5i 拆分错误")

    print("自检通过")


def main():
    use_style()
    self_check()
    plot_point_on_plane()
    plot_real_imag()
    plot_conjugate()
    plot_i_powers()
    plot_mine()
    print(
        "课文对照图：ch01_point_on_plane.png、ch01_real_imag.png、"
        "ch01_conjugate.png、ch01_i_powers.png"
    )
    print("你的图：ch01_my_point.png（只跟随文件顶部的 MY_A / MY_B）")


if __name__ == "__main__":
    main()
