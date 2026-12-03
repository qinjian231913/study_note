"""第 2 篇：加减乘除在复平面上长什么样。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch02_arithmetic.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch02_arithmetic.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch02_my_ops.png。
课文对照图按固定参数重画，方便和网页正文对得上。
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
# 只影响 assets/figures/ch02_my_ops.png
MY_Z = (2.0, 1.0)  # 复数 z = a + bi，写成 (a, b)
MY_W = (1.0, 1.5)  # 复数 w = c + di，写成 (c, d)
MY_OP = "mul"  # 可选："add" / "sub" / "mul" / "div"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def as_c(pair) -> complex:
    a, b = pair
    return complex(float(a), float(b))


def parts(z: complex):
    return float(z.real), float(z.imag)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=4.2):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实轴 a（横）")
    ax.set_ylabel("虚轴 b（纵）")


def draw_axes_labels(ax, lim=4.0):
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


def draw_segment(ax, p0, p1, color, lw=1.6, ls="--", zorder=3):
    x0, y0 = parts(p0) if isinstance(p0, complex) else (float(p0[0]), float(p0[1]))
    x1, y1 = parts(p1) if isinstance(p1, complex) else (float(p1[0]), float(p1[1]))
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=zorder)


def angle_deg(z: complex) -> float:
    return float(np.rad2deg(np.angle(z)))


def plot_add():
    """图 2-1：加法 = 向量首尾相接 / 平行四边形。"""
    z = 2 + 1j
    w = 1 + 2j
    s = z + w

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), layout="constrained")

    # 左：首尾相接
    ax = axes[0]
    setup_plane(ax, lim=4.5)
    draw_axes_labels(ax, lim=4.2)
    draw_arrow(ax, z, WAVE, "z = 2+i", lw=2.3, offset=(0.15, -0.35))
    # 从 z 的终点出发画 w
    ax.annotate(
        "",
        xy=(s.real, s.imag),
        xytext=(z.real, z.imag),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.1, mutation_scale=13),
        zorder=4,
    )
    ax.scatter([s.real], [s.imag], s=48, color=INK, zorder=6, edgecolors="white", linewidths=0.8)
    draw_arrow(ax, s, INK, "z+w = 3+3i", lw=2.4, offset=(0.15, 0.12))
    ax.text(
        (z.real + s.real) / 2 + 0.15,
        (z.imag + s.imag) / 2 - 0.25,
        "w = 1+2i\n（接到 z 尾巴）",
        color=TEAL,
        fontsize=10,
    )
    ax.set_title("首尾相接：先走 z，再走 w")

    # 右：平行四边形
    ax = axes[1]
    setup_plane(ax, lim=4.5)
    draw_axes_labels(ax, lim=4.2)
    draw_arrow(ax, z, WAVE, "z", lw=2.2, offset=(0.18, -0.28))
    draw_arrow(ax, w, TEAL, "w", lw=2.2, offset=(-0.55, 0.15))
    draw_arrow(ax, s, INK, "z+w", lw=2.5, offset=(0.15, 0.12))
    draw_segment(ax, z, s, MUTED, lw=1.2, ls=(0, (4, 3)))
    draw_segment(ax, w, s, MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.set_title("平行四边形：对角线就是和")

    fig.suptitle("复数加法 = 平面上的向量合成", color=INK, fontsize=14)
    save(fig, "ch02_add.png")


def plot_mul():
    """图 2-2：乘法 = 转角 + 缩放。"""
    z = 1.6 + 0.4j
    w = 1.0 + 1.0j  # 模长 √2、角 45°，缩放肉眼可见
    p = z * w

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=3.4)
    draw_axes_labels(ax, lim=3.1)

    draw_arrow(ax, z, MUTED, f"z（模 {abs(z):.2f}）", lw=1.9, offset=(0.12, -0.32))
    draw_arrow(ax, w, TEAL, f"w（模 {abs(w):.2f}）", lw=2.0, offset=(0.12, 0.12))
    draw_arrow(ax, p, WAVE, f"z·w（模 {abs(p):.2f}）", lw=2.5, offset=(0.1, 0.12))

    # 角度弧：z → z·w（相对原点的方位变化 ≈ arg(w)）
    r_arc = 1.15
    a0 = angle_deg(z)
    a1 = angle_deg(p)
    # 保证弧从 a0 走到 a1（逆时针）
    if a1 < a0:
        a1 += 360.0
    ax.add_patch(
        Arc(
            (0, 0),
            2 * r_arc,
            2 * r_arc,
            angle=0,
            theta1=a0,
            theta2=a1,
            color=TEAL,
            lw=1.6,
            ls=(0, (4, 2)),
            zorder=2,
        )
    )
    mid = np.deg2rad((a0 + a1) / 2)
    ax.text(
        r_arc * np.cos(mid) * 1.15,
        r_arc * np.sin(mid) * 1.15,
        f"+{angle_deg(w):.0f}°",
        color=TEAL,
        fontsize=11,
    )

    # 模长标注
    ax.text(
        -3.1,
        -3.05,
        f"|z·w| = |z|·|w| = {abs(z):.2f}×{abs(w):.2f} ≈ {abs(p):.2f}\n"
        f"arg(z·w) = arg(z)+arg(w)",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("乘法：把 z 的箭头「拧」一个角，再按 |w| 拉长/缩短")
    save(fig, "ch02_mul.png")


def plot_div():
    """图 2-3：除法 = 乘以倒数；倒数 = 翻转到共轭方向再缩放。"""
    z = 3 + 1j
    w = 1 + 1j
    inv = 1 / w
    q = z / w

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), layout="constrained")

    ax = axes[0]
    setup_plane(ax, lim=3.6)
    draw_axes_labels(ax, lim=3.3)
    draw_arrow(ax, w, TEAL, "w = 1+i", lw=2.2, offset=(0.12, 0.12))
    draw_arrow(ax, inv, WAVE, "1/w = 0.5−0.5i", lw=2.3, offset=(0.12, -0.35))
    # 共轭辅助虚线
    conj = w.conjugate()
    draw_segment(ax, 0j, conj, MUTED, lw=1.0, ls=(0, (2, 2)))
    ax.scatter([conj.real], [conj.imag], s=28, color=MUTED, zorder=5)
    ax.text(conj.real + 0.1, conj.imag + 0.1, "共轭", color=MUTED, fontsize=11)
    ax.set_title("倒数：方向翻到共轭一侧，再按 1/|w|² 缩放")

    ax = axes[1]
    setup_plane(ax, lim=4.2)
    draw_axes_labels(ax, lim=3.9)
    draw_arrow(ax, z, MUTED, "z = 3+i", lw=1.9, offset=(0.12, -0.3))
    draw_arrow(ax, inv, TEAL, "1/w", lw=1.8, offset=(0.15, -0.35))
    draw_arrow(ax, q, WAVE, "z/w = z·(1/w)", lw=2.5, offset=(0.12, 0.12))
    ax.set_title("除法：先求出 1/w，再对 z 做一次乘法")

    fig.suptitle("复数除法 = 乘以倒数", color=INK, fontsize=14)
    save(fig, "ch02_div.png")


def plot_mine():
    """「改这里」只影响这一张。"""
    z = as_c(MY_Z)
    w = as_c(MY_W)
    op = MY_OP.strip().lower()

    if op == "add":
        result = z + w
        title = "你的运算：z + w"
        hint = "向量首尾相接"
    elif op == "sub":
        result = z - w
        title = "你的运算：z − w"
        hint = "z 加上 (−w)"
    elif op == "mul":
        result = z * w
        title = "你的运算：z · w"
        hint = "转角 + 缩放"
    elif op == "div":
        if abs(w) < 1e-12:
            raise SystemExit("自检/改这里失败：MY_W 不能是 0（除法）")
        result = z / w
        title = "你的运算：z / w"
        hint = "乘以 1/w"
    else:
        raise SystemExit(f"MY_OP 只能是 add/sub/mul/div，收到：{MY_OP!r}")

    lim = max(3.2, abs(z), abs(w), abs(result), abs(z) + abs(w)) * 1.25
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)

    draw_arrow(ax, z, MUTED, f"z = {z.real:g}{z.imag:+g}i", lw=1.9, offset=(0.1, -0.28))
    draw_arrow(ax, w, TEAL, f"w = {w.real:g}{w.imag:+g}i", lw=1.9, offset=(0.1, 0.12))
    draw_arrow(
        ax,
        result,
        WAVE,
        f"结果 = {result.real:.3g}{result.imag:+.3g}i",
        lw=2.5,
        offset=(0.1, 0.12),
    )

    if op == "add":
        draw_segment(ax, z, result, MUTED, lw=1.1, ls=(0, (4, 3)))
        draw_segment(ax, w, result, MUTED, lw=1.1, ls=(0, (4, 3)))
    elif op == "sub":
        draw_arrow(ax, -w, "#8a7f70", "−w", lw=1.4, offset=(0.1, -0.25))
        draw_segment(ax, z, result, MUTED, lw=1.1, ls=(0, (4, 3)))

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.52,
        0.14,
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
        0.09,
        f"{hint}\n|结果|≈{abs(result):.3g}，arg≈{angle_deg(result):.1f}°",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title(title)
    save(fig, "ch02_my_ops.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    z = 1 + 2j
    w = 3 + 4j
    if z + w != 4 + 6j:
        raise SystemExit(f"自检失败：加法 {z}+{w} = {z + w}")
    if z - w != -2 - 2j:
        raise SystemExit(f"自检失败：减法 {z}-{w} = {z - w}")
    if z * w != -5 + 10j:
        raise SystemExit(f"自检失败：乘法 {z}*{w} = {z * w}")
    if 1j * 1j != -1 + 0j:
        raise SystemExit("自检失败：i·i 应为 −1")
    # 乘 i = 逆时针转 90°
    p = (2 + 0j) * 1j
    if abs(p - (0 + 2j)) > 1e-12:
        raise SystemExit(f"自检失败：2·i 应到 2i，得到 {p}")
    q = (1 + 1j) / (1 - 1j)
    if abs(q - 1j) > 1e-12:
        raise SystemExit(f"自检失败：(1+i)/(1−i) 应为 i，得到 {q}")
    inv = 1 / (1 + 1j)
    if abs(inv - (0.5 - 0.5j)) > 1e-12:
        raise SystemExit(f"自检失败：1/(1+i) 应为 0.5−0.5i，得到 {inv}")
    # 「改这里」参数也要能算出
    _ = as_c(MY_Z)
    ww = as_c(MY_W)
    if MY_OP.strip().lower() == "div" and abs(ww) < 1e-12:
        raise SystemExit("自检失败：MY_OP=div 时 MY_W 不能为 0")
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_add()
    plot_mul()
    plot_div()
    plot_mine()
    print("课文对照图：ch02_add.png、ch02_mul.png、ch02_div.png")
    print("你的图：ch02_my_ops.png（只跟随文件顶部的 MY_Z / MY_W / MY_OP）")


if __name__ == "__main__":
    main()
