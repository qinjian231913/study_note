"""第 9 篇：镜片畸变和内容投影是两件事。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch09_lens.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch09_my_k.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style  # finish 给带坐标轴的图用

# ===== 改这里 =====
# 只影响 ch09_my_k.png。课文里的 k=0 与 k=0.3、1920 / 2496 / 2560 不看这个数。
MY_K = 0.3  # 桶形系数。0 是直线，越大边上越鼓。建议 0～0.6
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SCREEN = 1920
MARGIN_LO = 1.0
MARGIN_HI = 1.3
OVER = 2560


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def barrel(x, y, k):
    """桶形把点从中心往外推。k=0 时点不动。"""
    r2 = x * x + y * y
    scale = 1.0 + k * r2
    return x * scale, y * scale


def approx_undistort(xp, yp, k):
    """校正网格的一阶示意：希望看到 (x', y') 时，到更靠里的地方去采。

    这不是严格反函数。正文用 (0.8, 0) 说明它回不到原来的 0.8。
    """
    rp2 = xp * xp + yp * yp
    scale = 1.0 + k * rp2
    return xp / scale, yp / scale


def self_check():
    """锁住桶形例子、k=0 不动、眼缓冲 1.0～1.3、2560 过线。"""
    xp, yp = barrel(0.8, 0.0, 0.3)
    assert abs(xp - 0.9536) < 1e-12
    assert abs(yp - 0.0) < 1e-12

    r2 = 0.8 * 0.8
    assert abs(r2 - 0.64) < 1e-12
    assert abs(0.8 * (1 + 0.3 * 0.64) - 0.9536) < 1e-12

    x0, y0 = barrel(0.8, 0.0, 0.0)
    assert x0 == 0.8
    assert y0 == 0.0

    assert 1920 * 1.3 == 2496
    assert 2560 / 1920 > 1.3
    assert abs(2560 / 1920 - 1.3333333333333333) < 1e-12

    back, _ = approx_undistort(xp, yp, 0.3)
    assert back < 0.8
    assert abs(back - 0.7492) < 5e-4

    print("自检通过")


def _grid_lines(n=9, samples=80):
    """从 -1 到 1 的横竖直线。每条线拆成很多点，方便弯出去。"""
    ticks = np.linspace(-1.0, 1.0, n)
    t = np.linspace(-1.0, 1.0, samples)
    verts = [(np.full_like(t, x), t) for x in ticks]
    hors = [(t, np.full_like(t, y)) for y in ticks]
    return verts, hors


def _draw_grid(ax, k, color, title, footnote=True):
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.62, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13, color=INK, pad=8)

    frame = FancyBboxPatch(
        (-1.12, -1.12),
        2.24,
        2.24,
        boxstyle="square,pad=0",
        facecolor="#fffdf8",
        edgecolor="#e6dccb",
        lw=1.2,
        zorder=1,
    )
    ax.add_patch(frame)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#e6dccb", lw=1.0, zorder=2))

    verts, hors = _grid_lines()
    for xs, ys in verts + hors:
        px, py = barrel(xs, ys, k)
        ax.plot(px, py, color=color, lw=1.35, zorder=3)

    ax.plot([-1.05, 1.05], [0, 0], color=MUTED, lw=0.6, zorder=2)
    ax.plot([0, 0], [-1.05, 1.05], color=MUTED, lw=0.6, zorder=2)

    x, y = 0.8, 0.0
    xp, yp = barrel(x, y, k)
    ax.add_patch(Circle((xp, yp), 0.045, facecolor=WAVE, edgecolor=INK, lw=0.7, zorder=5))
    if footnote:
        ax.text(
            0,
            -1.48,
            f"点 (0.8, 0) 推到 ({xp:.4f}, {yp:.0f})",
            ha="center",
            fontsize=10,
            color=WAVE,
            zorder=6,
        )


def plot_barrel():
    """图 9-1：k=0 直格子，k=0.3 桶肚。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.6), layout="constrained")
    fig.suptitle("镜片把直线弯成桶肚：中间还算直，越靠边越往外鼓", fontsize=15, color=INK)
    _draw_grid(axes[0], 0.0, TEAL, "k = 0　希望眼睛看到的")
    _draw_grid(axes[1], 0.3, WAVE, "k = 0.3　镜片推出去之后")
    save_fig(fig, "ch09_barrel.png")


def plot_margin():
    """图 9-2：1920 到 2496 是余量，2560 过了 1.3。"""
    fig, ax = plt.subplots(figsize=(11.2, 4.2), layout="constrained")
    ax.set_xlim(1750, 2720)
    ax.set_ylim(-0.85, 1.55)
    ax.axis("off")
    ax.set_title("眼缓冲相对 1920 屏：1.0～1.3 倍是余量，2560 刚过线", fontsize=15, color=INK)

    y = 0.35
    ax.plot([1800, 2680], [y, y], color="#cbbba6", lw=2.2, zorder=1)

    lo = SCREEN * MARGIN_LO
    hi = SCREEN * MARGIN_HI
    ax.add_patch(
        Rectangle(
            (lo, y - 0.12),
            hi - lo,
            0.24,
            facecolor="#e5f3f1",
            edgecolor=TEAL,
            lw=1.6,
            zorder=2,
        )
    )
    ax.text(
        (lo + hi) / 2,
        y + 0.42,
        "余量 1.0～1.3 倍（1920 → 2496）",
        ha="center",
        fontsize=12,
        color=TEAL,
    )

    marks = [
        (lo, "1920\n正好 1.0 倍", TEAL, 0.22),
        (hi, "2496\n正好 1.3 倍", TEAL, 0.22),
        (OVER, "2560\n÷1920≈1.333，过线", WAVE, -0.52),
    ]
    for x, label, color, ty in marks:
        ax.plot([x, x], [y - 0.18, y + 0.18], color=color, lw=2.4, zorder=4)
        ax.scatter([x], [y], s=42, color=color, edgecolors=INK, linewidths=0.6, zorder=5)
        va = "bottom" if ty > 0 else "top"
        ax.text(x, y + ty, label, ha="center", va=va, fontsize=11, color=color)

    ax.annotate(
        "",
        xy=(OVER, y - 0.22),
        xytext=(hi, y - 0.22),
        arrowprops=dict(arrowstyle="<->", color=WAVE, lw=1.4),
    )
    ax.text((hi + OVER) / 2, y - 0.38, "多出来看不见", ha="center", fontsize=10, color=WAVE)

    note = FancyBboxPatch(
        (1820, -0.78),
        860,
        0.28,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#f7f1e8",
        edgecolor="#e6dccb",
        lw=1.0,
        zorder=2,
    )
    ax.add_patch(note)
    ax.text(
        2250,
        -0.64,
        "这段余量是给镜片网格再采样留的，和片源是不是 8K 不是同一件事。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    save_fig(fig, "ch09_margin.png")


def plot_my_k():
    """图 9-3：只跟改这里的 k 走。"""
    k = float(MY_K)
    fig, ax = plt.subplots(figsize=(6.4, 6.6), layout="constrained")
    _draw_grid(ax, k, WAVE if k > 1e-9 else TEAL, f"改这里：k = {k:.2f}", footnote=False)
    xp, yp = barrel(0.8, 0.0, k)
    if abs(1.0 + k * (xp * xp + yp * yp)) > 1e-12:
        back, _ = approx_undistort(xp, yp, k)
    else:
        back = 0.8
    ax.set_ylim(-1.85, 1.55)
    ax.text(
        0,
        -1.68,
        f"点 (0.8, 0) → x' = {xp:.4f}。示意反查 ≈ {back:.4f}，回不到 0.8。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch09_my_k.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_barrel()
    plot_margin()
    plot_my_k()
    xp, yp = barrel(0.8, 0.0, 0.3)
    back, _ = approx_undistort(xp, yp, 0.3)
    print(f"k=0.3，点 (0.8, 0) → x'={xp:.4f}，示意反查 ≈ {back:.4f}")
    print(f"1920 × 1.0 = {int(1920 * 1.0)}，1920 × 1.3 = {int(1920 * 1.3)}")
    print(f"2560 ÷ 1920 = {2560 / 1920:.4f}，大于 1.3")
    self_check()


if __name__ == "__main__":
    main()
