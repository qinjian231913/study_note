"""第 2 篇：每度多少像素。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch02_ppd.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch02_my_density.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch, Rectangle, Wedge

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch02_my_density.png。课文里的 60°/120°、1000/2200/2560、1920 与 90° 不看这三个数。
MY_PIXELS = 1920  # 沿角度铺开的像素个数
MY_DEGREES = 90.0  # 这些像素盖住的角度（度）
MY_SCREEN_PPD = 16.8  # 屏幕每度像素。16.8 对应 1920 宽的屏、90° 透视、只看中心
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 课文锁死的例子。和 AGENT_CHAPTER_GUIDE 一致，不要在图里改成另一套。
EXAMPLE_WIDTH = 1920
EXAMPLE_FOV = 90.0


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def uniform_ppd(pixels, degrees):
    """沿角度铺匀：像素/度 = 像素数 / 度数。"""
    return pixels / degrees


def focal_length_px(width, fov_deg):
    """透视焦距（像素）。f = (宽 / 2) / tan(视场 / 2)。"""
    half_width = width / 2.0
    half_fov = np.deg2rad(fov_deg / 2.0)
    return half_width / np.tan(half_fov)


def center_ppd(focal_px):
    """只看透视画面中心。1° = π/180 弧度，中心附近长度约 f × 弧度。"""
    return focal_px * np.pi / 180.0


def judge_ratio(ratio):
    """片源像素/度 ÷ 屏幕像素/度。

    小于 1：放大。片源更稀，贴到屏幕上要被拉大。
    1 到 1.3（含两端）：对齐。多出来的一点留给滤波和镜片再采样。
    大于 1.3：缩小浪费。
    1.3 留 1e-9 的缝，避免 13/10 这种小数刚好翻到线外。
    """
    if ratio < 1.0:
        return "放大"
    if ratio <= 1.3 + 1e-9:
        return "对齐"
    return "缩小浪费"


def judge_pixels(src_px, screen_px):
    """同一窗口里比像素个数。1.3 倍写成 13/10，用整数交叉相乘，不碰小数。"""
    if src_px * 10 < screen_px * 10:
        return "放大"
    if src_px * 10 <= screen_px * 13:
        return "对齐"
    return "缩小浪费"


def verdict_color(kind):
    if kind == "对齐":
        return TEAL
    return WAVE


def self_check():
    """锁住本篇要用的数，和三种判语的切口。"""
    even = uniform_ppd(EXAMPLE_WIDTH, EXAMPLE_FOV)
    assert abs(even - (1920 / 90)) < 1e-12
    assert abs(even - 21.333333333333332) < 1e-9

    # 图 2-1：同一批 1920 像素，60° 与 120°。度数翻倍，像素/度减半。
    assert abs(uniform_ppd(1920, 60) - 32.0) < 1e-12
    assert abs(uniform_ppd(1920, 120) - 16.0) < 1e-12

    focal = focal_length_px(EXAMPLE_WIDTH, EXAMPLE_FOV)
    focal_direct = (1920 / 2) / np.tan(np.deg2rad(45.0))
    assert abs(focal - focal_direct) < 1e-12
    assert abs(focal - 960.0) < 1e-6

    center = center_ppd(focal)
    center_direct = 960.0 * np.pi / 180.0
    assert abs(center - center_direct) < 1e-12
    assert abs(center - 16.75516081914556) < 1e-9

    # 90° 时，铺匀 / 中心 = 4/π。中心更稀，因为边缘被拉长。
    assert center < even
    assert abs(even / center - 4.0 / np.pi) < 1e-12

    # 同一块 1920 屏，视场变宽，中心像素/度变小。指南里的约数：14.1 与 11.7。
    center_100 = center_ppd(focal_length_px(1920, 100))
    center_110 = center_ppd(focal_length_px(1920, 110))
    assert abs(center_100 - 14.1) < 0.05
    assert abs(center_110 - 11.7) < 0.05
    assert center_110 < center_100 < center

    # 比值切口：<1 放大，1～1.3 对齐，>1.3 缩小浪费。
    assert judge_ratio(0.52) == "放大"
    assert judge_ratio(0.999) == "放大"
    assert judge_ratio(1.0) == "对齐"
    assert judge_ratio(1.15) == "对齐"
    assert judge_ratio(1.3) == "对齐"
    assert judge_ratio(1.3 + 1e-6) == "缩小浪费"
    assert judge_ratio(2.0) == "缩小浪费"
    assert judge_ratio(even / center) == "对齐"
    assert judge_ratio(even / 16.8) == "对齐"

    # 图 2-2 用的三个整数例子，和上一篇 1000 / 2200 / 2560 对得上。
    assert judge_pixels(1000, 1920) == "放大"
    assert judge_pixels(1920, 1920) == "对齐"
    assert judge_pixels(2200, 1920) == "对齐"
    assert judge_pixels(2496, 1920) == "对齐"  # 正好 1.3 倍
    assert judge_pixels(2560, 1920) == "缩小浪费"
    assert judge_ratio(1000 / 1920) == "放大"
    assert judge_ratio(2200 / 1920) == "对齐"
    assert judge_ratio(2560 / 1920) == "缩小浪费"

    print(f"铺匀 1920/90 = {even:.6f}")
    print(f"f = {focal:.6f}")
    print(f"中心像素/度 = {center:.6f}")
    print(f"100° 中心 ≈ {center_100:.2f}，110° 中心 ≈ {center_110:.2f}")
    print("自检通过")


def _draw_fan(ax, degrees, color):
    """把 1920 个像素收成 24 格，画在张开的扇形上。格越宽，每度越稀。"""
    half = degrees / 2.0
    bins = 24
    edges = np.linspace(-half, half, bins + 1)
    for i, (v0, v1) in enumerate(zip(edges[:-1], edges[1:])):
        theta_right = 90.0 - v1
        theta_left = 90.0 - v0
        ax.add_patch(
            Wedge(
                (0, 0),
                1.08,
                theta_right,
                theta_left,
                width=0.36,
                facecolor=color,
                alpha=0.82 if i % 2 == 0 else 0.4,
                edgecolor=PAPER,
                lw=0.7,
            )
        )
    for v in (-half, half):
        rad = np.deg2rad(v)
        ax.plot(
            [0, 1.08 * np.sin(rad)],
            [0, 1.08 * np.cos(rad)],
            color=INK,
            lw=1.05,
            zorder=4,
        )
    ax.plot(0, 0, "o", color=INK, ms=7, zorder=5)
    ax.text(0.02, -0.18, "眼睛", ha="left", va="top", fontsize=10, color=MUTED)
    for v in np.linspace(-half, half, 5):
        rad = np.deg2rad(v)
        ax.text(
            1.28 * np.sin(rad),
            1.28 * np.cos(rad),
            f"{v:.0f}°",
            ha="center",
            va="center",
            fontsize=9,
            color=MUTED,
        )
    ax.text(0, 0.52, "每格 80 像素\n共 24 格", ha="center", va="center", fontsize=10, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-0.42, 1.58)


def _draw_one_degree(ax, ppd, color):
    """固定宽度代表 1°。格子个数按像素/度来，越密格子越瘦。"""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0.18),
            1,
            0.64,
            boxstyle="square,pad=0",
            facecolor="#f7f1e8",
            edgecolor="#e3d9c8",
            lw=0.8,
        )
    )
    if ppd >= 70:
        ax.add_patch(Rectangle((0.01, 0.24), 0.98, 0.52, facecolor=color, alpha=0.8, edgecolor="none"))
        ax.text(0.5, 0.5, f"{ppd:.1f} 像素挤在这 1°", ha="center", va="center", color=PAPER, fontsize=11)
        return
    full = int(np.floor(ppd + 1e-9))
    frac = ppd - full
    span = ppd if ppd > 1e-9 else 1.0

    def brick(index, units, alpha):
        if units <= 1e-6:
            return
        x = index / span
        width = units / span * 0.9
        ax.add_patch(
            Rectangle(
                (x + 0.004, 0.26),
                max(width, 0.004),
                0.48,
                facecolor=color,
                edgecolor=PAPER,
                lw=0.6,
                alpha=alpha,
            )
        )

    for i in range(full):
        brick(i, 1.0, 0.92 if i % 2 == 0 else 0.48)
    if frac > 0.03:
        brick(full, frac, 0.32)


def plot_spread():
    """图 2-1：同一批 1920 像素，铺在 60° 和 120° 上。"""
    pixels = 1920
    fig = plt.figure(figsize=(11.4, 6.5), layout="constrained")
    fig.suptitle("同一批 1920 个像素，铺开的角度一变，每度就变稀", fontsize=15, color=INK)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.35, 0.72])
    specs = (
        (0, 60.0, TEAL, "窄窗口"),
        (1, 120.0, WAVE, "宽窗口"),
    )
    for col, degrees, color, name in specs:
        ppd = uniform_ppd(pixels, degrees)
        ax = fig.add_subplot(grid[0, col])
        _draw_fan(ax, degrees, color)
        ax.set_title(f"{name}：{degrees:.0f}°　　{pixels} ÷ {degrees:.0f} = {ppd:.1f} 像素/度", color=color, fontsize=12)
        ax_bar = fig.add_subplot(grid[1, col])
        _draw_one_degree(ax_bar, ppd, color)
        ax_bar.set_title(f"把其中 1° 拉平：这一度里有 {ppd:.0f} 个像素", fontsize=11, color=INK)
    save_fig(fig, "ch02_spread.png")


def _count_bar(ax, y, n_cells, color):
    """在同一段宽度里画 n_cells 格。格越少，每一格越宽。"""
    width = 10.0
    cell = width / n_cells
    for i in range(n_cells):
        ax.add_patch(
            Rectangle(
                (i * cell, y),
                cell * 0.88,
                0.52,
                facecolor=color,
                edgecolor=PAPER,
                lw=0.35,
                alpha=0.92 if i % 2 == 0 else 0.45,
            )
        )


def plot_three():
    """图 2-2：同一窗口里，片源像素和 1920 屏幕像素相除。"""
    screen = 1920
    # 每格 40 个像素，三个分子都能整除，疏密和真实个数成比例。
    cell_px = 40
    cases = (
        (1000, "像 1000 宽的图拉到 1920，中间的颜色是算出来的。"),
        (2200, "略多于屏幕。这一小段留给滤波和镜片再采样。"),
        (2560, "刚刚超过 1.3 倍。多出来的细节屏幕装不下。"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.8), layout="constrained")
    fig.suptitle("比值 = 窗口里的片源像素 ÷ 屏幕像素　　切口在 1 和 1.3", fontsize=14, color=INK)
    for ax, (src, note) in zip(axes, cases):
        kind = judge_pixels(src, screen)
        ratio = src / screen
        color = verdict_color(kind)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3.55)
        ax.axis("off")
        ax.set_title(f"{kind}　　比值 {ratio:.2f}", color=color, fontsize=13)
        ax.text(0, 3.15, f"片源 {src} 像素", color=WAVE, fontsize=11, va="top")
        _count_bar(ax, 2.35, src // cell_px, WAVE)
        ax.text(0, 2.05, f"屏幕 {screen} 像素", color=TEAL, fontsize=11, va="top")
        _count_bar(ax, 1.25, screen // cell_px, TEAL)
        ax.text(0, 0.95, note, color=INK, fontsize=10, va="top")
        ax.text(0, 0.15, "上下两条一样长，代表同一个窗口。格越宽，这一侧越稀。", color=MUTED, fontsize=8.5)
    save_fig(fig, "ch02_three.png")


def plot_center():
    """图 2-3：1920 宽、90° 视场。铺匀 21.3，透视中心约 16.8。"""
    even = uniform_ppd(EXAMPLE_WIDTH, EXAMPLE_FOV)
    focal = focal_length_px(EXAMPLE_WIDTH, EXAMPLE_FOV)
    center = center_ppd(focal)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.15),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.12, 1]},
    )

    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.85, 3.35)
    ax.set_ylim(-2.05, 2.25)
    ax.set_title("侧看透视：半宽 960，半角 45°")
    length = 1.5
    ax.plot(0, 0, "o", color=INK, ms=8, zorder=5)
    ax.text(-0.08, -0.02, "眼睛", ha="right", va="center", fontsize=10, color=MUTED)
    ax.plot([length, length], [-length, length], color=TEAL, lw=3.2, solid_capstyle="butt", zorder=3)
    ax.plot([0, length], [0, length], color=MUTED, lw=1.0)
    ax.plot([0, length], [0, -length], color=MUTED, lw=1.0)
    ax.plot([0, length], [0, 0], color=TEAL, lw=1.7, zorder=3)
    ax.add_patch(Arc((0, 0), 0.78, 0.78, angle=0, theta1=0, theta2=45, color=WAVE, lw=1.8))
    mid = np.deg2rad(24)
    ax.text(0.62 * np.cos(mid), 0.62 * np.sin(mid), "45°", color=WAVE, fontsize=11, ha="left", va="bottom")
    ax.annotate(
        "",
        xy=(length - 0.1, length * 0.92),
        xytext=(length - 0.1, 0.08),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0),
    )
    ax.text(length + 0.1, length * 0.55, "半宽\n960 像素", va="center", fontsize=10, color=INK)
    ax.text(length * 0.5, -0.2, "f = 960", color=TEAL, fontsize=12, ha="center")
    ax.text(length + 0.1, -0.28, "画面", color=TEAL, fontsize=10)
    ax.text(0.78, -0.55, "下边同样 45°", color=MUTED, fontsize=9, ha="left")
    ax.text(
        0.9,
        -1.82,
        "tan 45° = 1　　f = 960 / 1 = 960\n中心 1° = 960 × π/180 = 16.755 像素",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        linespacing=1.5,
    )

    ax = axes[1]
    bars = ax.bar([0, 1], [even, center], width=0.62, color=[WAVE, TEAL], zorder=3)
    ax.set_xticks([0, 1], ["沿角度铺匀\n1920 ÷ 90°", "透视中心\n960 × π/180"])
    ax.set_ylabel("像素/度")
    ax.set_ylim(0, 32)
    ax.set_title("同一张 1920×90° 的图")
    for rect, val in zip(bars, (even, center)):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.45,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK,
        )
    finish(ax)
    ax.text(
        0.5,
        -0.28,
        "中心 16.755，口头约 16.8。\n它比铺匀的 21.333 小：边缘被拉长，平均就被抬高。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    save_fig(fig, "ch02_center.png")


def _shared_span(ppd_a, ppd_b, degrees):
    """两条条带用同一段角度，疏密才能并排着看。不够密就多看几度。"""
    lowest = min(ppd_a, ppd_b)
    if lowest >= 4:
        return 1.0
    return min(float(degrees), max(1.0, 8.0 / max(lowest, 1e-6)))


def _draw_span_strip(ax, ppd, span, color):
    """一条横条代表 span 度，里面按像素/度画格子。"""
    count = ppd * span
    _draw_one_degree(ax, count, color)


def plot_mine():
    """改这里：只这一张跟着 MY_PIXELS / MY_DEGREES / MY_SCREEN_PPD 走。"""
    if MY_PIXELS <= 0 or MY_DEGREES <= 0 or MY_SCREEN_PPD <= 0:
        raise SystemExit("改这里的像素、度数、屏幕像素/度都要大于 0")

    ppd = uniform_ppd(MY_PIXELS, MY_DEGREES)
    ratio = ppd / MY_SCREEN_PPD
    kind = judge_ratio(ratio)
    color = verdict_color(kind)

    fig = plt.figure(figsize=(8.8, 6.2), layout="constrained")
    fig.suptitle(
        f"改这里：{MY_PIXELS:g} 像素 ÷ {MY_DEGREES:g}° = {ppd:.2f} 像素/度　　判语：{kind}",
        fontsize=13,
        color=color,
    )
    grid = fig.add_gridspec(3, 1, height_ratios=[1.15, 0.85, 0.85])

    ax = fig.add_subplot(grid[0])
    half = min(MY_DEGREES / 2.0, 80.0)
    # 扇形只负责把「这段角度有多宽」画出来。格子疏密看下面两排。
    outer = 1.02
    edges = np.linspace(-half, half, 19)
    for i, (v0, v1) in enumerate(zip(edges[:-1], edges[1:])):
        ax.add_patch(
            Wedge(
                (0, 0),
                outer,
                90.0 - v1,
                90.0 - v0,
                width=0.78,
                facecolor=color,
                alpha=0.78 if i % 2 == 0 else 0.36,
                edgecolor=PAPER,
                lw=0.6,
            )
        )
    for v in (-half, half):
        rad = np.deg2rad(v)
        ax.plot([0, outer * np.sin(rad)], [0, outer * np.cos(rad)], color=INK, lw=1.0, zorder=4)
    ax.plot(0, 0, "o", color=INK, ms=6, zorder=5)
    ax.text(0.06, -0.12, "眼睛", ha="left", va="top", fontsize=9, color=MUTED)
    ax.text(0, outer + 0.12, f"覆盖 {MY_DEGREES:g}°", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.32, 1.4)

    span = _shared_span(ppd, MY_SCREEN_PPD, MY_DEGREES)
    unit = "1°" if abs(span - 1) < 1e-6 else f"{span:.1f}°"

    ax_src = fig.add_subplot(grid[1])
    _draw_span_strip(ax_src, ppd, span, WAVE)
    ax_src.set_title(
        f"片源，沿角度铺匀：{MY_PIXELS:g} ÷ {MY_DEGREES:g}° = {ppd:.2f} 像素/度　　（下面是 {unit}）",
        fontsize=11,
        color=WAVE,
    )

    ax_scr = fig.add_subplot(grid[2])
    _draw_span_strip(ax_scr, MY_SCREEN_PPD, span, TEAL)
    ax_scr.set_title(
        f"屏幕目标：{MY_SCREEN_PPD:g} 像素/度　　比值 {ppd:.2f} ÷ {MY_SCREEN_PPD:g} = {ratio:.2f}　　{kind}",
        fontsize=11,
        color=color,
    )
    save_fig(fig, "ch02_my_density.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_spread()
    plot_three()
    plot_center()
    plot_mine()
    print("第 2 篇配图已生成。")


if __name__ == "__main__":
    main()
