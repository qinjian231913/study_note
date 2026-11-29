"""第 8 篇：畸变怎么处理，什么处理不了。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch08_resample.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch08_my_ray.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style  # finish 给带坐标轴的图用

# ===== 改这里 =====
# 只影响 ch08_my_ray.png。课文里的正前方 / 正东 / 北极例子不看这两个数。
MY_LON = 0.0  # 经度 λ（度）。-180 最左，0 正前方，180 最右
MY_LAT = 0.0  # 纬度 φ（度）。90 北极，0 赤道，-90 南极
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

ERP_W = 7680
ERP_H = 3840
STRIPE = np.array([0.0, 1.0, 0.0, 1.0])


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def erp_xy(lon_deg, lat_deg, width=ERP_W, height=ERP_H):
    """等距柱状图：经纬度 → 图上的像素坐标。

    横向：一圈 360° 铺满图宽。纵向：北极到南极 180° 铺满图高。
    北极 φ=90 落在 y=0，赤道 φ=0 落在 y=H/2。
    """
    x = (lon_deg + 180.0) / 360.0 * width
    y = (90.0 - lat_deg) / 180.0 * height
    return x, y


def expand_cells(arr):
    """每一格裂成两格：黑 → 黑黑，白 → 白白。"""
    return np.repeat(np.asarray(arr, dtype=float), 2)


def shrink_adjacent_average(expanded):
    """先跟右边邻居平均，再隔一个取一个，缩回原来的格数。

    滤波窗口骑在黑白交界上，于是四格都变成 0.5。
    """
    expanded = np.asarray(expanded, dtype=float)
    mixed = 0.5 * expanded + 0.5 * np.roll(expanded, -1)
    return mixed[1::2]


def self_check():
    """锁住换算和「多缩一次变灰」。"""
    assert (0 + 180) / 360 * 7680 == 3840
    assert (90 - 0) / 180 * 3840 == 1920
    assert (90 + 180) / 360 * 7680 == 5760
    assert (90 - 90) / 180 * 3840 == 0

    x, y = erp_xy(0, 0)
    assert abs(x - 3840) < 1e-12
    assert abs(y - 1920) < 1e-12
    x_east, y_east = erp_xy(90, 0)
    assert abs(x_east - 5760) < 1e-12
    assert abs(y_east - 1920) < 1e-12
    for lon in (-180, -90, 0, 90, 180):
        _, y_north = erp_xy(lon, 90)
        assert abs(y_north - 0.0) < 1e-12

    orig = STRIPE.copy()
    expanded = expand_cells(orig)
    assert list(expanded) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    gray = shrink_adjacent_average(expanded)
    assert gray.shape == (4,)
    assert np.allclose(gray, 0.5)
    assert not np.allclose(orig, 0.5)
    print("自检通过")


def _stripe_colors(values):
    colors = []
    for v in values:
        if v <= 0.05:
            colors.append("#1c1915")
        elif v >= 0.95:
            colors.append("#f4efe6")
        else:
            colors.append("#9aa0a0")
    return colors


def _draw_cells(ax, x0, y0, w, h, values, labels, title):
    n = len(values)
    cell_w = w / n
    colors = _stripe_colors(values)
    for i, (val, lab, col) in enumerate(zip(values, labels, colors)):
        rect = FancyBboxPatch(
            (x0 + i * cell_w + 0.04, y0),
            cell_w - 0.08,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=col,
            edgecolor=INK,
            lw=1.2,
            zorder=3,
        )
        ax.add_patch(rect)
        ink = "#f4efe6" if val <= 0.05 else INK
        ax.text(
            x0 + i * cell_w + cell_w / 2,
            y0 + h / 2,
            lab,
            ha="center",
            va="center",
            fontsize=12,
            color=ink,
            zorder=4,
        )
    ax.text(x0 + w / 2, y0 + h + 0.18, title, ha="center", va="bottom", fontsize=12, color=INK)


def plot_once():
    """图 8-1：左边射线直接采片源，右边先拉成大平面再缩到眼缓冲。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4), layout="constrained")
    fig.suptitle("采样只采一次：射线去问片源，不要先拉平再贴第二次", fontsize=15, color=INK)

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("只采一次（对）", fontsize=13, color=TEAL, pad=8)

    eye = Circle((1.4, 5.0), 0.42, facecolor="#fffdf8", edgecolor=INK, lw=1.6, zorder=4)
    ax.add_patch(eye)
    ax.add_patch(Circle((1.55, 5.08), 0.12, facecolor=INK, zorder=5))
    ax.text(1.4, 6.0, "眼睛", ha="center", fontsize=11, color=INK)

    theta = np.linspace(-0.55, 0.95, 40)
    sphere_x = 5.3 + 1.7 * np.cos(theta)
    sphere_y = 5.0 + 1.7 * np.sin(theta)
    ax.plot(sphere_x, sphere_y, color=TEAL, lw=2.2, zorder=3)
    ax.text(5.3, 7.15, "球面", ha="center", fontsize=11, color=TEAL)

    src = FancyBboxPatch(
        (7.55, 3.4),
        2.1,
        3.2,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#e5f3f1",
        edgecolor=TEAL,
        lw=1.6,
        zorder=2,
    )
    ax.add_patch(src)
    ax.text(8.6, 6.9, "片源", ha="center", fontsize=11, color=TEAL)
    ax.text(8.6, 5.0, "只问\n这一格", ha="center", va="center", fontsize=11, color=INK)

    ax.annotate(
        "",
        xy=(7.55, 5.0),
        xytext=(1.85, 5.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.0),
        zorder=6,
    )
    ax.text(4.4, 5.35, "一条射线", ha="center", fontsize=11, color=WAVE)
    ax.text(5.0, 1.35, "眼缓冲每一格：望向哪 → 经纬 → 片源坐标 → 采一次", ha="center", fontsize=10, color=INK)
    ax.text(5.0, 0.55, "细条还在", ha="center", fontsize=12, color=TEAL)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("先拉平再缩小（错）", fontsize=13, color=WAVE, pad=8)

    src = FancyBboxPatch(
        (0.35, 3.7),
        1.8,
        2.6,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#e5f3f1",
        edgecolor=TEAL,
        lw=1.4,
        zorder=2,
    )
    ax.add_patch(src)
    ax.text(1.25, 6.6, "片源", ha="center", fontsize=11, color=TEAL)

    big = FancyBboxPatch(
        (3.15, 2.4),
        3.5,
        5.2,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#fde8df",
        edgecolor=WAVE,
        lw=1.6,
        zorder=2,
    )
    ax.add_patch(big)
    ax.text(4.9, 7.95, "很大的平面图", ha="center", fontsize=11, color=WAVE)
    ax.text(4.9, 5.0, "多缩了\n一次", ha="center", va="center", fontsize=12, color=WAVE)

    small = FancyBboxPatch(
        (7.7, 3.9),
        1.9,
        2.2,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#f4efe6",
        edgecolor=INK,
        lw=1.4,
        zorder=2,
    )
    ax.add_patch(small)
    ax.text(8.65, 6.4, "眼缓冲", ha="center", fontsize=11, color=INK)
    ax.text(8.65, 5.0, "变软", ha="center", va="center", fontsize=12, color=WAVE)

    ax.annotate(
        "",
        xy=(3.15, 5.0),
        xytext=(2.2, 5.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.8),
    )
    ax.annotate(
        "",
        xy=(7.7, 5.0),
        xytext=(6.7, 5.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.8),
    )
    ax.text(2.7, 5.55, "拉大", ha="center", fontsize=10, color=WAVE)
    ax.text(7.2, 5.55, "再缩小", ha="center", fontsize=10, color=WAVE)
    ax.text(5.0, 1.35, "每多缩放一次，细节就被平均掉一次", ha="center", fontsize=10, color=INK)
    ax.text(5.0, 0.55, "细条会闪、会糊", ha="center", fontsize=12, color=WAVE)

    save_fig(fig, "ch08_once.png")


def plot_stripe():
    """图 8-2：黑白黑白 → 裂成 8 格 → 两两平均变灰。"""
    orig = STRIPE
    expanded = expand_cells(orig)
    gray = shrink_adjacent_average(expanded)

    fig, ax = plt.subplots(figsize=(11.2, 5.6), layout="constrained")
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("多缩一次：黑白黑白变成一片灰", fontsize=15, color=INK)

    _draw_cells(
        ax,
        1.4,
        6.15,
        9.2,
        1.15,
        orig,
        ["0 黑", "1 白", "0 黑", "1 白"],
        "真实细节：4 格　黑白黑白",
    )
    _draw_cells(
        ax,
        1.4,
        3.55,
        9.2,
        1.15,
        expanded,
        ["0", "0", "1", "1", "0", "0", "1", "1"],
        "先放大：每格裂成两格　黑黑 白白 黑黑 白白",
    )
    _draw_cells(
        ax,
        1.4,
        0.95,
        9.2,
        1.15,
        gray,
        ["0.5 灰", "0.5 灰", "0.5 灰", "0.5 灰"],
        "再缩小：相邻两格取平均　细条没了",
    )

    ax.annotate(
        "",
        xy=(6.0, 4.85),
        xytext=(6.0, 6.05),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.6),
    )
    ax.annotate(
        "",
        xy=(6.0, 2.25),
        xytext=(6.0, 3.45),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.6),
    )
    ax.text(
        6.0,
        0.28,
        "只采一次，盯住这四格，还是黑白黑白。多一次放大再缩小，滤波窗口骑在交界上，四格都变成 0.5。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    save_fig(fig, "ch08_stripe.png")


def plot_my_ray():
    """只由顶部「改这里」决定：这一眼的经纬度，以及算出来的 x、y。"""
    lon = float(MY_LON)
    lat = float(MY_LAT)
    lon = max(-180.0, min(180.0, lon))
    lat = max(-90.0, min(90.0, lat))
    x, y = erp_xy(lon, lat)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), layout="constrained")
    fig.suptitle(
        f"改这里：经度 λ = {lon:.0f}°　纬度 φ = {lat:.0f}°　→　x = {x:.1f}　y = {y:.1f}",
        fontsize=14,
        color=INK,
    )

    ax = axes[0]
    ax.set_xlim(-1.85, 1.75)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    cx, cy, radius = 0.35, 0.0, 1.05
    ring = Circle((cx, cy), radius, facecolor="#fffdf8", edgecolor=TEAL, lw=2.0, zorder=2)
    ax.add_patch(ring)
    ax.plot([cx - radius, cx + radius], [cy, cy], color="#e6dccb", lw=1.0, zorder=1)
    ax.plot([cx, cx], [cy - radius, cy + radius], color="#e6dccb", lw=1.0, zorder=1)
    ax.text(cx, cy + radius + 0.18, "北极 φ=90°", ha="center", fontsize=10, color=MUTED)
    ax.text(cx, cy - radius - 0.18, "南极 φ=-90°", ha="center", fontsize=10, color=MUTED)
    ax.text(cx + radius + 0.08, cy + 0.12, "正前", ha="left", fontsize=10, color=MUTED)

    eye_x, eye_y = -1.45, 0.0
    ax.add_patch(Circle((eye_x, eye_y), 0.12, facecolor="#fffdf8", edgecolor=INK, lw=1.4, zorder=5))
    ax.add_patch(Circle((eye_x + 0.04, eye_y + 0.02), 0.04, facecolor=INK, zorder=6))
    ax.text(eye_x, 0.32, "眼睛", ha="center", fontsize=10, color=INK)

    lon_r = np.deg2rad(lon)
    lat_r = np.deg2rad(lat)
    # 侧视：λ=0、φ=0 打在球的右沿（正前方）；φ=90 打在顶上。
    hx = cx + radius * np.cos(lat_r) * np.cos(lon_r)
    hy = cy + radius * np.sin(lat_r)
    ax.plot([eye_x + 0.12, hx], [eye_y, hy], color=WAVE, lw=2.2, zorder=4)
    ax.add_patch(Circle((hx, hy), 0.08, facecolor=WAVE, edgecolor=INK, lw=0.8, zorder=5))
    ax.text(cx, -1.42, "从眼睛射出一条射线，撞上球面", ha="center", fontsize=11, color=INK)

    ax = axes[1]
    ax.set_xlim(-0.05, 2.05)
    ax.set_ylim(-0.38, 1.28)
    ax.set_aspect("equal")
    ax.axis("off")
    left, bottom, w, h = 0.02, 0.14, 2.0, 1.0
    rect = FancyBboxPatch(
        (left, bottom),
        w,
        h,
        boxstyle="square,pad=0",
        facecolor="#fffdf8",
        edgecolor=INK,
        lw=1.4,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.plot([left, left + w], [bottom + h / 2, bottom + h / 2], color="#e6dccb", lw=1.0, zorder=3)
    ax.plot([left + w / 2, left + w / 2], [bottom, bottom + h], color="#e6dccb", lw=1.0, zorder=3)
    ax.text(left + w / 2, bottom + h + 0.08, "等距柱状图 7680 × 3840", ha="center", fontsize=11, color=INK)
    ax.text(left + w / 2, bottom - 0.12, "x：λ 从 -180° 到 180° 铺满宽", ha="center", fontsize=9.5, color=MUTED)

    u = (lon + 180.0) / 360.0
    v = (90.0 - lat) / 180.0
    sx = left + u * w
    sy = bottom + (1.0 - v) * h
    ax.add_patch(Circle((sx, sy), 0.045, facecolor=WAVE, edgecolor=INK, lw=0.8, zorder=5))
    label = f"x={x:.1f}  y={y:.1f}"
    ty = sy - 0.14 if sy > bottom + 0.35 else sy + 0.14
    ax.text(sx, ty, label, ha="center", va="center", fontsize=11, color=WAVE, zorder=6)
    ax.text(
        left + w / 2,
        -0.28,
        "x = (λ+180)/360×W　　y = (90-φ)/180×H",
        ha="center",
        fontsize=11,
        color=INK,
    )

    save_fig(fig, "ch08_my_ray.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_once()
    plot_stripe()
    plot_my_ray()
    x0, y0 = erp_xy(0, 0)
    x90, y90 = erp_xy(90, 0)
    xn, yn = erp_xy(0, 90)
    print(f"正前方 λ=0, φ=0 → x={x0:.0f}, y={y0:.0f}")
    print(f"正东方 λ=90, φ=0 → x={x90:.0f}, y={y90:.0f}")
    print(f"北极 φ=90 → x={xn:.0f}, y={yn:.0f}")
    gray = shrink_adjacent_average(expand_cells(STRIPE))
    print("黑白相间放大再缩小：", gray)
    self_check()


if __name__ == "__main__":
    main()
