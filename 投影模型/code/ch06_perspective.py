"""第 6 篇：透视投影，边缘为什么被拉长。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch06_perspective.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch06_my_angle.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch, Polygon

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch06_my_angle.png。课文里的 90°、f=960、0–10° 与 35–45° 不看这个数。
MY_ANGLE_DEG = 30.0  # 离开画面中心的角度（度）。视场锁死 90°，半角是 45°，别超过 44。
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

SCREEN_W = 1920
FOV_DEG = 90.0
HALF_W = SCREEN_W / 2.0  # 960
SRC_PPD = 7680 / 360.0  # 21.333...，第 4 篇赤道密度


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def focal_length_px(width, fov_deg):
    """透视焦距（像素）。f = (宽 / 2) / tan(视场 / 2)。角度先换成弧度再进 tan。"""
    half_width = width / 2.0
    half_fov = np.deg2rad(fov_deg / 2.0)
    return half_width / np.tan(half_fov)


def center_ppd(focal_px):
    """正中心 1° 占多少像素。1° = π/180 弧度，中心附近长度约 f × 弧度。"""
    return focal_px * np.pi / 180.0


def pixels_from_center(focal_px, angle_deg):
    """从画面中心偏开 angle_deg，玻璃上走了多少像素。= f × tan(角度)。"""
    return focal_px * np.tan(np.deg2rad(angle_deg))


def ppd_at_angle(focal_px, angle_deg):
    """偏开 θ 处，一度占的像素 = 中心一度 / cos²(θ)。"""
    theta = np.deg2rad(angle_deg)
    return center_ppd(focal_px) / (np.cos(theta) ** 2)


def match_focal():
    """让正中心也是片源赤道 21.333 像素/度时的焦距。f = 21.333 × 180 / π = 3840 / π。"""
    return SRC_PPD * 180.0 / np.pi


def self_check():
    """锁住本篇和正文、第 4 篇共用的那一套数。"""
    f90 = focal_length_px(1920, 90)
    assert abs(f90 - 960.0) < 1e-9

    center = center_ppd(960.0)
    assert abs(center - (960.0 * np.pi / 180.0)) < 1e-12
    assert abs(center - 16.755160819145562) < 1e-12

    span_0_10 = 960.0 * np.tan(np.deg2rad(10.0))
    assert abs(span_0_10 - 169.27390148) < 1e-8

    span_35_45 = 960.0 * (np.tan(np.deg2rad(45.0)) - np.tan(np.deg2rad(35.0)))
    assert abs(span_35_45 - 287.80076332) < 1e-8

    edge90 = 16.755160819145562 / 0.5
    assert abs(edge90 - 33.510321638) < 1e-9
    assert abs(ppd_at_angle(960.0, 45.0) - edge90) < 1e-9

    f_match = match_focal()
    assert abs(f_match - (3840.0 / np.pi)) < 1e-12
    assert abs(f_match - 1222.30996295) < 1e-8

    half_match = np.degrees(np.arctan(960.0 / f_match))
    assert abs(half_match - 38.14602599) < 1e-8

    edge76 = SRC_PPD / (np.cos(np.deg2rad(half_match)) ** 2)
    assert abs(edge76 - 34.49280587) < 1e-8
    ratio76 = SRC_PPD / edge76
    assert abs(ratio76 - 0.61848646) < 1e-8

    ratio90_edge = SRC_PPD / ppd_at_angle(960.0, 45.0)
    assert abs(ratio90_edge - 0.63661977) < 1e-8
    assert abs(ratio90_edge - (2.0 / np.pi)) < 1e-12

    print("自检通过")


def _glass_scene(ax, highlight=None):
    """侧视：眼睛、平板玻璃、中心射线、斜射线。单位用像素，玻璃在 x=960。"""
    f = 960.0
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-180, 1280)
    ax.set_ylim(-1120, 1180)

    ax.plot(0, 0, "o", color=INK, ms=9, zorder=6)
    ax.text(-20, -70, "眼睛", ha="right", va="top", fontsize=11, color=MUTED)

    ax.plot([f, f], [-f, f], color=TEAL, lw=3.4, solid_capstyle="butt", zorder=3)
    ax.text(f + 28, f + 40, "玻璃 / 画面", color=TEAL, fontsize=11, ha="left")

    ax.plot([0, f], [0, 0], color=TEAL, lw=1.8, zorder=4)
    ax.plot([0, f], [0, f], color=MUTED, lw=1.15)
    ax.plot([0, f], [0, -f], color=MUTED, lw=1.15)

    ax.add_patch(Arc((0, 0), 430, 430, angle=0, theta1=-45, theta2=45, color=WAVE, lw=1.8))
    ax.text(250, 70, "90°", color=WAVE, fontsize=13, ha="left", va="bottom")

    ax.annotate(
        "",
        xy=(f - 18, 0),
        xytext=(18, 0),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.15),
    )
    ax.text(f * 0.5, -95, "f = 960 像素", color=TEAL, fontsize=12, ha="center")

    ax.annotate(
        "",
        xy=(f + 70, f),
        xytext=(f + 70, -f),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.05),
    )
    ax.text(f + 88, 0, "1920 宽\n半宽 960", va="center", fontsize=10, color=INK)

    def wedge(a0, a1, color, alpha):
        y0 = pixels_from_center(f, a0)
        y1 = pixels_from_center(f, a1)
        poly = Polygon(
            [[0, 0], [f, y0], [f, y1]],
            closed=True,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(poly)
        ax.plot([f - 8, f + 8], [y0, y0], color=color, lw=1.4, zorder=5)
        ax.plot([f - 8, f + 8], [y1, y1], color=color, lw=1.4, zorder=5)
        return y0, y1

    y0, y1 = wedge(0, 10, TEAL, 0.22)
    y2, y3 = wedge(35, 45, WAVE, 0.28)
    ax.text(f - 18, (y0 + y1) * 0.5, "0°–10°", ha="right", va="center", fontsize=10, color=TEAL)
    ax.text(f - 18, (y2 + y3) * 0.5, "35°–45°", ha="right", va="center", fontsize=10, color=WAVE)

    if highlight is not None:
        ang = float(highlight)
        y = pixels_from_center(f, ang)
        ax.plot([0, f], [0, y], color=WAVE, lw=2.0, zorder=5)
        ax.plot(f, y, "o", color=WAVE, ms=7, zorder=6)
        ax.text(
            f + 30,
            y + 20,
            f"偏开 {ang:.0f}°",
            color=WAVE,
            fontsize=11,
            ha="left",
            va="bottom",
        )

    ax.text(
        480,
        -1040,
        "同一度的风景，越靠边在玻璃上截得越长。直线还是直的。",
        ha="center",
        fontsize=10.5,
        color=INK,
    )


def plot_glass():
    """图 6-1：隔着平板玻璃看窗外。中心射线老实，斜射线把一度拉长。"""
    fig, ax = plt.subplots(figsize=(8.6, 7.4), layout="constrained")
    fig.suptitle("隔着一块平板玻璃看窗外　　视场 90°，f = 960", fontsize=14, color=INK)
    _glass_scene(ax, highlight=None)
    save_fig(fig, "ch06_glass.png")


def plot_stretch():
    """图 6-2：同样 10°，贴着中心约 169 像素，贴着边缘约 288 像素。"""
    f = 960.0
    near = pixels_from_center(f, 10.0)
    far = pixels_from_center(f, 45.0) - pixels_from_center(f, 35.0)
    # 画布宽度按更长的那条对齐，短的按比例缩短。
    fig, ax = plt.subplots(figsize=(11.2, 4.6), layout="constrained")
    fig.suptitle("同样是 10°，贴着边缘的那一段在玻璃上更长", fontsize=14, color=INK)
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    def bar(y, length, color, title, note):
        span = 9.4 * length / far
        ax.text(0.2, y + 0.72, title, fontsize=12, color=INK, va="bottom")
        ax.add_patch(
            FancyBboxPatch(
                (0.2, y),
                span,
                0.62,
                boxstyle="square,pad=0",
                facecolor=color,
                edgecolor="none",
                alpha=0.88,
            )
        )
        ax.text(0.2 + span + 0.12, y + 0.31, note, fontsize=11, color=INK, va="center")

    bar(
        2.15,
        near,
        TEAL,
        "从中心往外 0° 到 10°",
        f"{near:.2f} 像素　平均约 16.9 / 度",
    )
    bar(
        0.85,
        far,
        WAVE,
        "贴着画面边缘 35° 到 45°",
        f"{far:.2f} 像素　平均约 28.8 / 度",
    )
    ax.text(
        0.2,
        0.22,
        "两条都代表 10°。右边更长，不是镜片桶形，是视线斜着穿过平板玻璃。",
        fontsize=10.5,
        color=MUTED,
    )
    save_fig(fig, "ch06_stretch.png")


def plot_my_angle():
    """图 6-3：只跟「改这里」的角度走。默认 30°。"""
    f = 960.0
    ang = float(MY_ANGLE_DEG)
    ang = max(0.0, min(44.0, ang))
    here = ppd_at_angle(f, ang)
    center = center_ppd(f)
    mult = here / center
    ratio = SRC_PPD / here

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    fig.suptitle(
        f"离开中心 {ang:.0f}°　　这一度占 {here:.2f} 像素",
        fontsize=14,
        color=INK,
    )

    ax = axes[0]
    _glass_scene(ax, highlight=ang)

    ax = axes[1]
    finish(ax)
    labels = ["中心 1°", f"这里 {ang:.0f}° 的 1°"]
    vals = [center, here]
    colors = [TEAL, WAVE]
    bars = ax.bar(labels, vals, width=0.55, color=colors, zorder=3)
    ax.set_ylabel("像素")
    ax.set_ylim(0, max(40.0, here * 1.25))
    ax.set_title("一度有多宽")
    for rect, val in zip(bars, vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.6,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            color=INK,
        )
    ax.text(
        0.5,
        -0.22,
        f"倍数 = 1 / cos²({ang:.0f}°) = {mult:.3f}\n"
        f"片源 21.333 ÷ 这一度 = {ratio:.3f}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10.5,
        color=INK,
        linespacing=1.55,
    )
    save_fig(fig, "ch06_my_angle.png")


def main():
    use_style()
    plot_glass()
    plot_stretch()
    plot_my_angle()
    self_check()


if __name__ == "__main__":
    main()
