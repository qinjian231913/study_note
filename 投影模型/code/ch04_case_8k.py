"""第 4 篇：算例 7680×3840 配 1920×1920。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch04_case_8k.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch04_my_fov.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch04_my_fov.png。课文里的 76° / 90° / 100° / 110° 不看这个数。
MY_FOV_DEG = 90.0  # 光学视场（度）。片源密度锁死 7680/360，屏幕宽锁死 1920。
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 课文锁死的例子。和 AGENT_CHAPTER_GUIDE、本篇 HTML 一致。
SRC_W = 7680
SRC_H = 3840
SRC_PPD = SRC_W / 360.0  # 21.333...
SCREEN_W = 1920
HALF_W = SCREEN_W / 2.0  # 960
EYE_CAP = int(SCREEN_W * 1.3)  # 2496；不要建议 2560


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def match_focal():
    """片源赤道密度换算成透视中心 1:1 的焦距（像素）。"""
    return SRC_PPD * 180.0 / np.pi


def center_1to1_fov(focal_px):
    """屏幕半宽 960 对这个焦距，中心 1:1 的视场（度）。"""
    return 2.0 * np.degrees(np.atan(HALF_W / focal_px))


def focal_from_fov(fov_deg, width=SCREEN_W):
    """透视焦距。f = (宽/2) / tan(视场/2)。"""
    return (width / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))


def center_ppd(focal_px):
    """只看透视画面中心。中心像素/度 = f × π/180。"""
    return focal_px * np.pi / 180.0


def center_ppd_from_fov(fov_deg, width=SCREEN_W):
    return center_ppd(focal_from_fov(fov_deg, width))


def judge_ratio(ratio):
    """片源中心像素/度 ÷ 屏幕中心像素/度。

    小于 1：放大。1 到 1.3（含两端）：对齐。大于 1.3：缩小浪费。
    """
    if ratio < 1.0:
        return "放大"
    if ratio <= 1.3 + 1e-9:
        return "对齐"
    return "缩小浪费"


def suggest_eye_buffer(ratio):
    """建议眼缓冲宽度。始终不超过 2496，且对这些 FOV 都不推荐 2560。

    片源比屏幕富余（比值≥1）：建议 1920（最多到 2496）。
    片源比屏幕稀（比值<1）：仍是 1920——再画大也变不出细节。
    """
    return SCREEN_W


def verdict_color(kind):
    if kind == "对齐":
        return TEAL
    return WAVE


def self_check():
    """锁住本篇要用的数，和眼缓冲上限。"""
    f_match = match_focal()
    assert abs(f_match - (7680 / 360) * 180 / np.pi) < 1e-12
    assert abs(f_match - 1222.3099629457563) < 1e-6

    fov_match = center_1to1_fov(f_match)
    assert abs(fov_match - 76.29205197) < 1e-6

    # 铺匀：1920 / (7680/360) 正好 90。
    uniform_deg = SCREEN_W / SRC_PPD
    assert abs(uniform_deg - 90.0) < 1e-12
    assert SCREEN_W / (7680 / 360) == 90

    center_90 = center_ppd_from_fov(90.0)
    assert abs(center_90 - 960.0 * np.pi / 180.0) < 1e-12
    assert abs(center_90 - 16.755160819145566) < 1e-9

    window_px = SCREEN_W * SRC_PPD / center_90
    assert abs(window_px - 2444.6199) < 1e-3

    center_100 = center_ppd_from_fov(100.0)
    center_110 = center_ppd_from_fov(110.0)
    assert abs(center_100 - 14.05925) < 1e-4
    assert abs(center_110 - 11.73209) < 1e-4

    ratio_90 = SRC_PPD / center_90
    assert abs(ratio_90 - 1.273) < 0.002
    assert judge_ratio(ratio_90) == "对齐"
    assert judge_ratio(1.52) == "缩小浪费"

    # 约 76° 中心 1:1：用匹配焦距，比值正好 1，判对齐。
    ratio_match = SRC_PPD / center_ppd(f_match)
    assert abs(ratio_match - 1.0) < 1e-12
    assert judge_ratio(ratio_match) == "对齐"

    # 眼缓冲：建议值是 1920；上限 2496；绝不推荐 2560。
    for r in (ratio_match, ratio_90, SRC_PPD / center_100, SRC_PPD / center_110):
        eye = suggest_eye_buffer(r)
        assert eye == 1920
        assert eye <= EYE_CAP
        assert eye != 2560
        assert EYE_CAP == 2496
        assert 2560 > EYE_CAP  # 2560 已经超过 1.3 倍上限

    print(f"片源赤道 {SRC_PPD:.6f} 像素/度")
    print(f"中心 1:1 焦距 f = {f_match:.6f}")
    print(f"中心 1:1 视场 = {fov_match:.8f}°")
    print(f"铺匀窗口 = {uniform_deg:.0f}° 正好")
    print(f"90° 中心 = {center_90:.12f}，窗口约 {window_px:.4f} 像素")
    print(f"100° 中心 ≈ {center_100:.5f}，110° 中心 ≈ {center_110:.5f}")
    print("自检通过")


def plot_match():
    """图 4-1：焦距约 1222、半宽 960、视场约 76°，以及铺匀正好 90°。"""
    f_match = match_focal()
    fov_match = center_1to1_fov(f_match)
    uniform_deg = SCREEN_W / SRC_PPD

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    fig.suptitle(
        "7680×3840 对 1920 屏：中心 1:1 约 76°，铺匀正好 90°",
        fontsize=14,
        color=INK,
    )

    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.9, 3.5)
    ax.set_ylim(-2.15, 2.35)
    ax.set_title("透视中心 1:1：f ≈ 1222，半宽 960", fontsize=12)

    # 把 f≈1222 画成横向长度；半宽 960 比 f 略短，半角约 38°。
    scale = 1.55 / f_match
    f_len = f_match * scale
    half_len = HALF_W * scale
    half_ang = fov_match / 2.0

    ax.plot(0, 0, "o", color=INK, ms=8, zorder=5)
    ax.text(-0.1, -0.05, "眼睛", ha="right", va="center", fontsize=10, color=MUTED)
    ax.plot([f_len, f_len], [-half_len, half_len], color=TEAL, lw=3.2, solid_capstyle="butt", zorder=3)
    ax.plot([0, f_len], [0, half_len], color=MUTED, lw=1.0)
    ax.plot([0, f_len], [0, -half_len], color=MUTED, lw=1.0)
    ax.plot([0, f_len], [0, 0], color=TEAL, lw=1.7, zorder=3)
    ax.add_patch(
        Arc(
            (0, 0),
            0.9,
            0.9,
            angle=0,
            theta1=0,
            theta2=half_ang,
            color=WAVE,
            lw=1.8,
        )
    )
    mid = np.deg2rad(half_ang * 0.55)
    ax.text(
        0.72 * np.cos(mid),
        0.72 * np.sin(mid),
        f"{half_ang:.1f}°",
        color=WAVE,
        fontsize=11,
        ha="left",
        va="bottom",
    )
    ax.annotate(
        "",
        xy=(f_len - 0.08, half_len * 0.95),
        xytext=(f_len - 0.08, 0.06),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0),
    )
    ax.text(f_len + 0.12, half_len * 0.5, "半宽\n960 像素", va="center", fontsize=10, color=INK)
    ax.text(f_len * 0.5, -0.22, f"f ≈ {f_match:.0f}", color=TEAL, fontsize=12, ha="center")
    ax.text(f_len + 0.12, -0.35, "画面", color=TEAL, fontsize=10)
    ax.text(
        1.05,
        -1.85,
        f"f = (7680/360)×180/π = 3840/π ≈ {f_match:.3f}\n"
        f"视场 = 2·arctan(960/f) ≈ {fov_match:.3f}°　口头约 76°",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        linespacing=1.5,
    )

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("同一批屏幕像素，两种数法", fontsize=12)

    ax.text(0.2, 3.7, "透视中心 1:1", color=WAVE, fontsize=12, fontweight="600")
    ax.add_patch(FancyBboxPatch((0.2, 2.85), 4.2, 0.55, boxstyle="square,pad=0", facecolor=WAVE, alpha=0.85, edgecolor="none"))
    ax.text(2.3, 3.12, f"≈ {fov_match:.1f}°", ha="center", va="center", color=PAPER, fontsize=13)

    ax.text(0.2, 2.35, "沿角度铺匀", color=TEAL, fontsize=12, fontweight="600")
    ax.add_patch(FancyBboxPatch((0.2, 1.5), 5.5, 0.55, boxstyle="square,pad=0", facecolor=TEAL, alpha=0.85, edgecolor="none"))
    ax.text(2.95, 1.77, f"{uniform_deg:.0f}° 正好", ha="center", va="center", color=PAPER, fontsize=13)

    # 刻度尺：60°～110°，标出 76 与 90。
    ax.plot([0.2, 9.5], [0.85, 0.85], color="#e3d9c8", lw=6, solid_capstyle="butt")
    for deg, label in ((60, "60°"), (76.3, "76°"), (90, "90°"), (110, "110°")):
        x = 0.2 + (deg - 60) / 50 * 9.3
        ax.plot([x, x], [0.72, 0.98], color=INK, lw=1.2)
        ax.text(x, 0.45, label, ha="center", va="top", fontsize=10, color=MUTED)

    ax.text(
        5.0,
        0.05,
        "1920 ÷ (7680/360) = 1920 ÷ 21.333… = 90 正好\n"
        "中心 1:1 更窄：边缘被透视拉长，中心要更密才对得上片源。",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK,
        linespacing=1.45,
    )
    save_fig(fig, "ch04_match.png")


def plot_cases():
    """图 4-2：76° / 90° / 100° / 110° 四根柱，对比片源 21.3 水平线。"""
    labels = ("约 76°\n中心 1:1", "90°", "100°", "110°")
    # 约 76° 用匹配焦距直接算中心密度，避免 FOV↔f 来回换算的浮点缝把比值挤到 1 以下。
    centers = [
        center_ppd(match_focal()),
        center_ppd_from_fov(90.0),
        center_ppd_from_fov(100.0),
        center_ppd_from_fov(110.0),
    ]
    ratios = [SRC_PPD / c for c in centers]
    kinds = [judge_ratio(r) for r in ratios]
    colors = [verdict_color(k) for k in kinds]

    fig, ax = plt.subplots(figsize=(10.6, 5.6), layout="constrained")
    fig.suptitle(
        "同一块 1920 宽屏：视场越宽，中心每度越稀；片源赤道始终约 21.3",
        fontsize=14,
        color=INK,
    )

    xs = np.arange(len(labels))
    bars = ax.bar(xs, centers, width=0.62, color=colors, zorder=3)
    ax.axhline(SRC_PPD, color=WAVE, lw=1.8, linestyle="--", zorder=2)
    ax.text(
        len(labels) - 0.55,
        SRC_PPD + 0.55,
        f"片源赤道 {SRC_PPD:.3f} 像素/度",
        color=WAVE,
        fontsize=11,
        ha="right",
    )

    ax.set_xticks(xs, labels)
    ax.set_ylabel("屏幕中心像素/度")
    ax.set_ylim(0, 28)
    ax.set_xlabel("光学视场（透视，只看中心）")

    for rect, c, r, k in zip(bars, centers, ratios, kinds):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            c + 0.4,
            f"{c:.2f}\n比值 {r:.2f}\n{k}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
            linespacing=1.25,
        )

    finish(ax)
    ax.text(
        0.5,
        -0.22,
        "约 76° 时屏幕中心 ≈ 片源 21.3，几乎 1:1。"
        "90° 比值约 1.27，仍对齐。"
        "100°、110° 超过 1.3，片源更富余——眼缓冲仍停在 1920 附近，不要开到 2560。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    save_fig(fig, "ch04_cases.png")


def plot_mine():
    """改这里：只这一张跟着 MY_FOV_DEG 走。"""
    if MY_FOV_DEG <= 0 or MY_FOV_DEG >= 179:
        raise SystemExit("改这里的光学视场要在 0° 到 179° 之间")

    screen = center_ppd_from_fov(MY_FOV_DEG)
    ratio = SRC_PPD / screen
    kind = judge_ratio(ratio)
    color = verdict_color(kind)
    eye = suggest_eye_buffer(ratio)
    f = focal_from_fov(MY_FOV_DEG)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.4, 5.0),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.05]},
    )
    fig.suptitle(
        f"改这里：光学视场 {MY_FOV_DEG:g}°　　判语：{kind}　　建议眼缓冲 {eye}",
        fontsize=13,
        color=color,
    )

    ax = axes[0]
    vals = [SRC_PPD, screen]
    bars = ax.bar([0, 1], vals, width=0.58, color=[WAVE, TEAL], zorder=3)
    ax.set_xticks([0, 1], ["片源赤道\n7680÷360", f"屏幕中心\nFOV {MY_FOV_DEG:g}°"])
    ax.set_ylabel("像素/度")
    ax.set_ylim(0, max(vals) * 1.35 + 2)
    ax.set_title("两根柱：片源 vs 屏幕中心", fontsize=12)
    for rect, val in zip(bars, vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.35,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK,
        )
    finish(ax)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("读数", fontsize=12)
    lines = [
        f"片源赤道：{SRC_PPD:.3f} 像素/度（锁死）",
        f"屏幕宽：{SCREEN_W}（锁死）",
        f"焦距 f = 960 / tan({MY_FOV_DEG:g}/2) ≈ {f:.1f} 像素",
        f"屏幕中心：{screen:.3f} 像素/度",
        f"比值：{SRC_PPD:.3f} ÷ {screen:.3f} = {ratio:.3f}",
        f"判语：{kind}",
        f"建议眼缓冲：{eye}×{eye}",
        f"上限 1.3×1920 = {EYE_CAP}，不要开到 2560",
    ]
    if ratio >= 1.0:
        lines.append("片源比屏幕富余或对齐：最多到 2496，再大就亏。")
    else:
        lines.append("片源更稀：再画大也变不出细节；软件视场别比镜片窄。")

    y = 5.4
    for line in lines:
        ax.text(0.3, y, line, ha="left", va="top", fontsize=11, color=INK)
        y -= 0.55

    # 底部小条：疏密对比
    ax.add_patch(Rectangle((0.3, 0.35), 4.2, 0.45, facecolor=WAVE, alpha=0.85, edgecolor="none"))
    ax.add_patch(Rectangle((5.0, 0.35), 4.2 * (screen / SRC_PPD), 0.45, facecolor=TEAL, alpha=0.85, edgecolor="none"))
    ax.text(2.4, 0.12, "片源 1°", ha="center", va="top", fontsize=9, color=MUTED)
    ax.text(5.0 + 2.1 * (screen / SRC_PPD), 0.12, "屏幕 1°", ha="center", va="top", fontsize=9, color=MUTED)

    save_fig(fig, "ch04_my_fov.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_match()
    plot_cases()
    plot_mine()
    print("第 4 篇配图已生成。")


if __name__ == "__main__":
    main()
