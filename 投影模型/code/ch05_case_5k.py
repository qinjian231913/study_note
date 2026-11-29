"""第 5 篇：算例 5248×2624 配 1920×1920。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch05_case_5k.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch05_my_fov.png；课文对照图按固定参数重画。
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
# 只影响 ch05_my_fov.png。课文里的 90° / 98° / 100° / 110° 不看这个数。
MY_FOV_DEG = 90.0  # 光学视场（度）。片源密度锁死 5248/360，屏幕宽锁死 1920。
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 课文锁死的例子。和 AGENT_CHAPTER_GUIDE、本篇 HTML 一致。
SRC_W = 5248
SRC_H = 2624
SRC_PPD = SRC_W / 360.0  # 14.577777...
SCREEN_W = 1920
HALF_W = SCREEN_W / 2.0  # 960
EYE_CAP = int(SCREEN_W * 1.3)  # 2496；不要建议 2560

# 上一篇 8K 对照（只用来画小字，不参与本篇计算）。
PREV_FOCAL = 7680 / 360.0 * 180.0 / np.pi  # ≈ 1222.31
PREV_FOV = 2.0 * np.degrees(np.atan(HALF_W / PREV_FOCAL))  # ≈ 76.29


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def match_focal():
    """片源赤道密度换算成透视中心 1:1 的焦距（像素）。f = 2624/π。"""
    return SRC_H / np.pi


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


def window_real_px(fov_deg, width=SCREEN_W):
    """窗口里按中心密度折算的真实片源像素宽。"""
    return width * SRC_PPD / center_ppd_from_fov(fov_deg, width)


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
    """建议眼缓冲宽度。本篇这几个头显 FOV 都停在 1920，不要开到 2560。

    比值 < 1：再大也变不出细节。
    比值 ≥ 1：停在 1920 附近，不要开到 2560。
    """
    return SCREEN_W


def verdict_color(kind):
    if kind == "对齐":
        return TEAL
    return WAVE


def self_check():
    """锁住本篇要用的数，和眼缓冲上限。"""
    assert SRC_W / 360.0 == SRC_H / 180.0
    assert abs(SRC_W / 360.0 - 14.577777777777778) < 1e-12
    assert abs(SRC_PPD - 14.577777777777778) < 1e-12

    f_match = match_focal()
    assert abs(f_match - (SRC_H / np.pi)) < 1e-12
    assert abs(f_match - 835.2451413462668) < 1e-9
    assert abs(f_match - SRC_PPD * 180.0 / np.pi) < 1e-12

    fov_match = center_1to1_fov(f_match)
    assert abs(fov_match - 97.95039505629025) < 1e-9

    # 90°：屏幕中心 ≈ 16.755，窗口真实像素宽 ≈ 1670.49。
    center_90 = center_ppd_from_fov(90.0)
    assert abs(center_90 - 960.0 * np.pi / 180.0) < 1e-12
    window_90 = window_real_px(90.0)
    assert abs(window_90 - 1670.49028) < 1e-4

    ratio_90 = SRC_PPD / center_90
    assert abs(ratio_90 - 0.870) < 0.002
    assert ratio_90 < 1.0
    assert judge_ratio(ratio_90) == "放大"

    # 100°：比值约 1.0369，判对齐。
    center_100 = center_ppd_from_fov(100.0)
    ratio_100 = SRC_PPD / center_100
    assert abs(ratio_100 - 1.0369) < 0.001
    assert judge_ratio(ratio_100) == "对齐"

    # 110°：比值约 1.2426，判对齐。
    center_110 = center_ppd_from_fov(110.0)
    ratio_110 = SRC_PPD / center_110
    assert abs(ratio_110 - 1.2426) < 0.001
    assert judge_ratio(ratio_110) == "对齐"

    # 眼缓冲：建议值是 1920；绝不推荐 2560。
    for fov in (90.0, fov_match, 100.0, 110.0):
        r = SRC_PPD / center_ppd_from_fov(fov)
        eye = suggest_eye_buffer(r)
        assert eye == 1920
        assert eye <= EYE_CAP
        assert eye != 2560
        assert EYE_CAP == 2496
        assert 2560 > EYE_CAP

    print(f"片源赤道 {SRC_PPD:.12f} 像素/度")
    print(f"中心 1:1 焦距 f = {f_match:.13f}")
    print(f"中心 1:1 视场 = {fov_match:.14f}°")
    print(f"90° 中心 = {center_90:.12f}，窗口约 {window_90:.5f} 像素")
    print(f"90° 比值 ≈ {ratio_90:.4f}，判语 {judge_ratio(ratio_90)}")
    print(f"100° 比值 ≈ {ratio_100:.4f}，110° 比值 ≈ {ratio_110:.4f}")
    print("自检通过")


def plot_match():
    """图 5-1：焦距约 835、半宽 960、视场约 98°；小字对照上一篇的 1222 与 76°。"""
    f_match = match_focal()
    fov_match = center_1to1_fov(f_match)
    uniform_deg = SCREEN_W / SRC_PPD  # ≈ 131.74，口头约 132°

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    fig.suptitle(
        "5248×2624 对 1920 屏：中心 1:1 约 98°（片子更稀）",
        fontsize=14,
        color=INK,
    )

    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.9, 3.5)
    ax.set_ylim(-2.25, 2.45)
    ax.set_title("透视中心 1:1：f ≈ 835，半宽 960", fontsize=12)

    # 把 f≈835 画成横向长度；半宽 960 比 f 略长，半角约 49°。
    scale = 1.55 / f_match
    f_len = f_match * scale
    half_len = HALF_W * scale
    half_ang = fov_match / 2.0

    ax.plot(0, 0, "o", color=INK, ms=8, zorder=5)
    ax.text(-0.1, -0.05, "眼睛", ha="right", va="center", fontsize=10, color=MUTED)
    ax.plot(
        [f_len, f_len],
        [-half_len, half_len],
        color=TEAL,
        lw=3.2,
        solid_capstyle="butt",
        zorder=3,
    )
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
        1.15,
        -1.95,
        f"f = (5248/360)×180/π = 2624/π ≈ {f_match:.3f}\n"
        f"视场 = 2·arctan(960/f) ≈ {fov_match:.3f}°　口头约 98°",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        linespacing=1.5,
    )

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    ax.set_title("片子更稀，中心 1:1 要更宽的视场", fontsize=12)

    ax.text(0.2, 3.95, "本篇 5248", color=WAVE, fontsize=12, fontweight="600")
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 3.15),
            6.0,
            0.55,
            boxstyle="square,pad=0",
            facecolor=WAVE,
            alpha=0.85,
            edgecolor="none",
        )
    )
    ax.text(
        3.2,
        3.42,
        f"f ≈ {f_match:.0f}　视场 ≈ {fov_match:.0f}°",
        ha="center",
        va="center",
        color=PAPER,
        fontsize=13,
    )

    ax.text(0.2, 2.65, "上一篇 7680（对照）", color=TEAL, fontsize=12, fontweight="600")
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 1.85),
            4.6,
            0.55,
            boxstyle="square,pad=0",
            facecolor=TEAL,
            alpha=0.85,
            edgecolor="none",
        )
    )
    ax.text(
        2.5,
        2.12,
        f"f ≈ {PREV_FOCAL:.0f}　视场 ≈ {PREV_FOV:.0f}°",
        ha="center",
        va="center",
        color=PAPER,
        fontsize=13,
    )

    ax.text(
        5.0,
        1.15,
        "片子从 21.3 掉到 14.6，焦距从约 1222 缩到约 835。\n"
        "半宽仍是 960，半角就要张得更开，中心 1:1 从约 76° 走到约 98°。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        linespacing=1.45,
    )
    ax.text(
        5.0,
        0.25,
        f"若假装像素沿角度铺匀：1920 ÷ 14.578 ≈ {uniform_deg:.0f}°。\n"
        "真正上屏用的是透视，中心对齐是 98°。边缘拉伸放到第 6 篇。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    save_fig(fig, "ch05_match.png")


def plot_short():
    """图 5-2：90° 窗口里，片源真实约 1670，屏幕 1920，空出来的那一截是算出来的颜色。"""
    window_90 = window_real_px(90.0)
    ratio_90 = SRC_PPD / center_ppd_from_fov(90.0)
    kind = judge_ratio(ratio_90)

    fig, ax = plt.subplots(figsize=(10.8, 5.0), layout="constrained")
    fig.suptitle(
        "90° 窗口：片子只有约 1670 个真实像素，却要画满 1920",
        fontsize=14,
        color=INK,
    )
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # 片源真实宽
    bar_x = 0.6
    bar_w = 8.8
    bar_h = 0.72
    src_w = bar_w * (window_90 / SCREEN_W)
    gap_w = bar_w - src_w

    ax.text(0.6, 4.55, "片源真实细节（按中心密度折算）", color=WAVE, fontsize=12, fontweight="600")
    ax.add_patch(
        Rectangle((bar_x, 3.55), src_w, bar_h, facecolor=WAVE, alpha=0.88, edgecolor="none")
    )
    ax.add_patch(
        Rectangle(
            (bar_x + src_w, 3.55),
            gap_w,
            bar_h,
            facecolor="#e8dfd2",
            alpha=0.95,
            edgecolor="none",
            hatch="//",
        )
    )
    ax.text(
        bar_x + src_w / 2,
        3.91,
        f"约 {window_90:.0f} 像素",
        ha="center",
        va="center",
        color=PAPER,
        fontsize=13,
    )
    ax.text(
        bar_x + src_w + gap_w / 2,
        3.91,
        "空档",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=11,
    )

    ax.text(0.6, 2.95, "屏幕宽度（固定 1920）", color=TEAL, fontsize=12, fontweight="600")
    ax.add_patch(
        Rectangle((bar_x, 1.95), bar_w, bar_h, facecolor=TEAL, alpha=0.88, edgecolor="none")
    )
    ax.text(
        bar_x + bar_w / 2,
        2.31,
        f"{SCREEN_W} 像素",
        ha="center",
        va="center",
        color=PAPER,
        fontsize=13,
    )

    # 刻度：0 / 1670 / 1920
    ax.plot([bar_x, bar_x + bar_w], [1.55, 1.55], color="#e3d9c8", lw=5, solid_capstyle="butt")
    for px, label in ((0, "0"), (window_90, f"≈{window_90:.0f}"), (SCREEN_W, "1920")):
        x = bar_x + bar_w * (px / SCREEN_W)
        ax.plot([x, x], [1.42, 1.68], color=INK, lw=1.2)
        ax.text(x, 1.2, label, ha="center", va="top", fontsize=10, color=MUTED)

    ax.text(
        5.0,
        0.45,
        f"比值 ≈ {ratio_90:.3f}（14.578 ÷ 16.755），判语：{kind}。\n"
        "空出来的那一截没有真实细节，颜色是算出来的——所以略糊。\n"
        "眼缓冲开到 2560 也变不出新格子，只会把糊放大。建议停在 1920。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        linespacing=1.5,
    )
    save_fig(fig, "ch05_short.png")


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
    real_w = window_real_px(MY_FOV_DEG)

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
    ax.set_xticks([0, 1], ["片源赤道\n5248÷360", f"屏幕中心\nFOV {MY_FOV_DEG:g}°"])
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
        f"窗口真实宽：约 {real_w:.0f} 像素",
        f"判语：{kind}",
        f"建议眼缓冲：{eye}×{eye}",
    ]
    if ratio < 1.0:
        lines.append("再加大也变不出细节；不要开到 2560。")
    else:
        lines.append("停在 1920 附近，不要开到 2560。")

    y = 5.4
    for line in lines:
        ax.text(0.3, y, line, ha="left", va="top", fontsize=11, color=INK)
        y -= 0.52

    # 底部小条：疏密对比
    ax.add_patch(Rectangle((0.3, 0.35), 4.2, 0.45, facecolor=WAVE, alpha=0.85, edgecolor="none"))
    screen_bar = 4.2 * (screen / SRC_PPD) if SRC_PPD > 0 else 4.2
    ax.add_patch(
        Rectangle((5.0, 0.35), min(screen_bar, 4.6), 0.45, facecolor=TEAL, alpha=0.85, edgecolor="none")
    )
    ax.text(2.4, 0.12, "片源 1°", ha="center", va="top", fontsize=9, color=MUTED)
    ax.text(
        5.0 + min(screen_bar, 4.6) / 2,
        0.12,
        "屏幕 1°",
        ha="center",
        va="top",
        fontsize=9,
        color=MUTED,
    )

    save_fig(fig, "ch05_my_fov.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_match()
    plot_short()
    plot_mine()
    print("第 5 篇配图已生成。")


if __name__ == "__main__":
    main()
