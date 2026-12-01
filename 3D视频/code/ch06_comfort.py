"""第 6 篇：舒适区——辐辏—调节冲突与深度预算。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch06_comfort.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch06_my_budget.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch06_my_budget.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_SCREEN_W_PX = 1920  # 单眼画面宽度（像素）
MY_DISPARITY_PX = 19.2  # 相对屏幕的水平视差（像素；负=出屏，正=入屏）
MY_VIEW_DIST_M = 3.0  # 观看距离（米）：近距手机约 0.4，客厅约 3
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"

# 教学用舒适预算（屏宽百分比）。近距更紧，远距稍宽。不是行业死标准，是可对照的锚。
TEXTBOOK_NEAR_DIST_M = 0.4
TEXTBOOK_FAR_DIST_M = 3.0
TEXTBOOK_NEAR_NEG_PCT = -0.5  # 出屏（负视差）上限，更紧
TEXTBOOK_NEAR_POS_PCT = 1.0
TEXTBOOK_FAR_NEG_PCT = -1.0
TEXTBOOK_FAR_POS_PCT = 2.0
TEXTBOOK_SCREEN_W_PX = 1920


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def parallax_pct(disparity_px, screen_w_px):
    """屏幕视差百分比 = 视差像素 / 屏宽像素 × 100。"""
    w = float(screen_w_px)
    if w <= 0:
        raise ValueError("屏宽必须大于 0")
    return 100.0 * float(disparity_px) / w


def disparity_from_pct(pct, screen_w_px):
    """由屏宽百分比反推视差像素。"""
    return float(pct) / 100.0 * float(screen_w_px)


def comfort_limits(view_dist_m):
    """按观看距离在「近距 / 远距」两档之间插值，给出出屏、入屏预算（%）。

    近距（≤0.4 m）：出屏 −0.5%，入屏 +1.0%
    远距（≥3.0 m）：出屏 −1.0%，入屏 +2.0%
    中间线性过渡。
    """
    d = float(view_dist_m)
    if d <= TEXTBOOK_NEAR_DIST_M:
        t = 0.0
    elif d >= TEXTBOOK_FAR_DIST_M:
        t = 1.0
    else:
        t = (d - TEXTBOOK_NEAR_DIST_M) / (
            TEXTBOOK_FAR_DIST_M - TEXTBOOK_NEAR_DIST_M
        )
    neg = TEXTBOOK_NEAR_NEG_PCT + t * (
        TEXTBOOK_FAR_NEG_PCT - TEXTBOOK_NEAR_NEG_PCT
    )
    pos = TEXTBOOK_NEAR_POS_PCT + t * (
        TEXTBOOK_FAR_POS_PCT - TEXTBOOK_NEAR_POS_PCT
    )
    return neg, pos


def in_comfort(pct, view_dist_m):
    neg, pos = comfort_limits(view_dist_m)
    return neg <= float(pct) <= pos


def plot_vac_conflict():
    """图 6-1：调节盯着屏幕，辐辏盯着虚像。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), layout="constrained")

    # 左：自然世界——调节与辐辏一致
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("自然世界：两套机制对准同一点", color=TEAL, fontsize=12)

    # 双眼
    ax.add_patch(Circle((2.2, 4.0), 0.35, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.add_patch(Circle((3.4, 4.0), 0.35, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.text(2.8, 3.2, "双眼", ha="center", color=MUTED, fontsize=10)

    # 真实物体
    ax.add_patch(
        FancyBboxPatch(
            (7.0, 3.3),
            1.6,
            1.4,
            boxstyle="round,pad=0.05",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.5,
        )
    )
    ax.text(7.8, 4.0, "真实\n物体", ha="center", va="center", color=WAVE, fontsize=11)

    # 视线（辐辏）
    ax.annotate(
        "",
        xy=(7.2, 4.0),
        xytext=(2.55, 4.0),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.6},
    )
    ax.annotate(
        "",
        xy=(7.2, 4.0),
        xytext=(3.75, 4.0),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.6},
    )
    ax.text(5.0, 4.7, "辐辏：两眼对到物体", ha="center", color=TEAL, fontsize=10)

    # 调节标注
    ax.annotate(
        "调节：晶状体也对到同一距离",
        xy=(7.8, 3.3),
        xytext=(4.2, 1.4),
        fontsize=10,
        color=WAVE,
        arrowprops={"arrowstyle": "->", "color": WAVE, "lw": 1.2},
    )
    ax.text(5.0, 6.8, "一致 → 轻松", ha="center", color=TEAL, fontsize=12)

    # 右：立体屏——冲突
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("立体屏：调节与辐辏打架", color=WAVE, fontsize=12)

    ax.add_patch(Circle((2.2, 4.0), 0.35, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.add_patch(Circle((3.4, 4.0), 0.35, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.text(2.8, 3.2, "双眼", ha="center", color=MUTED, fontsize=10)

    # 虚像在屏前（出屏）：观众 —— 虚像 —— 屏幕
    ax.add_patch(
        FancyBboxPatch(
            (5.0, 3.3),
            1.5,
            1.4,
            boxstyle="round,pad=0.05",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.5,
            linestyle="--",
        )
    )
    ax.text(5.75, 4.0, "虚像\n（出屏）", ha="center", va="center", color=WAVE, fontsize=11)

    # 屏幕（更远）
    ax.add_patch(Rectangle((7.4, 1.5), 0.35, 5.0, facecolor="#dde8e6", edgecolor=INK, lw=1.4))
    ax.text(7.55, 0.7, "屏幕\n（对焦在这里）", ha="center", color=INK, fontsize=9)

    # 调节箭头 → 屏幕（更远）
    ax.annotate(
        "",
        xy=(7.4, 5.4),
        xytext=(3.6, 4.5),
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.4, "linestyle": "-"},
    )
    ax.text(4.2, 5.85, "调节 → 屏（更远）", ha="left", color=MUTED, fontsize=10)

    # 辐辏 → 屏前虚像
    ax.annotate(
        "",
        xy=(5.1, 4.0),
        xytext=(2.55, 4.0),
        arrowprops={"arrowstyle": "->", "color": WAVE, "lw": 1.6},
    )
    ax.annotate(
        "",
        xy=(5.1, 4.0),
        xytext=(3.75, 4.0),
        arrowprops={"arrowstyle": "->", "color": WAVE, "lw": 1.6},
    )
    ax.text(4.6, 6.55, "辐辏 → 虚像（更近）", ha="center", color=WAVE, fontsize=10)
    ax.text(5.0, 7.3, "冲突 → 累、晕", ha="center", color=WAVE, fontsize=12)

    fig.suptitle("辐辏—调节冲突（Vergence–Accommodation Conflict）", color=INK, fontsize=13)
    save_fig(fig, "ch06_vac.png")


def plot_budget_bars():
    """图 6-2：近距手机 vs 客厅电视的屏宽百分比预算。"""
    fig, ax = plt.subplots(figsize=(9.6, 4.6), layout="constrained")

    scenarios = [
        ("近距手机\n≈ 0.4 m", TEXTBOOK_NEAR_NEG_PCT, TEXTBOOK_NEAR_POS_PCT, WAVE),
        ("客厅电视\n≈ 3 m", TEXTBOOK_FAR_NEG_PCT, TEXTBOOK_FAR_POS_PCT, TEAL),
    ]

    y_positions = [1.6, 0.55]
    ax.set_xlim(-2.5, 3.0)
    ax.set_ylim(0, 2.5)
    ax.axvline(0, color=INK, lw=1.4, zorder=2)
    ax.text(0, 2.28, "零视差（贴屏）", ha="center", color=INK, fontsize=11)

    for (label, neg, pos, color), y in zip(scenarios, y_positions):
        # 舒适带
        ax.barh(
            y,
            pos - neg,
            left=neg,
            height=0.55,
            color=MINT if color == TEAL else PEACH,
            edgecolor=color,
            lw=1.6,
            zorder=3,
        )
        ax.text(neg - 0.08, y, f"{neg:g}%", ha="right", va="center", color=color, fontsize=11)
        ax.text(pos + 0.08, y, f"+{pos:g}%", ha="left", va="center", color=color, fontsize=11)
        ax.text(-2.35, y, label, ha="left", va="center", color=INK, fontsize=11)
        # 危险区标注
        ax.annotate(
            "出屏更紧",
            xy=((neg + 0) / 2, y + 0.32),
            ha="center",
            color=MUTED,
            fontsize=9,
        )

    ax.text(
        1.2,
        2.28,
        "入屏（正视差）→",
        ha="left",
        color=TEAL,
        fontsize=11,
    )
    ax.text(
        -1.6,
        2.28,
        "← 出屏（负视差）",
        ha="right",
        color=WAVE,
        fontsize=11,
    )
    ax.set_xlabel("屏幕视差百分比 p% = d_px / W_px × 100", color=INK)
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(True, axis="x", zorder=0, alpha=0.5)
    ax.set_title(
        "深度预算：同一「屏宽百分比」，近距要比远距收得更紧",
        color=INK,
        fontsize=13,
    )
    ax.text(
        0.5,
        -0.22,
        "本专题教学锚：近 −0.5%～+1%；远 −1%～+2%。出屏永远比入屏更贵。",
        transform=ax.transAxes,
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    save_fig(fig, "ch06_budget.png")


def plot_zone_diagram():
    """图 6-3：舒适区在深度轴上的位置（远距电视档）。"""
    fig, ax = plt.subplots(figsize=(9.4, 4.2), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # 观众
    ax.add_patch(Circle((1.2, 3.0), 0.4, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.text(1.2, 2.2, "观众", ha="center", color=MUTED, fontsize=10)

    # 屏幕
    ax.add_patch(Rectangle((4.7, 0.8), 0.3, 4.4, facecolor="#dde8e6", edgecolor=INK, lw=1.5))
    ax.text(4.85, 0.35, "屏幕（零视差）", ha="center", color=INK, fontsize=10)

    # 舒适带（屏前一小段 + 屏后稍长）
    ax.add_patch(
        FancyBboxPatch(
            (3.4, 1.3),
            3.4,
            3.4,
            boxstyle="round,pad=0.02",
            facecolor=MINT,
            edgecolor=TEAL,
            lw=1.6,
            alpha=0.55,
        )
    )
    ax.text(5.1, 5.05, "舒适区（预算内）", ha="center", color=TEAL, fontsize=12)

    # 出屏过火
    ax.add_patch(
        FancyBboxPatch(
            (2.0, 2.2),
            1.1,
            1.6,
            boxstyle="round,pad=0.02",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.4,
            linestyle="--",
            alpha=0.7,
        )
    )
    ax.text(2.55, 3.9, "出屏过火", ha="center", color=WAVE, fontsize=10)
    ax.text(2.55, 1.7, "负视差太大", ha="center", color=MUTED, fontsize=9)

    # 入屏过深
    ax.add_patch(
        FancyBboxPatch(
            (7.1, 2.2),
            1.5,
            1.6,
            boxstyle="round,pad=0.02",
            facecolor="#eef0f4",
            edgecolor=MUTED,
            lw=1.4,
            linestyle="--",
            alpha=0.8,
        )
    )
    ax.text(7.85, 3.9, "入屏过深", ha="center", color=MUTED, fontsize=10)
    ax.text(7.85, 1.7, "正视差太大", ha="center", color=MUTED, fontsize=9)

    # 视线示意
    ax.annotate(
        "",
        xy=(4.7, 3.0),
        xytext=(1.6, 3.0),
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.2},
    )
    ax.text(
        5.0,
        0.05,
        "远距档示意：出屏预算约 −1% 屏宽，入屏约 +2% 屏宽（本专题锚点）",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    ax.set_title("舒适区 = 虚像别离屏幕太远（用屏宽百分比量）", color=INK, fontsize=13)
    save_fig(fig, "ch06_zone.png")


def plot_pitfalls():
    """图 6-4：字幕、UI、快速切镜易踩线。"""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), layout="constrained")

    # 1) 字幕
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("① 字幕贴在景深处", color=WAVE, fontsize=12)
    ax.add_patch(Rectangle((1.0, 2.5), 8.0, 5.5, facecolor="#eef4f6", edgecolor=MUTED, lw=1.0))
    ax.add_patch(Rectangle((2.0, 4.0), 2.5, 3.2, facecolor=PEACH, edgecolor=WAVE, lw=1.3))
    ax.text(3.25, 5.6, "出屏\n角色", ha="center", va="center", color=WAVE, fontsize=10)
    ax.add_patch(Rectangle((1.5, 2.8), 7.0, 0.9, facecolor="#fff8e8", edgecolor=WAVE, lw=1.5))
    ax.text(5.0, 3.25, "字幕还在零视差？", ha="center", color=WAVE, fontsize=10)
    ax.text(5.0, 1.4, "字在屏上、人在屏前\n→ 深度打架", ha="center", color=MUTED, fontsize=10)

    # 2) UI
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("② UI / 弹幕乱飞", color=WAVE, fontsize=12)
    ax.add_patch(Rectangle((1.0, 2.5), 8.0, 5.5, facecolor="#eef4f6", edgecolor=MUTED, lw=1.0))
    ax.add_patch(
        FancyBboxPatch(
            (6.2, 5.8),
            2.2,
            1.5,
            boxstyle="round,pad=0.05",
            facecolor=MINT,
            edgecolor=TEAL,
            lw=1.3,
        )
    )
    ax.text(7.3, 6.55, "菜单", ha="center", va="center", color=TEAL, fontsize=11)
    ax.add_patch(
        FancyBboxPatch(
            (1.5, 6.5),
            2.8,
            0.9,
            boxstyle="round,pad=0.04",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.3,
        )
    )
    ax.text(2.9, 6.95, "弹幕", ha="center", color=WAVE, fontsize=11)
    ax.text(5.0, 1.4, "控件若无视深度预算\n一帧就把舒适区戳穿", ha="center", color=MUTED, fontsize=10)

    # 3) 切镜
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("③ 快速切镜跳深度", color=WAVE, fontsize=12)
    ax.add_patch(Rectangle((0.8, 3.5), 3.6, 4.0, facecolor=PEACH, edgecolor=WAVE, lw=1.3))
    ax.text(2.6, 5.5, "镜头 A\n强出屏", ha="center", va="center", color=WAVE, fontsize=11)
    ax.add_patch(Rectangle((5.6, 3.5), 3.6, 4.0, facecolor=MINT, edgecolor=TEAL, lw=1.3))
    ax.text(7.4, 5.5, "镜头 B\n深入屏", ha="center", va="center", color=TEAL, fontsize=11)
    ax.annotate(
        "",
        xy=(5.5, 5.5),
        xytext=(4.5, 5.5),
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.8},
    )
    ax.text(5.0, 1.4, "眼睛还没「跟上」\n下一镜深度已翻面", ha="center", color=MUTED, fontsize=10)

    fig.suptitle("三种最容易踩线的内容：字幕、UI、切镜", color=INK, fontsize=13)
    save_fig(fig, "ch06_pitfalls.png")


def plot_mine():
    """用户改「改这里」：算屏宽百分比，对照近/远预算。"""
    w = float(MY_SCREEN_W_PX)
    d = float(MY_DISPARITY_PX)
    view = float(MY_VIEW_DIST_M)
    if not (320 <= w <= 7680):
        raise SystemExit("改这里的 MY_SCREEN_W_PX 请放在 320～7680。")
    if not (-200 <= d <= 200):
        raise SystemExit("改这里的 MY_DISPARITY_PX 请放在 −200～200。")
    if not (0.2 <= view <= 10.0):
        raise SystemExit("改这里的 MY_VIEW_DIST_M 请放在 0.2～10 米。")

    pct = parallax_pct(d, w)
    neg, pos = comfort_limits(view)
    ok = in_comfort(pct, view)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained")

    ax0 = axes[0]
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 7)
    ax0.axis("off")
    ax0.set_title("你的视差 → 屏宽百分比", color=WAVE, fontsize=13)
    ax0.add_patch(Rectangle((1.0, 2.4), 8.0, 3.2, facecolor=PEACH if not ok else MINT, edgecolor=WAVE if not ok else TEAL, lw=1.5))
    ax0.text(5, 5.0, f"d = {d:.2f} px　W = {w:.0f} px", ha="center", color=INK, fontsize=13)
    ax0.text(5, 4.15, f"p% = d / W × 100 = {pct:.3f}%", ha="center", color=TEAL if ok else WAVE, fontsize=13)
    ax0.text(5, 3.3, f"观看距离 ≈ {view:.2f} m", ha="center", color=MUTED, fontsize=11)
    status = "落在舒适预算内" if ok else "超出本专题教学预算"
    ax0.text(5, 1.5, status, ha="center", color=TEAL if ok else WAVE, fontsize=13)
    ax0.text(
        5,
        0.6,
        f"该距离预算：出屏 ≥ {neg:.2f}%　入屏 ≤ +{pos:.2f}%",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    ax1 = axes[1]
    # 画预算带 + 当前点
    xs = np.linspace(-2.5, 3.0, 200)
    ax1.fill_between(xs, 0, 1, where=(xs >= neg) & (xs <= pos), color=MINT, alpha=0.85, zorder=2)
    ax1.axvline(0, color=INK, lw=1.2, zorder=3)
    ax1.axvline(pct, color=WAVE, lw=2.2, zorder=4)
    ax1.scatter([pct], [0.5], s=120, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.7)
    ax1.set_xlim(-2.5, 3.0)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([])
    finish(ax1)
    ax1.set_xlabel("屏幕视差百分比 p%")
    ax1.set_title("对照舒适带", color=TEAL, fontsize=13)
    ax1.text(
        0.02,
        0.92,
        f"绿带 = 预算 [{neg:.2f}%, +{pos:.2f}%]",
        transform=ax1.transAxes,
        color=TEAL,
        fontsize=10,
    )
    ax1.text(
        0.02,
        0.08,
        f"橙线 = 你的 p% = {pct:.3f}%",
        transform=ax1.transAxes,
        color=WAVE,
        fontsize=10,
    )

    fig.suptitle("改这里：视差像素 ÷ 屏宽 → 是否出舒适区", fontsize=11)
    save_fig(fig, "ch06_my_budget.png")
    print(
        f"你的参数：W={w:.0f} px，d={d:.2f} px，距离={view:.2f} m "
        f"→ p%={pct:.4f}%，预算 [{neg:.3f}%, {pos:.3f}%]，"
        f"{'在区内' if ok else '出区'}"
    )


def self_check():
    # 百分比定义
    assert abs(parallax_pct(19.2, 1920) - 1.0) < 1e-9
    assert abs(parallax_pct(-9.6, 1920) - (-0.5)) < 1e-9
    assert abs(disparity_from_pct(2.0, 1920) - 38.4) < 1e-9
    assert abs(disparity_from_pct(-1.0, 1920) - (-19.2)) < 1e-9

    # 近距 / 远距端点
    n_neg, n_pos = comfort_limits(TEXTBOOK_NEAR_DIST_M)
    f_neg, f_pos = comfort_limits(TEXTBOOK_FAR_DIST_M)
    if abs(n_neg - TEXTBOOK_NEAR_NEG_PCT) > 1e-12 or abs(n_pos - TEXTBOOK_NEAR_POS_PCT) > 1e-12:
        raise SystemExit("近距预算端点不对")
    if abs(f_neg - TEXTBOOK_FAR_NEG_PCT) > 1e-12 or abs(f_pos - TEXTBOOK_FAR_POS_PCT) > 1e-12:
        raise SystemExit("远距预算端点不对")

    # 中间插值：1.7 m 应在两端之间（近 neg=-0.5 / pos=+1；远 neg=-1 / pos=+2）
    m_neg, m_pos = comfort_limits(1.7)
    if not (TEXTBOOK_FAR_NEG_PCT - 1e-12 <= m_neg <= TEXTBOOK_NEAR_NEG_PCT + 1e-12):
        raise SystemExit(f"中距出屏预算应在近远之间：{m_neg}")
    if not (TEXTBOOK_NEAR_POS_PCT - 1e-12 <= m_pos <= TEXTBOOK_FAR_POS_PCT + 1e-12):
        raise SystemExit(f"中距入屏预算应在近远之间：{m_pos}")

    # 舒适判定
    if not in_comfort(0.0, 3.0):
        raise SystemExit("零视差应在区内")
    if not in_comfort(-0.8, 3.0):
        raise SystemExit("远距 −0.8% 应在区内")
    if in_comfort(-1.5, 3.0):
        raise SystemExit("远距 −1.5% 应出区")
    if not in_comfort(-0.4, 0.4):
        raise SystemExit("近距 −0.4% 应在区内")
    if in_comfort(-0.8, 0.4):
        raise SystemExit("近距 −0.8% 应出区（比远距更紧）")
    if in_comfort(2.5, 3.0):
        raise SystemExit("远距 +2.5% 应出区")

    # 用户区往返
    pct = parallax_pct(MY_DISPARITY_PX, MY_SCREEN_W_PX)
    d_back = disparity_from_pct(pct, MY_SCREEN_W_PX)
    if abs(d_back - MY_DISPARITY_PX) > 1e-6:
        raise SystemExit("用户参数百分比往返不一致")

    print("自检通过")


def main():
    use_style()
    plot_vac_conflict()
    plot_budget_bars()
    plot_zone_diagram()
    plot_pitfalls()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
