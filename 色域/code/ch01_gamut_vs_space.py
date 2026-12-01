"""第 1 篇：色域和色彩空间不是同一个词。

在「色域」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_gamut_vs_space.py

Windows 若无 .venv，可：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch01_gamut_vs_space.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch01_my_compare.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch01_my_compare.png。
# 白点选 "D65"（Display P3）或 "DCI"（影院 DCI-P3）。
# 原色三角始终用 Display P3 / DCI-P3 共用的那一套，不要改。
MY_WHITE = "D65"
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

# 锁定约定（与 AGENT_CHAPTER_GUIDE 一致）
D65 = (0.3127, 0.3290)
DCI_WHITE = (0.3140, 0.3510)  # 影院 DCI-P3 白点，勿与 Display P3 混称

# Display P3 / DCI-P3 共用原色（xy）
P3_R = (0.680, 0.320)
P3_G = (0.265, 0.690)
P3_B = (0.150, 0.060)

SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def white_of(name):
    key = str(name).strip().upper()
    if key in ("D65", "DISPLAY", "DISPLAY_P3", "DISPLAY-P3"):
        return D65, "D65（Display P3）"
    if key in ("DCI", "DCI_P3", "DCI-P3", "THEATER"):
        return DCI_WHITE, "DCI 影院白（DCI-P3）"
    raise ValueError(f"未知白点名：{name!r}，请用 D65 或 DCI")


def plot_two_words():
    """图 1-1：色域是盒子里的颜色集合；色彩空间还多两张说明书。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), layout="constrained")

    # 左：色域 = 颜料盒 / 三角里能调出的颜色
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("色域 = 能表示的颜色集合", fontsize=13, color=INK, pad=8)

    box = FancyBboxPatch(
        (1.2, 1.8),
        7.6,
        6.4,
        boxstyle="round,pad=0.15,rounding_size=0.35",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=2.0,
        zorder=1,
    )
    ax.add_patch(box)

    tri = Polygon(
        [(2.4, 2.6), (5.0, 7.4), (7.8, 3.0)],
        closed=True,
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=2.2,
        alpha=0.95,
        zorder=2,
    )
    ax.add_patch(tri)
    ax.scatter([2.4, 5.0, 7.8], [2.6, 7.4, 3.0], s=48, c=[WAVE, TEAL, "#3a5f8c"], zorder=3)
    ax.text(2.4, 2.25, "R", ha="center", va="top", fontsize=11, color=WAVE, fontweight="bold")
    ax.text(5.0, 7.65, "G", ha="center", va="bottom", fontsize=11, color=TEAL, fontweight="bold")
    ax.text(7.8, 2.65, "B", ha="center", va="top", fontsize=11, color="#3a5f8c", fontweight="bold")
    ax.text(5.0, 4.5, "盒子里\n装得下的颜色", ha="center", va="center", fontsize=12, color=INK)
    ax.text(
        5.0,
        0.7,
        "像颜料盒：问的是「能调出哪些色」",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )

    # 右：色彩空间 = 原色 + 白点 + 传递函数
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("色彩空间 = 原色 + 白点 + 传递函数", fontsize=13, color=INK, pad=8)

    for y0, color, title, body in [
        (6.6, WAVE, "① 原色", "红绿蓝各在哪\n（定盒子边界）"),
        (3.9, TEAL, "② 白点", "「纯白」落在哪\n（定中性灰）"),
        (1.2, "#3a5f8c", "③ 传递函数", "数字怎么变成光\n（编码曲线）"),
    ]:
        card = FancyBboxPatch(
            (1.0, y0),
            8.0,
            2.2,
            boxstyle="round,pad=0.12,rounding_size=0.28",
            facecolor=PAPER_CARD,
            edgecolor=color,
            linewidth=1.8,
            zorder=1,
        )
        ax.add_patch(card)
        ax.text(1.45, y0 + 1.45, title, ha="left", va="center", fontsize=13, color=color, fontweight="bold")
        ax.text(1.45, y0 + 0.65, body, ha="left", va="center", fontsize=11, color=INK)

    ax.text(
        5.0,
        0.35,
        "像菜谱：盒子有了，还要写清白点和怎么编码",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )

    fig.suptitle("两个词管的不是同一件事", fontsize=15, color=INK, y=1.02)
    save_fig(fig, "ch01_two_words.png")


def _draw_p3_axes(ax, title, white_xy, white_label, highlight=True):
    """在简化 xy 平面上画同一套 P3 三角 + 指定白点。"""
    ax.set_xlim(0.05, 0.78)
    ax.set_ylim(0.0, 0.78)
    ax.set_aspect("equal")
    ax.set_xlabel("x（色度）", fontsize=10)
    ax.set_ylabel("y（色度）", fontsize=10)
    ax.set_title(title, fontsize=12, color=INK, pad=6)
    ax.grid(True, color="#e6dccb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    xs = [P3_R[0], P3_G[0], P3_B[0]]
    ys = [P3_R[1], P3_G[1], P3_B[1]]
    tri = Polygon(
        list(zip(xs, ys)),
        closed=True,
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=2.0,
        alpha=0.9,
        zorder=2,
        label="P3 原色三角（色域边界）",
    )
    ax.add_patch(tri)
    ax.scatter(xs, ys, s=42, c=[WAVE, TEAL, "#3a5f8c"], zorder=4)
    ax.text(P3_R[0] + 0.015, P3_R[1] - 0.03, "R", color=WAVE, fontsize=10, fontweight="bold")
    ax.text(P3_G[0], P3_G[1] + 0.02, "G", color=TEAL, fontsize=10, fontweight="bold", ha="center")
    ax.text(P3_B[0] - 0.02, P3_B[1] - 0.03, "B", color="#3a5f8c", fontsize=10, fontweight="bold")

    wx, wy = white_xy
    marker_color = WAVE if highlight else MUTED
    ax.scatter([wx], [wy], s=90, c=marker_color, marker="*", zorder=5, edgecolors=INK, linewidths=0.6)
    ax.annotate(
        white_label,
        xy=(wx, wy),
        xytext=(wx + 0.08, wy + 0.08),
        fontsize=10,
        color=marker_color,
        arrowprops=dict(arrowstyle="->", color=marker_color, lw=1.2),
    )


def plot_p3_whitepoints():
    """图 1-2：同一套 P3 原色，Display P3 与 DCI-P3 白点不同。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), layout="constrained")

    _draw_p3_axes(
        axes[0],
        "Display P3：D65 白点",
        D65,
        f"D65\n({D65[0]:.4f}, {D65[1]:.4f})",
        highlight=True,
    )
    _draw_p3_axes(
        axes[1],
        "DCI-P3：影院白点",
        DCI_WHITE,
        f"DCI\n({DCI_WHITE[0]:.4f}, {DCI_WHITE[1]:.4f})",
        highlight=True,
    )

    fig.suptitle(
        "原色三角一样大，白点不一样 → 不是同一个色彩空间",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "色域边界（三角）可以相同；色彩空间还要看白点和传递函数。本专题默认白点写 D65 时指 x=0.3127, y=0.3290。",
        ha="center",
        va="top",
        fontsize=9.5,
        color=MUTED,
    )
    save_fig(fig, "ch01_p3_whitepoints.png")


def plot_recipe_stack():
    """图 1-3：三件套叠成一个色彩空间名字。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.4), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")
    ax.set_title("一个名字，底下压着三层约定", fontsize=15, color=INK, pad=6)

    layers = [
        (38, WAVE, "传递函数", "数字 → 光（sRGB 曲线、2.6 gamma…）", "改它：亮暗台阶会拧歪"),
        (22, TEAL, "白点", "D65 或 DCI 影院白", "改它：灰会偏暖或偏冷"),
        (6, "#3a5f8c", "原色 R/G/B", "定色域三角的三个角", "改它：盒子变大或变小"),
    ]
    for y, color, title, body, tip in layers:
        patch = FancyBboxPatch(
            (8, y),
            54,
            12,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor=PAPER_CARD,
            edgecolor=color,
            linewidth=2.0,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(11, y + 8.2, title, fontsize=13, color=color, fontweight="bold", va="center")
        ax.text(11, y + 4.5, body, fontsize=11, color=INK, va="center")
        ax.text(11, y + 1.8, tip, fontsize=10, color=MUTED, va="center")

    # 右侧汇总
    summary = FancyBboxPatch(
        (66, 10),
        28,
        34,
        boxstyle="round,pad=0.25,rounding_size=0.45",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=2.0,
        zorder=2,
    )
    ax.add_patch(summary)
    ax.text(80, 38, "色彩空间", ha="center", fontsize=14, color=WAVE, fontweight="bold")
    ax.text(
        80,
        30,
        "三层叠在一起\n才叫一个完整名字\n\n只谈「盒子多大」\n→ 那是色域",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.text(80, 14, "Display P3 ≠ DCI-P3", ha="center", fontsize=11, color=WAVE, fontweight="bold")

    ax.annotate(
        "",
        xy=(66, 27),
        xytext=(62, 27),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=14),
    )
    save_fig(fig, "ch01_recipe_stack.png")


def plot_my_compare():
    """只受「改这里」影响：并排放 D65 与所选白点（或强调所选）。"""
    white_xy, label = white_of(MY_WHITE)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), layout="constrained")

    _draw_p3_axes(
        axes[0],
        "对照：Display P3（D65）",
        D65,
        f"D65\n({D65[0]:.4f}, {D65[1]:.4f})",
        highlight=(white_xy == D65),
    )
    _draw_p3_axes(
        axes[1],
        f"你选的白点：{label}",
        white_xy,
        f"{label}\n({white_xy[0]:.4f}, {white_xy[1]:.4f})",
        highlight=True,
    )

    same = np.allclose(white_xy, D65)
    tip = (
        "你选的就是 Display P3 常用的 D65。三角不变，白点也不变。"
        if same
        else "三角仍是同一套 P3 原色，但白点已换成影院 DCI。这就是「同色域边界、不同色彩空间」的活例子。"
    )
    fig.suptitle(f"我的对照 · MY_WHITE = {MY_WHITE!r}", fontsize=14, color=INK, y=1.02)
    fig.text(0.5, -0.03, tip, ha="center", va="top", fontsize=10, color=MUTED)
    save_fig(fig, "ch01_my_compare.png")


def self_check():
    """断言锁定约定：D65、P3 原色、两套白点不可混。"""
    assert D65 == (0.3127, 0.3290), "D65 必须是 (0.3127, 0.3290)"
    assert DCI_WHITE == (0.3140, 0.3510), "DCI 白点写错"
    assert P3_R == (0.680, 0.320) and P3_G == (0.265, 0.690) and P3_B == (0.150, 0.060)

    d65_xy, d65_name = white_of("D65")
    dci_xy, dci_name = white_of("DCI")
    assert d65_xy == D65 and "Display" in d65_name
    assert dci_xy == DCI_WHITE and "DCI" in dci_name
    assert not np.allclose(d65_xy, dci_xy), "Display P3 与 DCI-P3 白点必须不同"

    # 色域边界（三角）相同，不等于色彩空间相同
    assert d65_xy != dci_xy

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_two_words()
    plot_p3_whitepoints()
    plot_recipe_stack()
    plot_my_compare()
    self_check()


if __name__ == "__main__":
    main()
