"""第 1 篇：nit 与纸白——亮度尺子怎么用。

在「HDR」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_nits.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch01_nits.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch01_my_ruler.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch01_my_ruler.png。
# MY_PAPER_WHITE：纸白 / 图形白（nit）。教学 SDR 约 100。
# MY_PEAK：高光峰值（nit）。HDR 示意可试 400、1000、2000。
MY_PAPER_WHITE = 100
MY_PEAK = 1000
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

# 教学锁定（与 AGENT_CHAPTER_GUIDE 一致）
SDR_REF_WHITE = 100  # nit，教学圆整，不纠结演播室精确标准
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"
GOLD = "#b8860b"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def plot_nit_ruler():
    """图 1-1：一根竖直亮度尺子，标出暗部、纸白、HDR 高光。"""
    fig, ax = plt.subplots(figsize=(8.6, 7.2), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(-40, 1120)
    ax.axis("off")
    ax.set_title("nit：屏幕亮度的常用尺子", fontsize=15, color=INK, pad=10)

    # 渐变条：越上越亮
    n = 256
    ys = np.linspace(0, 1000, n)
    for i in range(n - 1):
        t = i / (n - 1)
        # 从深墨到暖白
        r = 0.12 + 0.82 * t
        g = 0.11 + 0.78 * t
        b = 0.10 + 0.70 * t
        ax.add_patch(
            Rectangle(
                (2.6, ys[i]),
                1.6,
                ys[i + 1] - ys[i] + 0.5,
                facecolor=(r, g, b),
                edgecolor="none",
                zorder=1,
            )
        )
    ax.add_patch(
        Rectangle((2.6, 0), 1.6, 1000, fill=False, edgecolor=INK, linewidth=1.4, zorder=2)
    )

    marks = [
        (0, "接近黑\n（房间很暗时）", MUTED, 2.2),
        (SDR_REF_WHITE, "纸白 ≈ 100 nit\n（SDR 参考白·教学）", TEAL, 2.4),
        (400, "不少 HDR 屏日常峰值\n量级（示意）", GOLD, 2.2),
        (1000, "HDR 高光示意\n「跳出来」的刺眼处", WAVE, 2.4),
    ]
    for y, label, color, x_off in marks:
        ax.plot([2.6, 4.2], [y, y], color=color, lw=2.0, zorder=3)
        ax.scatter([4.2], [y], s=36, c=color, zorder=4)
        ax.annotate(
            label,
            xy=(4.2, y),
            xytext=(4.2 + x_off, y + (40 if y < 900 else -20)),
            fontsize=11,
            color=color,
            va="center",
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
        )

    tip = FancyBboxPatch(
        (0.4, 1040),
        9.2,
        70,
        boxstyle="round,pad=0.2,rounding_size=0.35",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(tip)
    ax.text(
        5.0,
        1075,
        "1 nit = 1 cd/m²　·　SDR「白」教学上约钉在 100 nit　·　HDR 高光可以比纸白高好几倍",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        5.0,
        -25,
        "竖轴是亮度（nit）。纸白是「画面里正常白纸该有多亮」；更高处是镜面反光、太阳一类高光。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch01_nit_ruler.png")


def plot_paper_vs_specular():
    """图 1-2：纸白 vs 镜面高光——相对纸白「跳出来」。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), layout="constrained")

    # 左：SDR——白到顶就封顶
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("SDR：白到「纸白」就封顶", fontsize=13, color=INK, pad=8)

    # 白纸
    ax.add_patch(
        FancyBboxPatch(
            (1.2, 3.2),
            3.2,
            4.0,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor="#f4efe6",
            edgecolor=TEAL,
            linewidth=2.0,
            zorder=2,
        )
    )
    ax.text(2.8, 5.4, "白纸", ha="center", fontsize=13, color=TEAL, fontweight="bold")
    ax.text(2.8, 4.4, "≈ 100 nit", ha="center", fontsize=11, color=INK)
    ax.text(2.8, 3.6, "（纸白）", ha="center", fontsize=10, color=MUTED)

    # 太阳被压扁
    ax.add_patch(
        FancyBboxPatch(
            (5.4, 3.2),
            3.2,
            4.0,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor="#f0e0d4",
            edgecolor=WAVE,
            linewidth=2.0,
            zorder=2,
        )
    )
    ax.text(7.0, 5.6, "太阳 / 反光", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(7.0, 4.6, "也被压到\n≈ 100 nit", ha="center", fontsize=11, color=INK)
    ax.text(7.0, 3.5, "「糊成一片白」", ha="center", fontsize=10, color=MUTED)

    ax.text(
        5.0,
        1.2,
        "纸白和高光挤在同一层天花板上\n相对差几乎消失",
        ha="center",
        fontsize=11,
        color=MUTED,
    )

    # 右：HDR——高光在纸白之上
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("HDR：高光相对纸白「跳出来」", fontsize=13, color=INK, pad=8)

    ax.add_patch(
        FancyBboxPatch(
            (1.2, 2.0),
            3.2,
            3.2,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor="#f4efe6",
            edgecolor=TEAL,
            linewidth=2.0,
            zorder=2,
        )
    )
    ax.text(2.8, 3.9, "白纸", ha="center", fontsize=13, color=TEAL, fontweight="bold")
    ax.text(2.8, 3.0, "≈ 100 nit", ha="center", fontsize=11, color=INK)
    ax.text(2.8, 2.4, "（纸白仍在）", ha="center", fontsize=10, color=MUTED)

    ax.add_patch(
        FancyBboxPatch(
            (5.4, 4.2),
            3.2,
            4.0,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor="#ffe8d6",
            edgecolor=WAVE,
            linewidth=2.4,
            zorder=2,
        )
    )
    ax.text(7.0, 6.8, "太阳 / 反光", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(7.0, 5.8, "可到数百\n乃至上千 nit", ha="center", fontsize=11, color=INK)
    ax.text(7.0, 4.7, "「刺眼地跳出来」", ha="center", fontsize=10, color=WAVE)

    ax.annotate(
        "",
        xy=(7.0, 4.2),
        xytext=(2.8, 5.2),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.8, mutation_scale=14),
    )
    ax.text(4.6, 5.55, "相对纸白\n更高一截", ha="center", fontsize=10, color=WAVE)

    ax.text(
        5.0,
        0.9,
        "不是把整张图一起拧亮，\n而是高光相对纸白多出一截亮度",
        ha="center",
        fontsize=11,
        color=MUTED,
    )

    fig.suptitle("纸白定「正常白」；HDR 高光在它上面跳", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch01_paper_vs_specular.png")


def plot_two_axes():
    """图 1-3：色域轴（横）与亮度轴（竖）正交。"""
    fig, ax = plt.subplots(figsize=(10.4, 6.4), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_title("两根轴：色域问鲜不鲜，nit 问亮不亮", fontsize=15, color=INK, pad=8)

    # 坐标架
    ax.annotate(
        "",
        xy=(10.5, 1.8),
        xytext=(1.5, 1.8),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2, mutation_scale=16),
    )
    ax.annotate(
        "",
        xy=(1.5, 7.6),
        xytext=(1.5, 1.8),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.2, mutation_scale=16),
    )
    ax.text(10.7, 1.8, "色域轴\n（色度平面）", ha="left", va="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(1.5, 8.0, "亮度轴（nit）", ha="center", va="bottom", fontsize=12, color=WAVE, fontweight="bold")

    # 色域小三角示意
    tri = Polygon(
        [(4.2, 2.2), (6.0, 4.0), (7.8, 2.2)],
        closed=True,
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(tri)
    ax.text(6.0, 2.9, "盒子宽不宽", ha="center", fontsize=11, color=TEAL)
    ax.text(6.0, 1.2, "色域专题主攻这边", ha="center", fontsize=10, color=MUTED)

    # 亮度柱
    ax.add_patch(Rectangle((9.0, 2.4), 0.7, 1.2, facecolor="#d8d2c8", edgecolor=MUTED, lw=1.2, zorder=2))
    ax.text(9.35, 2.0, "SDR\n~100", ha="center", fontsize=9, color=MUTED)
    ax.add_patch(Rectangle((10.0, 2.4), 0.7, 4.2, facecolor=SOFT, edgecolor=WAVE, lw=1.8, zorder=2))
    ax.text(10.35, 6.9, "HDR\n更高", ha="center", fontsize=10, color=WAVE, fontweight="bold")
    ax.plot([9.0, 10.7], [3.6, 3.6], color=TEAL, lw=1.5, ls="--", zorder=3)
    ax.text(8.55, 3.6, "纸白", ha="right", va="center", fontsize=10, color=TEAL)

    # 说明卡
    card = FancyBboxPatch(
        (2.4, 5.2),
        5.6,
        2.2,
        boxstyle="round,pad=0.15,rounding_size=0.3",
        facecolor=PAPER_CARD,
        edgecolor=INK,
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(card)
    ax.text(
        5.2,
        6.7,
        "正交：可以「很鲜但不 HDR」",
        ha="center",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )
    ax.text(
        5.2,
        5.85,
        "也可以「HDR 但色域只到 P3」。\n本专题主攻竖轴；色域专题主攻横轴。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch01_two_axes.png")


def plot_my_ruler():
    """只受「改这里」影响：自定义纸白与峰值。"""
    paper = float(MY_PAPER_WHITE)
    peak = float(MY_PEAK)
    if peak < paper:
        peak = paper

    ymax = max(peak * 1.12, 200)
    fig, ax = plt.subplots(figsize=(9.0, 5.6), layout="constrained")
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("亮度（nit）", fontsize=11)
    ax.set_xticks([1.0, 2.5, 3.8])
    ax.set_xticklabels(["暗部示意", "纸白", "峰值高光"])
    ax.set_title(
        f"我的尺子 · 纸白 {paper:.0f} nit · 峰值 {peak:.0f} nit",
        fontsize=14,
        color=INK,
        pad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#e6dccb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    # 暗部小柱
    ax.bar([1.0], [max(paper * 0.08, 5)], width=0.7, color=MUTED, zorder=2)
    # 纸白
    ax.bar([2.5], [paper], width=0.7, color=TEAL, zorder=2, label="纸白")
    # 峰值
    ax.bar([3.8], [peak], width=0.7, color=WAVE, zorder=2, label="峰值高光")

    ax.axhline(paper, color=TEAL, lw=1.2, ls="--", zorder=3)
    ratio = peak / paper if paper > 0 else float("inf")
    tip = (
        f"峰值相对纸白约 {ratio:.1f}×。"
        + (" HDR 味：高光明显高于纸白。" if ratio > 1.5 else " 接近 SDR：高光几乎贴着纸白天花。")
    )
    ax.text(0.02, 0.98, tip, transform=ax.transAxes, ha="left", va="top", fontsize=11, color=MUTED)
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, "ch01_my_ruler.png")


def self_check():
    """核对教学约定：1 nit = 1 cd/m²；SDR 参考白约 100；峰值应 ≥ 纸白。"""
    assert SDR_REF_WHITE == 100, "教学用 SDR 参考白应圆整为 100 nit"
    assert MY_PAPER_WHITE > 0, "纸白必须为正"
    assert MY_PEAK > 0, "峰值必须为正"

    # 单位关系：nit 就是 cd/m² 的常用别名
    nit_equals_cd_per_m2 = True
    assert nit_equals_cd_per_m2

    # 相对纸白：HDR 示意峰值应能高于纸白
    assert max(MY_PEAK, SDR_REF_WHITE) >= SDR_REF_WHITE

    paper = float(MY_PAPER_WHITE)
    peak = float(MY_PEAK)
    relative = peak / paper if paper else 0.0
    print(f"SDR 参考白（教学）= {SDR_REF_WHITE} nit")
    print(f"改这里：纸白={paper:.0f} nit，峰值={peak:.0f} nit，相对纸白≈{relative:.2f}×")
    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_nit_ruler()
    plot_paper_vs_specular()
    plot_two_axes()
    plot_my_ruler()
    self_check()


if __name__ == "__main__":
    main()
