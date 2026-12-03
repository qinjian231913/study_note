"""第 0 篇：为什么计算机要碰复数。

在「复数在计算机领域的应用」文件夹里运行：

    .venv\\Scripts\\python code\\ch00_why_complex.py

课文对照图按固定场景重画。顶部「改这里」只影响 ch00_my_two_pack.png。
本篇几乎不算公式；图只帮助建立「一个数装两个量」的直觉。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch00_my_two_pack.png。课文图始终用固定示例。
# 把「一个盒子」想成：模长（大小）+ 角度（朝哪）。角度用度。
MY_RADIUS = 1.2
MY_ANGLE_DEG = 55.0
# 选一个入口标签：rotate / oscillate / spectrum（大小写不敏感）
MY_DOOR = "rotate"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

PAPER_FACE = "#fffdf8"
PEACH = "#fde8df"
TEAL_SOFT = "#e5f3f1"
INK_SOFT = "#efeae2"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def deg2rad(d):
    return float(d) * np.pi / 180.0


def door_label(name):
    key = str(name).strip().lower()
    mapping = {
        "rotate": "旋转入口",
        "oscillate": "振荡入口",
        "spectrum": "频谱入口",
        "旋转": "旋转入口",
        "振荡": "振荡入口",
        "频谱": "频谱入口",
    }
    if key not in mapping:
        raise ValueError(
            f"MY_DOOR={name!r} 不认识。请用 rotate / oscillate / spectrum"
        )
    return mapping[key]


def _round_box(ax, xy, wh, face, edge, title, lines, title_color=None):
    x, y = xy
    w, h = wh
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=face,
            edgecolor=edge,
            lw=1.4,
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.28,
        title,
        ha="center",
        va="top",
        color=title_color or edge,
        fontsize=11,
        fontweight="600",
        zorder=3,
    )
    for i, line in enumerate(lines):
        ax.text(
            x + w / 2,
            y + h - 0.65 - i * 0.32,
            line,
            ha="center",
            va="top",
            color=INK,
            fontsize=10,
            zorder=3,
        )


def plot_three_doors():
    """三个生活/工程入口：旋转、振荡、频谱。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))

    # --- 左：旋转一张图 / 一个点 ---
    ax = axes[0]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("入口 A · 旋转", color=WAVE, fontsize=12, fontweight="600")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=MUTED, lw=1.0, ls="--"))
    ax.axhline(0, color=GRID_SOFT, lw=0.8)
    ax.axvline(0, color=GRID_SOFT, lw=0.8)
    # 原箭头（横）
    ax.annotate(
        "",
        xy=(1.0, 0.0),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6, mutation_scale=14),
    )
    ax.text(1.08, -0.18, "原方向", color=MUTED, fontsize=9)
    # 转后箭头
    ang = deg2rad(50)
    ax.annotate(
        "",
        xy=(np.cos(ang), np.sin(ang)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.2, mutation_scale=16),
    )
    ax.add_patch(
        Arc(
            (0, 0),
            0.7,
            0.7,
            theta1=0,
            theta2=50,
            color=TEAL,
            lw=1.5,
        )
    )
    ax.text(0.55, 0.28, "转 θ", color=TEAL, fontsize=10)
    ax.text(0, -1.45, "平面上转一个角", ha="center", color=MUTED, fontsize=10)

    # --- 中：振荡 / 正弦 ---
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("入口 B · 振荡", color=TEAL, fontsize=12, fontweight="600")
    t = np.linspace(0, 2 * np.pi, 200)
    xs = 0.08 + 0.84 * (t / (2 * np.pi))
    ys = 0.55 + 0.28 * np.sin(t)
    ax.plot(xs, ys, color=TEAL, lw=2.0)
    ax.axhline(0.55, color=MUTED, lw=0.7, ls=":")
    # 旁侧小箭头：振幅 + 相位
    ax.add_patch(
        FancyBboxPatch(
            (0.12, 0.08),
            0.76,
            0.22,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.2,
        )
    )
    ax.text(
        0.5,
        0.19,
        "要记：振幅多大 · 从哪起步",
        ha="center",
        va="center",
        color=INK,
        fontsize=10,
    )
    ax.text(0.5, 0.92, "一条正弦在抖", ha="center", color=MUTED, fontsize=10)

    # --- 右：频谱格子 ---
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("入口 C · 频谱", color=INK, fontsize=12, fontweight="600")
    # 几根竖条表示幅度
    freqs = [0.18, 0.34, 0.50, 0.66, 0.82]
    heights = [0.25, 0.55, 0.38, 0.72, 0.30]
    for x, h in zip(freqs, heights):
        ax.add_patch(
            Rectangle(
                (x - 0.05, 0.22),
                0.10,
                h,
                facecolor=PEACH if h < 0.6 else WAVE,
                edgecolor=WAVE,
                lw=1.0,
                alpha=0.85,
            )
        )
    # 高亮一根：旁边写相位
    ax.annotate(
        "这格还有相位",
        xy=(0.66, 0.22 + 0.72),
        xytext=(0.78, 0.88),
        fontsize=9,
        color=INK,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0),
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.10, 0.04),
            0.80,
            0.14,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=INK_SOFT,
            edgecolor=INK,
            lw=1.0,
        )
    )
    ax.text(
        0.5,
        0.11,
        "每个频率桶：幅度 + 相位",
        ha="center",
        va="center",
        color=INK,
        fontsize=10,
    )

    fig.suptitle(
        "三件不同的事，底下都在问：怎样同时管住「大小」和「朝向」？",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch00_three_doors.png")


# 柔和网格色（局部用，不改 plot_style）
GRID_SOFT = "#e6dccb"


def plot_two_in_one():
    """一个数装两个量：拆成「两个实数」vs「一个盒子」。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # 左：两个分开的量
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("分开存：两个实数", color=MUTED, fontsize=12)

    _round_box(
        ax,
        (0.6, 5.8),
        (3.8, 3.2),
        PEACH,
        WAVE,
        "格子 A",
        ["实部 a", "（左右）"],
        WAVE,
    )
    _round_box(
        ax,
        (5.4, 5.8),
        (3.8, 3.2),
        TEAL_SOFT,
        TEAL,
        "格子 B",
        ["虚部 b", "（上下）"],
        TEAL,
    )
    ax.annotate(
        "",
        xy=(5.2, 7.4),
        xytext=(4.6, 7.4),
        arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.4),
    )
    ax.text(
        5,
        4.8,
        "也能工作，但「转一下 / 叠一下」时\n你要自己盯住两格一起变",
        ha="center",
        va="top",
        color=MUTED,
        fontsize=10,
    )
    ax.text(
        5,
        2.2,
        "像左右口袋各装一块：\n掏出来还要自己配对",
        ha="center",
        color=INK,
        fontsize=11,
    )

    # 右：一个盒子
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("合在一起：一个复数盒子", color=WAVE, fontsize=12)

    ax.add_patch(
        FancyBboxPatch(
            (1.5, 4.2),
            7.0,
            4.6,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=PAPER_FACE,
            edgecolor=WAVE,
            lw=2.0,
            zorder=2,
        )
    )
    ax.text(
        5,
        8.3,
        "一个数 z",
        ha="center",
        color=WAVE,
        fontsize=13,
        fontweight="600",
        zorder=3,
    )
    ax.text(
        5,
        7.4,
        "里面同时装着两个量",
        ha="center",
        color=INK,
        fontsize=11,
        zorder=3,
    )

    # 两种读法小标签
    ax.add_patch(
        FancyBboxPatch(
            (2.0, 5.5),
            2.8,
            1.4,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.2,
            zorder=3,
        )
    )
    ax.text(3.4, 6.4, "读法 1", ha="center", color=WAVE, fontsize=10, fontweight="600", zorder=4)
    ax.text(3.4, 5.85, "a 与 b", ha="center", color=INK, fontsize=11, zorder=4)

    ax.add_patch(
        FancyBboxPatch(
            (5.2, 5.5),
            2.8,
            1.4,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.2,
            zorder=3,
        )
    )
    ax.text(6.6, 6.4, "读法 2", ha="center", color=TEAL, fontsize=10, fontweight="600", zorder=4)
    ax.text(6.6, 5.85, "大小与朝向", ha="center", color=INK, fontsize=11, zorder=4)

    ax.text(
        5,
        3.2,
        "乘法一拧：整盒一起转、一起缩放\n（细节后面篇章再讲）",
        ha="center",
        color=INK,
        fontsize=11,
    )
    ax.text(
        5,
        1.5,
        "像一个信封里夹着两张纸条：\n寄出、叠加时当一整份处理",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("核心动机：一个数，装两个量", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_two_in_one.png")


def plot_roadmap():
    """整套路线门牌预告。"""
    fig, ax = plt.subplots(figsize=(10.6, 4.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    stages = [
        (0.4, "认与算", "第 0–3 篇", "平面 · 四则 · 极式", PEACH, WAVE),
        (4.2, "转与波", "第 4–6 篇", "欧拉 · 旋转 · 相量", TEAL_SOFT, TEAL),
        (8.0, "接到工程", "第 7–8 篇", "频谱读数 · 综合练", INK_SOFT, INK),
    ]
    for x, title, span, detail, face, edge in stages:
        ax.add_patch(
            FancyBboxPatch(
                (x, 2.2),
                3.4,
                2.8,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                lw=1.6,
            )
        )
        ax.text(x + 1.7, 4.5, title, ha="center", color=edge, fontsize=13, fontweight="600")
        ax.text(x + 1.7, 3.85, span, ha="center", color=INK, fontsize=11)
        ax.text(x + 1.7, 3.1, detail, ha="center", color=MUTED, fontsize=10)

    # 箭头
    for x in (3.7, 7.5):
        ax.annotate(
            "",
            xy=(x + 0.4, 3.6),
            xytext=(x, 3.6),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6, mutation_scale=12),
        )

    ax.text(
        6,
        1.3,
        "本篇只认门牌：先弄清「为什么要碰」，下一篇再走进复平面。",
        ha="center",
        color=INK,
        fontsize=11,
    )
    ax.text(
        6,
        0.5,
        "不抢题：完整 DFT → 傅里叶专题；三维姿态 → 四元数专题。",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("三条主线的门牌（本篇先认识，不算细账）", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_roadmap.png")


def plot_mine():
    """「改这里」：模长 + 角度 → 平面箭头，并旁注两种读法。"""
    r = float(MY_RADIUS)
    ang_deg = float(MY_ANGLE_DEG)
    ang = deg2rad(ang_deg)
    a = r * np.cos(ang)
    b = r * np.sin(ang)
    door = door_label(MY_DOOR)

    fig = plt.figure(figsize=(10.2, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    lim = max(1.8, abs(r) + 0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"我的盒子（{door}）", color=INK, fontsize=12)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(True, color=GRID_SOFT, lw=0.7)
    ax.add_patch(Circle((0, 0), abs(r), fill=False, ec=MUTED, lw=0.9, ls="--"))
    ax.annotate(
        "",
        xy=(a, b),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.4, mutation_scale=18),
    )
    ax.plot([a], [b], "o", color=TEAL, ms=7, zorder=5)
    if abs(ang_deg) > 1e-6:
        theta1, theta2 = (0, ang_deg) if ang_deg >= 0 else (ang_deg, 0)
        ax.add_patch(
            Arc(
                (0, 0),
                0.55 * abs(r) + 0.2,
                0.55 * abs(r) + 0.2,
                theta1=theta1,
                theta2=theta2,
                color=TEAL,
                lw=1.5,
            )
        )
    ax.text(
        a * 1.08 if abs(a) > 0.05 else 0.15,
        b * 1.08 if abs(b) > 0.05 else 0.15,
        f"({a:.2f}, {b:.2f})",
        color=INK,
        fontsize=10,
    )
    ax.set_xlabel("实部方向 →", color=MUTED)
    ax.set_ylabel("虚部方向 →", color=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("两种读法（受「改这里」影响）", color=INK, fontsize=12)

    _round_box(
        ax2,
        (0.5, 6.2),
        (9.0, 3.0),
        PEACH,
        WAVE,
        "读法 1 · 直角坐标",
        [f"a（实部）= {a:.3f}", f"b（虚部）= {b:.3f}"],
        WAVE,
    )
    _round_box(
        ax2,
        (0.5, 2.4),
        (9.0, 3.0),
        TEAL_SOFT,
        TEAL,
        "读法 2 · 大小与朝向",
        [f"模长 r = {abs(r):.3f}", f"角度 θ = {ang_deg:.1f}°"],
        TEAL,
    )
    ax2.text(
        5,
        1.2,
        "同一份信息 · 两种拆法\n改 r 或 θ，左边箭头和右边数字一起变",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("一个数装两个量：拧角度、改大小", color=INK, fontsize=13)
    save_fig(fig, "ch00_my_two_pack.png")


def self_check():
    # 直角 ↔ 极坐标一致性
    r, ang = 2.0, deg2rad(30.0)
    a, b = r * np.cos(ang), r * np.sin(ang)
    assert abs(np.hypot(a, b) - r) < 1e-9, "模长应还原"
    assert abs(np.arctan2(b, a) - ang) < 1e-9, "辐角应还原"

    # 零角度应落在正实轴
    a0 = 1.5 * np.cos(0.0)
    b0 = 1.5 * np.sin(0.0)
    assert abs(a0 - 1.5) < 1e-12 and abs(b0) < 1e-12

    # 「改这里」可解析
    _ = door_label(MY_DOOR)
    _ = float(MY_RADIUS)
    _ = float(MY_ANGLE_DEG)

    needed = [
        "ch00_three_doors.png",
        "ch00_two_in_one.png",
        "ch00_roadmap.png",
        "ch00_my_two_pack.png",
    ]
    for name in needed:
        path = FIG / name
        assert path.exists() and path.stat().st_size > 1000, f"缺少或过小：{path}"

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_three_doors()
    plot_two_in_one()
    plot_roadmap()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
