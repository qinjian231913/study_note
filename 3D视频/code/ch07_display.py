"""第 7 篇：显示端——红蓝、快门、偏振、裸眼与头显。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch07_display.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch07_my_tradeoff.png。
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
# 只影响 ch07_my_tradeoff.png。课文图始终用 TEXTBOOK_* 固定参数。
MY_CROSSTALK_PCT = 8.0  # 串扰：另一眼漏过来的亮度占比（0～40）
MY_BRIGHTNESS_KEEP = 0.45  # 眼镜/屏障后单眼相对亮度（0.1～1.0）
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

TEXTBOOK_CROSSTALK = 0.08
TEXTBOOK_BRIGHTNESS = {
    "红蓝眼镜": 0.35,
    "主动快门": 0.45,
    "被动偏振": 0.42,
    "裸眼栏栅": 0.50,
    "VR 头显": 0.95,
}
PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"
LEFT_C = WAVE
RIGHT_C = TEAL


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def mix_views(left, right, crosstalk):
    """理想隔离下左眼只看 left；有串扰时混入 right 的比例 crosstalk。"""
    c = float(np.clip(crosstalk, 0.0, 1.0))
    return (1.0 - c) * left + c * right


def ghost_contrast(crosstalk):
    """串扰越大，左右差越糊：用「理想差 vs 漏光后差」的比值作对比度保留。"""
    c = float(np.clip(crosstalk, 0.0, 0.5))
    # 左右信号差 1 时，漏光后可见差 = 1 - 2c（对称串扰）
    return max(0.0, 1.0 - 2.0 * c)


def effective_brightness(keep):
    """眼镜/屏障后相对亮度，夹在 (0, 1]。"""
    return float(np.clip(keep, 0.05, 1.0))


def draw_eye(ax, cx, cy, r=0.35, color=INK):
    ax.add_patch(Circle((cx, cy), r, facecolor=PAPER, edgecolor=color, lw=1.6, zorder=3))
    ax.add_patch(Circle((cx, cy), r * 0.38, facecolor=color, edgecolor="none", zorder=4))


def plot_five_methods():
    """五种左右隔离方式一览。"""
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0), layout="constrained")
    titles = [
        "① 光谱：红蓝眼镜",
        "② 时间：主动快门",
        "③ 偏振：被动眼镜",
        "④ 空间：柱镜 / 视差屏障",
        "⑤ 分眼：头显前置屏",
    ]
    # 第六格放总口令
    for ax in axes.ravel():
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")

    # —— 红蓝 ——
    ax = axes[0, 0]
    ax.set_title(titles[0], color=WAVE, fontsize=12)
    ax.add_patch(FancyBboxPatch((1.2, 2.8), 3.2, 2.4, boxstyle="round,pad=0.08",
                                facecolor="#f8d8d0", edgecolor=WAVE, lw=1.4))
    ax.add_patch(FancyBboxPatch((5.6, 2.8), 3.2, 2.4, boxstyle="round,pad=0.08",
                                facecolor="#d0ebe8", edgecolor=TEAL, lw=1.4))
    ax.text(2.8, 4.0, "L\n红通道", ha="center", va="center", color=WAVE, fontsize=12)
    ax.text(7.2, 4.0, "R\n青通道", ha="center", va="center", color=TEAL, fontsize=12)
    ax.add_patch(Rectangle((2.0, 0.9), 1.4, 0.9, facecolor="#c24d28", edgecolor=INK, lw=0.8))
    ax.add_patch(Rectangle((6.6, 0.9), 1.4, 0.9, facecolor="#0e6b66", edgecolor=INK, lw=0.8))
    ax.text(2.7, 0.45, "左滤光", ha="center", color=MUTED, fontsize=10)
    ax.text(7.3, 0.45, "右滤光", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 6.3, "颜色当「钥匙」", ha="center", color=MUTED, fontsize=10)

    # —— 快门 ——
    ax = axes[0, 1]
    ax.set_title(titles[1], color=TEAL, fontsize=12)
    ax.add_patch(FancyBboxPatch((1.5, 4.2), 7, 1.5, boxstyle="round,pad=0.06",
                                facecolor=PEACH, edgecolor=WAVE, lw=1.3))
    ax.text(5, 4.95, "偶数帧：只亮左眼画面", ha="center", va="center", color=WAVE, fontsize=11)
    ax.add_patch(FancyBboxPatch((1.5, 2.2), 7, 1.5, boxstyle="round,pad=0.06",
                                facecolor=MINT, edgecolor=TEAL, lw=1.3))
    ax.text(5, 2.95, "奇数帧：只亮右眼画面", ha="center", va="center", color=TEAL, fontsize=11)
    ax.text(2.2, 0.9, "眼镜：开", color=WAVE, fontsize=10)
    ax.text(5.5, 0.9, "眼镜：关 → 开", color=TEAL, fontsize=10)
    ax.text(5, 6.3, "时间当「钥匙」· 亮度常腰斩", ha="center", color=MUTED, fontsize=10)

    # —— 偏振 ——
    ax = axes[0, 2]
    ax.set_title(titles[2], color=WAVE, fontsize=12)
    for i, (y, col, lab) in enumerate(
        [(4.6, WAVE, "左：一种偏振"), (2.6, TEAL, "右：正交偏振")]
    ):
        ax.add_patch(FancyBboxPatch((1.5, y - 0.55), 7, 1.3, boxstyle="round,pad=0.05",
                                    facecolor=PEACH if i == 0 else MINT,
                                    edgecolor=col, lw=1.3))
        ax.text(5, y, lab, ha="center", va="center", color=col, fontsize=12)
        # 斜线示意偏振方向
        for x in np.linspace(2.0, 8.0, 7):
            if i == 0:
                ax.plot([x - 0.25, x + 0.25], [y - 0.35, y + 0.35], color=col, lw=1.0, alpha=0.55)
            else:
                ax.plot([x - 0.25, x + 0.25], [y + 0.35, y - 0.35], color=col, lw=1.0, alpha=0.55)
    ax.text(5, 1.0, "眼镜片只放过「自己的偏振」", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 6.3, "振动方向当「钥匙」", ha="center", color=MUTED, fontsize=10)

    # —— 裸眼 ——
    ax = axes[1, 0]
    ax.set_title(titles[3], color=TEAL, fontsize=12)
    # 像素列 L R L R
    x0 = 1.2
    for i in range(8):
        col = WAVE if i % 2 == 0 else TEAL
        lab = "L" if i % 2 == 0 else "R"
        ax.add_patch(Rectangle((x0 + i * 0.95, 2.8), 0.85, 2.6,
                               facecolor=PEACH if i % 2 == 0 else MINT,
                               edgecolor=col, lw=1.0))
        ax.text(x0 + i * 0.95 + 0.42, 4.1, lab, ha="center", color=col, fontsize=10)
    # 屏障
    for i in range(4):
        ax.add_patch(Rectangle((x0 + 0.9 + i * 1.9, 1.5), 0.7, 0.9,
                               facecolor=INK, edgecolor="none", alpha=0.75))
    draw_eye(ax, 3.0, 0.7, 0.28, WAVE)
    draw_eye(ax, 7.2, 0.7, 0.28, TEAL)
    ax.text(5, 6.3, "站位对了才各看各的列", ha="center", color=MUTED, fontsize=10)

    # —— 头显 ——
    ax = axes[1, 1]
    ax.set_title(titles[4], color=WAVE, fontsize=12)
    ax.add_patch(FancyBboxPatch((0.8, 2.2), 3.8, 3.2, boxstyle="round,pad=0.1",
                                facecolor=PEACH, edgecolor=WAVE, lw=1.6))
    ax.add_patch(FancyBboxPatch((5.4, 2.2), 3.8, 3.2, boxstyle="round,pad=0.1",
                                facecolor=MINT, edgecolor=TEAL, lw=1.6))
    ax.text(2.7, 4.4, "左眼缓冲", ha="center", color=WAVE, fontsize=13)
    ax.text(7.3, 4.4, "右眼缓冲", ha="center", color=TEAL, fontsize=13)
    ax.text(2.7, 3.3, "一整块屏\n只给左眼", ha="center", color=INK, fontsize=11)
    ax.text(7.3, 3.3, "一整块屏\n只给右眼", ha="center", color=INK, fontsize=11)
    draw_eye(ax, 2.7, 1.2, 0.32, WAVE)
    draw_eye(ax, 7.3, 1.2, 0.32, TEAL)
    ax.text(5, 6.3, "物理上分眼前置 · 串扰最低", ha="center", color=MUTED, fontsize=10)

    # —— 口令格 ——
    ax = axes[1, 2]
    ax.set_title("总口令", color=INK, fontsize=12)
    ax.add_patch(FancyBboxPatch((0.6, 0.8), 8.8, 5.2, boxstyle="round,pad=0.12",
                                facecolor=PAPER, edgecolor=MUTED, lw=1.2))
    lines = [
        "显示端的活：让左眼尽量只看左图，",
        "右眼尽量只看右图。",
        "",
        "钥匙可以是：颜色 / 时间 /",
        "偏振方向 / 空间缝隙 / 两块屏。",
        "",
        "钥匙不严 → 串扰（鬼影）",
        "钥匙挡光 → 亮度腰斩",
    ]
    for i, line in enumerate(lines):
        ax.text(5, 5.4 - i * 0.52, line, ha="center", color=INK if line else MUTED, fontsize=11)

    fig.suptitle("五种隔离左右的「钥匙」", fontsize=12)
    save_fig(fig, "ch07_five_methods.png")


def plot_crosstalk_brightness():
    """串扰鬼影 + 亮度损失示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained")

    # 左：理想 vs 串扰
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("串扰：另一眼「漏」进来", color=WAVE, fontsize=13)

    # 理想左眼
    ax.add_patch(FancyBboxPatch((0.5, 4.5), 4.2, 2.8, boxstyle="round,pad=0.08",
                                facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.text(2.6, 6.5, "理想：左眼只看 L", ha="center", color=WAVE, fontsize=11)
    ax.add_patch(Circle((1.8, 5.5), 0.55, facecolor=WAVE, edgecolor=INK, lw=0.8, alpha=0.9))
    ax.text(1.8, 5.5, "近", ha="center", va="center", color="white", fontsize=10)
    ax.text(3.4, 5.5, "干净", ha="center", color=MUTED, fontsize=11)

    # 有串扰
    ax.add_patch(FancyBboxPatch((5.3, 4.5), 4.2, 2.8, boxstyle="round,pad=0.08",
                                facecolor="#f3e6df", edgecolor=MUTED, lw=1.5))
    ax.text(7.4, 6.5, "串扰：混入一点 R", ha="center", color=MUTED, fontsize=11)
    ax.add_patch(Circle((6.5, 5.5), 0.55, facecolor=WAVE, edgecolor=INK, lw=0.8, alpha=0.9))
    ax.add_patch(Circle((7.15, 5.5), 0.55, facecolor=TEAL, edgecolor=INK, lw=0.8, alpha=0.35))
    ax.text(8.4, 5.5, "鬼影", ha="center", color=TEAL, fontsize=11)

    # 公式条
    ax.add_patch(FancyBboxPatch((0.5, 0.6), 9.0, 3.2, boxstyle="round,pad=0.1",
                                facecolor=MINT, edgecolor=TEAL, lw=1.2))
    ax.text(5, 3.3, "左眼看到 ≈ (1−c)·L + c·R", ha="center", color=TEAL, fontsize=13)
    ax.text(5, 2.4, "c = 串扰比例（课文示例 c = 0.08）", ha="center", color=INK, fontsize=11)
    retain = ghost_contrast(TEXTBOOK_CROSSTALK)
    ax.text(5, 1.5, f"立体差保留 ≈ 1 − 2c = {retain:.2f}", ha="center", color=INK, fontsize=12)
    ax.text(5, 0.9, "串色：红蓝方案里颜色滤不干净，也会「染」出鬼影", ha="center", color=MUTED, fontsize=10)

    # 右：亮度腰斩
    ax = axes[1]
    names = list(TEXTBOOK_BRIGHTNESS.keys())
    vals = [TEXTBOOK_BRIGHTNESS[n] for n in names]
    colors = [WAVE, TEAL, WAVE, TEAL, WAVE]
    y = np.arange(len(names))
    ax.barh(y, vals, color=colors, height=0.55, edgecolor=INK, linewidth=0.6)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1.0, label="腰斩线 0.5")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("相对亮度（入眼 / 裸屏）")
    ax.set_title("亮度：钥匙常会挡光", color=TEAL, fontsize=13)
    for yi, v in zip(y, vals):
        ax.text(v + 0.02, yi, f"{v:.0%}", va="center", color=INK, fontsize=10)
    finish(ax)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(-0.6, len(names) - 0.4)

    fig.suptitle("串扰与亮度：显示端两大代价", fontsize=11)
    save_fig(fig, "ch07_crosstalk_brightness.png")


def plot_phone_vs_vr():
    """手机左右分屏 vs VR 头显双缓冲。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained")

    # 手机
    ax = axes[0]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("手机：一块屏左右分半", color=WAVE, fontsize=13)
    # 手机外框
    ax.add_patch(FancyBboxPatch((1.5, 1.5), 9.0, 5.2, boxstyle="round,pad=0.15",
                                facecolor="#2a241c", edgecolor=INK, lw=2.0))
    ax.add_patch(Rectangle((1.9, 1.9), 4.0, 4.4, facecolor=PEACH, edgecolor=WAVE, lw=1.2))
    ax.add_patch(Rectangle((6.1, 1.9), 4.0, 4.4, facecolor=MINT, edgecolor=TEAL, lw=1.2))
    ax.text(3.9, 4.3, "L\n半宽", ha="center", va="center", color=WAVE, fontsize=14)
    ax.text(8.1, 4.3, "R\n半宽", ha="center", va="center", color=TEAL, fontsize=14)
    ax.plot([6.0, 6.0], [1.9, 6.3], color="white", lw=2.0)
    ax.text(6, 0.7, "同屏分时/分栏 · 靠纸盒或软件拆开", ha="center", color=MUTED, fontsize=10)
    ax.text(6, 7.4, "单眼横向像素 ≈ 屏宽 / 2", ha="center", color=MUTED, fontsize=11)

    # VR
    ax = axes[1]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("VR 头显：天生一只眼一块缓冲", color=TEAL, fontsize=13)
    ax.add_patch(FancyBboxPatch((0.6, 1.8), 4.8, 4.8, boxstyle="round,pad=0.12",
                                facecolor=PEACH, edgecolor=WAVE, lw=1.8))
    ax.add_patch(FancyBboxPatch((6.6, 1.8), 4.8, 4.8, boxstyle="round,pad=0.12",
                                facecolor=MINT, edgecolor=TEAL, lw=1.8))
    ax.text(3.0, 4.5, "左眼缓冲\n满分辨率", ha="center", va="center", color=WAVE, fontsize=13)
    ax.text(9.0, 4.5, "右眼缓冲\n满分辨率", ha="center", va="center", color=TEAL, fontsize=13)
    draw_eye(ax, 3.0, 2.5, 0.35, WAVE)
    draw_eye(ax, 9.0, 2.5, 0.35, TEAL)
    ax.annotate(
        "",
        xy=(6.4, 4.2),
        xytext=(5.6, 4.2),
        arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1.4},
    )
    ax.text(6, 5.0, "物理隔开", ha="center", color=MUTED, fontsize=10)
    ax.text(6, 0.7, "串扰极低 · 亮度几乎不靠滤光片腰斩", ha="center", color=MUTED, fontsize=10)
    ax.text(6, 7.4, "隔离靠「两块屏」，不是一块屏上的钥匙", ha="center", color=MUTED, fontsize=11)

    fig.suptitle("同一对左右图：手机与头显送法不同", fontsize=11)
    save_fig(fig, "ch07_phone_vs_vr.png")


def plot_selection():
    """选型表可视化：场景 → 更合适的显示。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.2), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("选型示意：场景 → 更合适的显示方式", color=INK, fontsize=13)

    rows = [
        ("客厅看电影", "被动偏振电视", "亮度稳、可多人、眼镜便宜"),
        ("电脑/投影临时 3D", "主动快门 / 红蓝", "快门画质好；红蓝最省事但串色"),
        ("广告机 / 橱窗", "裸眼柱镜/屏障", "免戴眼镜，甜区要设计好"),
        ("手机纸盒 VR", "左右分屏 + 透镜", "一块屏硬拆两半，分辨率腰斩"),
        ("沉浸游戏 / 训练", "VR / MR 头显", "分眼缓冲，串扰最低"),
    ]
    header_y = 7.2
    ax.text(1.3, header_y, "场景", ha="center", color=MUTED, fontsize=11)
    ax.text(4.2, header_y, "更合适", ha="center", color=MUTED, fontsize=11)
    ax.text(7.6, header_y, "为什么", ha="center", color=MUTED, fontsize=11)
    ax.plot([0.4, 9.6], [6.85, 6.85], color=MUTED, lw=0.8)

    for i, (scene, choice, why) in enumerate(rows):
        y = 6.2 - i * 1.15
        bg = PEACH if i % 2 == 0 else MINT
        edge = WAVE if i % 2 == 0 else TEAL
        ax.add_patch(FancyBboxPatch((0.35, y - 0.45), 9.3, 0.95, boxstyle="round,pad=0.04",
                                    facecolor=bg, edgecolor=edge, lw=1.0))
        ax.text(1.3, y, scene, ha="center", va="center", color=INK, fontsize=11)
        ax.text(4.2, y, choice, ha="center", va="center", color=edge, fontsize=11)
        ax.text(7.6, y, why, ha="center", va="center", color=MUTED, fontsize=10)

    save_fig(fig, "ch07_selection.png")


def plot_mine():
    """用户参数：串扰与亮度对「立体差保留」和「入眼亮度」的影响。"""
    c = float(np.clip(MY_CROSSTALK_PCT, 0.0, 40.0)) / 100.0
    keep = effective_brightness(MY_BRIGHTNESS_KEEP)
    retain = ghost_contrast(c)

    # 假想左右信号：左=1（近物亮块），右=0（同一像素右眼暗）
    left_ideal = 1.0
    right_ideal = 0.0
    left_seen = mix_views(left_ideal, right_ideal, c)
    right_seen = mix_views(right_ideal, left_ideal, c)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    ax0 = axes[0]
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 7)
    ax0.axis("off")
    ax0.set_title("你的串扰 → 左眼看到什么", color=WAVE, fontsize=13)
    ax0.add_patch(FancyBboxPatch((0.8, 3.8), 3.6, 2.2, boxstyle="round,pad=0.08",
                                 facecolor=PEACH, edgecolor=WAVE, lw=1.4))
    ax0.text(2.6, 5.5, "理想 L = 1", ha="center", color=WAVE, fontsize=12)
    ax0.text(2.6, 4.6, "理想 R = 0", ha="center", color=TEAL, fontsize=12)
    ax0.add_patch(FancyBboxPatch((5.4, 3.8), 3.8, 2.2, boxstyle="round,pad=0.08",
                                 facecolor=MINT, edgecolor=TEAL, lw=1.4))
    ax0.text(7.3, 5.5, f"左眼实得 ≈ {left_seen:.2f}", ha="center", color=INK, fontsize=12)
    ax0.text(7.3, 4.6, f"右眼实得 ≈ {right_seen:.2f}", ha="center", color=INK, fontsize=12)
    ax0.add_patch(FancyBboxPatch((1.2, 0.7), 7.6, 2.4, boxstyle="round,pad=0.1",
                                 facecolor=PAPER, edgecolor=MUTED, lw=1.1))
    ax0.text(5, 2.5, f"c = {c:.0%}　立体差保留 ≈ {retain:.2f}", ha="center", color=TEAL, fontsize=13)
    ax0.text(5, 1.6, "保留越接近 1，鬼影越轻；c=0 最干净", ha="center", color=MUTED, fontsize=11)
    ax0.text(5, 1.0, f"入眼亮度保留 = {keep:.0%}", ha="center", color=WAVE, fontsize=12)

    ax1 = axes[1]
    cs = np.linspace(0, 0.4, 81)
    retains = [ghost_contrast(ci) for ci in cs]
    ax1.plot(cs * 100, retains, color=TEAL, lw=2.0, zorder=3, label="立体差保留 1−2c")
    ax1.scatter([c * 100], [retain], s=110, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.7)
    ax1.axhline(keep, color=WAVE, ls="--", lw=1.2, label=f"你的亮度保留 {keep:.0%}")
    ax1.annotate(
        f"你的点\nc={c:.0%}\n保留={retain:.2f}",
        xy=(c * 100, retain),
        xytext=(c * 100 + 6, max(0.15, retain - 0.25)),
        fontsize=10,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
    )
    finish(ax1)
    ax1.set_xlabel("串扰 c（%）")
    ax1.set_ylabel("立体差保留（0～1）")
    ax1.set_xlim(0, 40)
    ax1.set_ylim(0, 1.05)
    ax1.set_title("串扰越大，立体差越糊", color=TEAL, fontsize=13)
    ax1.legend(loc="upper right", fontsize=9)

    fig.suptitle("改这里：串扰与亮度权衡", fontsize=11)
    save_fig(fig, "ch07_my_tradeoff.png")
    print(
        f"你的参数：串扰={MY_CROSSTALK_PCT:.1f}% → 保留={retain:.3f}；"
        f"亮度保留={keep:.0%}；左眼实得={left_seen:.3f}"
    )


def self_check():
    # 无串扰：左右不混
    assert abs(mix_views(1.0, 0.0, 0.0) - 1.0) < 1e-12
    assert abs(mix_views(0.0, 1.0, 0.0) - 0.0) < 1e-12

    # 课文串扰 8%：左眼 own=L=1 other=R=0；右眼 own=R=1 other=L=0
    left = mix_views(1.0, 0.0, TEXTBOOK_CROSSTALK)
    right = mix_views(1.0, 0.0, TEXTBOOK_CROSSTALK)  # 对称：满格本眼 + 0 的另眼
    if abs(left - 0.92) > 1e-12 or abs(right - 0.92) > 1e-12:
        raise SystemExit(f"课文串扰混叠不对：L={left}, R={right}")
    # 另眼满、本眼空：只看到漏光
    leak = mix_views(0.0, 1.0, TEXTBOOK_CROSSTALK)
    if abs(leak - 0.08) > 1e-12:
        raise SystemExit(f"漏光分量不对：{leak}")

    # 对称串扰下立体差保留
    if abs(ghost_contrast(0.0) - 1.0) > 1e-12:
        raise SystemExit("c=0 时应保留 1")
    if abs(ghost_contrast(0.08) - 0.84) > 1e-12:
        raise SystemExit("c=0.08 时应保留 0.84")
    if abs(ghost_contrast(0.5) - 0.0) > 1e-12:
        raise SystemExit("c=0.5 时立体差应被抹平")

    # 亮度表：头显最高，红蓝偏低
    if TEXTBOOK_BRIGHTNESS["VR 头显"] <= TEXTBOOK_BRIGHTNESS["红蓝眼镜"]:
        raise SystemExit("头显相对亮度应高于红蓝眼镜")
    if TEXTBOOK_BRIGHTNESS["主动快门"] >= 0.9:
        raise SystemExit("快门眼镜通常明显暗于裸屏")

    # 用户区
    c = float(np.clip(MY_CROSSTALK_PCT, 0.0, 40.0)) / 100.0
    keep = effective_brightness(MY_BRIGHTNESS_KEEP)
    if not (0.0 <= c <= 0.4):
        raise SystemExit("用户串扰应在 0～40%")
    if not (0.05 <= keep <= 1.0):
        raise SystemExit("用户亮度保留应在合理范围")
    retain = ghost_contrast(c)
    if retain < 0 or retain > 1:
        raise SystemExit("立体差保留应在 0～1")

    print("自检通过")


def main():
    use_style()
    plot_five_methods()
    plot_crosstalk_brightness()
    plot_phone_vs_vr()
    plot_selection()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
