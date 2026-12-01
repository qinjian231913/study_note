"""第 0 篇：同一串 RGB，为什么红得不一样。

在「色域」文件夹里运行：

    set MPLCONFIGDIR=%TEMP%\\mpl-cache
    python code/ch00_same_rgb.py

课文对照图每次都按固定的 sRGB / Display P3 / Rec.2020 示意色重画。
顶部「改这里」只影响 ch00_my_ticket.png。
本篇还不进 CIE 公式；图里的色块是「相对谁更纯」的示意，不是色度图测量值。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch00_my_ticket.png。课文三格始终是 sRGB / Display P3 / Rec.2020。
# 票根：三个 0～1 的数，像文件里的归一化 RGB。本篇练习常用 (1, 0, 0)。
MY_R = 1.0
MY_G = 0.0
MY_B = 0.0
# 选一个「颜料盒」来调：sRGB / P3 / Rec2020（大小写不敏感）
MY_BOX = "P3"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 专题锁定的原色 xy（本篇只用来做标签与自检，不画马蹄形）
PRIMARIES = {
    "sRGB": {
        "label": "sRGB / Rec.709",
        "R": (0.64, 0.33),
        "G": (0.30, 0.60),
        "B": (0.15, 0.06),
        # 示意显示色：相对谁更「纯」。你的屏若本身是小盒子，三格可能被压扁。
        "swatch": np.array([0.82, 0.18, 0.14]),
        "bottle": np.array([0.78, 0.22, 0.18]),
    },
    "P3": {
        "label": "Display P3",
        "R": (0.680, 0.320),
        "G": (0.265, 0.690),
        "B": (0.150, 0.060),
        "swatch": np.array([0.92, 0.10, 0.08]),
        "bottle": np.array([0.90, 0.12, 0.09]),
    },
    "Rec2020": {
        "label": "Rec.2020",
        "R": (0.708, 0.292),
        "G": (0.170, 0.797),
        "B": (0.131, 0.046),
        "swatch": np.array([0.98, 0.04, 0.03]),
        "bottle": np.array([0.96, 0.06, 0.04]),
    },
}

BOX_ORDER = ("sRGB", "P3", "Rec2020")
PAPER_FACE = "#fffdf8"
PEACH = "#fde8df"
TEAL_SOFT = "#e5f3f1"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def normalize_box_name(name):
    key = str(name).strip().lower().replace(" ", "").replace(".", "").replace("_", "")
    aliases = {
        "srgb": "sRGB",
        "rec709": "sRGB",
        "709": "sRGB",
        "p3": "P3",
        "displayp3": "P3",
        "rec2020": "Rec2020",
        "2020": "Rec2020",
        "bt2020": "Rec2020",
    }
    if key not in aliases:
        raise SystemExit(
            f"MY_BOX={name!r} 无法识别。请用 sRGB / P3 / Rec2020。"
        )
    return aliases[key]


def clip01(v):
    return float(np.clip(v, 0.0, 1.0))


def mix_from_ticket(box_key, r, g, b):
    """用示意瓶装色，按票根比例混出一块色。

    真正的色彩管理要走线性光与矩阵；本篇只演示「同票根、不同瓶子」。
    """
    info = PRIMARIES[box_key]
    r, g, b = clip01(r), clip01(g), clip01(b)
    # 瓶装色再往「更纯」方向走一点，方便三格拉开差别
    red = info["bottle"]
    green = np.array([0.12, 0.62, 0.28]) if box_key == "sRGB" else (
        np.array([0.08, 0.72, 0.22]) if box_key == "P3" else np.array([0.04, 0.82, 0.16])
    )
    blue = np.array([0.12, 0.22, 0.72]) if box_key == "sRGB" else (
        np.array([0.10, 0.18, 0.78]) if box_key == "P3" else np.array([0.06, 0.12, 0.88])
    )
    mixed = r * red + g * green + b * blue
    peak = mixed.max()
    if peak > 1.0:
        mixed = mixed / peak
    return np.clip(mixed, 0.0, 1.0)


def draw_ticket(ax, x, y, w, h, text="票根\n(1, 0, 0)"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.6,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color=WAVE,
        fontsize=11,
        fontweight="600",
    )


def draw_box_panel(ax, box_key, title_suffix=""):
    info = PRIMARIES[box_key]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.set_title(info["label"] + title_suffix, color=INK, fontsize=12, pad=6)

    # 颜料盒外框
    ax.add_patch(
        FancyBboxPatch(
            (0.6, 3.2),
            8.8,
            7.8,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=PAPER_FACE,
            edgecolor=INK,
            lw=1.4,
        )
    )
    ax.text(5, 10.5, "颜料盒", ha="center", va="center", color=MUTED, fontsize=11)

    # 三瓶颜料：红瓶特别标出「这盒的原色红」
    bottles = (
        (1.4, info["bottle"], "红原色", WAVE),
        (4.1, np.array([0.15, 0.55, 0.28]), "绿原色", TEAL),
        (6.8, np.array([0.18, 0.28, 0.70]), "蓝原色", MUTED),
    )
    for x0, color, name, edge in bottles:
        ax.add_patch(Rectangle((x0, 5.4), 1.8, 3.6, facecolor=color, edgecolor=edge, lw=1.5))
        ax.add_patch(Rectangle((x0 + 0.35, 9.0), 1.1, 0.55, facecolor="#d9d0c2", edgecolor=edge, lw=1.0))
        ax.text(x0 + 0.9, 4.7, name, ha="center", va="center", color=INK, fontsize=10)

    rx, ry = info["R"]
    ax.text(
        5,
        3.7,
        f"红原色示意坐标  x={rx:.3f}, y={ry:.3f}",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=9,
    )

    # 调出来的「纯红」色块（字色按亮度切换，避免亮红上白字发虚）
    swatch = info["swatch"]
    ax.add_patch(Rectangle((2.5, 0.55), 5.0, 2.2, facecolor=swatch, edgecolor=INK, lw=1.5))
    luma = 0.2126 * swatch[0] + 0.7152 * swatch[1] + 0.0722 * swatch[2]
    label_color = INK if luma > 0.45 else "#fffdf8"
    ax.text(5, 1.65, "票根 (1,0,0)\n调出的红", ha="center", va="center", color=label_color, fontsize=11)


def plot_three_boxes():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.6), layout="constrained")
    for ax, key in zip(axes, BOX_ORDER):
        draw_box_panel(ax, key)
    fig.suptitle("同一张票根 (1, 0, 0)，三个颜料盒调出的「纯红」不一样", color=INK, fontsize=13)
    save_fig(fig, "ch00_three_boxes.png")


def plot_same_ticket():
    """上：一张票根分发到三盒；下：三块示意红并排。"""
    fig = plt.figure(figsize=(10.8, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.15], hspace=0.18)

    ax_top = fig.add_subplot(grid[0, :])
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(0, 28)
    ax_top.axis("off")
    ax_top.set_title("数字是票根，色域是颜料盒", fontsize=13, pad=6)

    draw_ticket(ax_top, 6, 9, 18, 12, "同一张票根\nRGB = (1, 0, 0)\n或 (255, 0, 0)")
    ax_top.text(33, 22, "交给不同盒子", ha="center", va="center", color=MUTED, fontsize=11)

    targets = (
        (42, "sRGB", WAVE, PEACH),
        (62, "P3", TEAL, TEAL_SOFT),
        (82, "Rec.2020", INK, PAPER_FACE),
    )
    for x, name, edge, face in targets:
        ax_top.add_patch(
            FancyBboxPatch(
                (x - 7, 8),
                14,
                12,
                boxstyle="round,pad=0.02,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                lw=1.5,
            )
        )
        ax_top.text(x, 14, name, ha="center", va="center", color=edge, fontsize=12, fontweight="600")
        ax_top.add_patch(
            FancyArrowPatch(
                (25, 15),
                (x - 7.4, 14),
                arrowstyle="-|>",
                mutation_scale=11,
                color=MUTED,
                lw=1.0,
                connectionstyle="arc3,rad=0.05",
            )
        )

    ax_top.text(
        50,
        2.5,
        "票根上的数字相同；盒子里的红/绿/蓝原色不同 → 调出来的光不同",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    for col, key in enumerate(BOX_ORDER):
        ax = fig.add_subplot(grid[1, col])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        info = PRIMARIES[key]
        ax.add_patch(Rectangle((1.2, 2.2), 7.6, 5.8, facecolor=info["swatch"], edgecolor=INK, lw=1.6))
        ax.set_title(info["label"], color=INK, fontsize=12)
        rx, ry = info["R"]
        ax.text(
            5,
            0.9,
            f"原色红 ≈ ({rx:.2f}, {ry:.2f})",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=10,
        )

    save_fig(fig, "ch00_same_ticket.png")


def plot_recipe():
    """极简配方：显示的光 ≈ R·红原色 + G·绿原色 + B·蓝原色。"""
    fig, ax = plt.subplots(figsize=(9.6, 4.6), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.set_title("配方：同样的系数，乘的是不同的原色", fontsize=13, pad=8)

    # 左侧公式块
    ax.add_patch(
        FancyBboxPatch(
            (3, 8),
            42,
            24,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.5,
        )
    )
    ax.text(
        24,
        26,
        "显示的光  ≈\nR · 红原色  +  G · 绿原色  +  B · 蓝原色",
        ha="center",
        va="center",
        color=INK,
        fontsize=12,
    )
    ax.text(
        24,
        14,
        "当 (R,G,B) = (1,0,0)\n只剩下「这一盒的红原色」",
        ha="center",
        va="center",
        color=TEAL,
        fontsize=11,
    )

    # 右侧三档「只亮红」
    xs = (58, 74, 90)
    for x, key in zip(xs, BOX_ORDER):
        info = PRIMARIES[key]
        ax.add_patch(Rectangle((x - 6, 10), 12, 16, facecolor=info["swatch"], edgecolor=INK, lw=1.4))
        ax.text(x, 29.5, info["label"].split()[0], ha="center", va="center", color=INK, fontsize=10)
        ax.text(x, 6.5, "(1,0,0)", ha="center", va="center", color=MUTED, fontsize=10)

    ax.text(
        74,
        2.2,
        "系数都是 1,0,0；右边三块红仍可不同——因为「红原色」三个字在不同标准里不是同一种光",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=10,
    )
    save_fig(fig, "ch00_recipe.png")


def plot_mine():
    r, g, b = clip01(MY_R), clip01(MY_G), clip01(MY_B)
    box_key = normalize_box_name(MY_BOX)
    color = mix_from_ticket(box_key, r, g, b)
    info = PRIMARIES[box_key]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), layout="constrained")

    ax0 = axes[0]
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("你的票根", color=WAVE, fontsize=12)
    ax0.add_patch(
        FancyBboxPatch(
            (1.2, 2.2),
            7.6,
            5.6,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=PEACH,
            edgecolor=WAVE,
            lw=1.8,
        )
    )
    ax0.text(
        5,
        5,
        f"({r:.2f}, {g:.2f}, {b:.2f})\n交给 {info['label']}",
        ha="center",
        va="center",
        color=WAVE,
        fontsize=13,
        fontweight="600",
    )

    ax1 = axes[1]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("示意调色结果", color=TEAL, fontsize=12)
    ax1.add_patch(Rectangle((1.2, 2.2), 7.6, 5.6, facecolor=color, edgecolor=INK, lw=1.8))
    ax1.text(
        5,
        0.9,
        "示意色，非色度测量",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle(
        f"改这里 → {info['label']} · 票根 ({r:.2f}, {g:.2f}, {b:.2f})",
        color=INK,
        fontsize=13,
    )
    save_fig(fig, "ch00_my_ticket.png")
    print(f"你的图：盒子 {info['label']}，票根 ({r:.2f}, {g:.2f}, {b:.2f})")


def self_check():
    expected = {
        "sRGB": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
        "P3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
        "Rec2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    }
    for key, (er, eg, eb) in expected.items():
        info = PRIMARIES[key]
        if info["R"] != er or info["G"] != eg or info["B"] != eb:
            raise SystemExit(f"{key} 原色表与专题锁定值不一致")

    # (1,0,0) 应几乎等于该盒示意红瓶色（本篇 mix 规则）
    for key in BOX_ORDER:
        only_r = mix_from_ticket(key, 1, 0, 0)
        bottle = PRIMARIES[key]["bottle"]
        if np.max(np.abs(only_r - bottle)) > 1e-9:
            raise SystemExit(f"{key} 在 (1,0,0) 时应等于红瓶示意色")

    # 归一化：系数裁到 [0,1]
    if clip01(1.5) != 1.0 or clip01(-0.2) != 0.0:
        raise SystemExit("clip01 边界不对")

    if normalize_box_name("display p3") != "P3":
        raise SystemExit("盒子别名解析失败")
    if normalize_box_name("bt.2020") != "Rec2020":
        raise SystemExit("2020 别名解析失败")

    print("自检通过")


def main():
    use_style()
    plot_same_ticket()
    plot_three_boxes()
    plot_recipe()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
