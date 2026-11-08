"""第 1 篇：三条分辨率，不要加成一个数。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_pipeline.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch01_my_scale.png；课文对照图按固定参数重画。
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
# 只影响 ch01_my_scale.png。屏幕宽一般保持 1920。
# 把眼缓冲改成 1000（放大）、1920（合适）、2200（合适余量）或 2560（浪费）再看这张图。
MY_SCREEN_W = 1920
MY_EYE_W = 1400
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文对照图用的固定屏幕。不要跟着「改这里」走。
SCREEN_W = 1920
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def scale_ratio(screen_w, eye_w):
    """眼缓冲宽除以屏幕宽。1 表示一样宽。"""
    return eye_w / screen_w


def margin_limit(screen_w):
    """合适余量的上沿：屏幕的 1.3 倍。用 13/10，避免 1.3 这个小数漂掉。"""
    return screen_w * 13 / 10


def verdict(screen_w, eye_w):
    """给定屏幕宽与眼缓冲宽，判定这一次贴图。

    放大：眼缓冲 < 屏幕。相片比相框窄，塞进去要拉大。
    合适：屏幕 ≤ 眼缓冲 ≤ 1.3×屏幕。差不多一样宽，多一点点留给滤波和镜片。
    浪费：再大。要明显缩小，多画的点常常是插出来的。
    """
    if eye_w < screen_w:
        return "放大"
    if eye_w * 10 <= screen_w * 13:
        return "合适"
    return "浪费"


def verdict_color(kind):
    if kind == "合适":
        return TEAL
    return WAVE


def _grid_in_box(ax, x, y, w, h, cols, rows, color, lw=0.6):
    for i in range(1, cols):
        xx = x + w * i / cols
        ax.plot([xx, xx], [y, y + h], color=color, lw=lw, solid_capstyle="butt")
    for j in range(1, rows):
        yy = y + h * j / rows
        ax.plot([x, x + w], [yy, yy], color=color, lw=lw, solid_capstyle="butt")


def _arrow(ax, x0, x1, y, text):
    ax.annotate(
        "",
        xy=(x1, y),
        xytext=(x0, y),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=12),
        zorder=3,
    )
    ax.text((x0 + x1) / 2, y + 1.5, text, ha="center", va="bottom", fontsize=9, color=MUTED)


def plot_pipeline():
    """图 1-1：全景 → 按视线截取 → 眼缓冲 → 镜片网格 → 1920×1920。"""
    fig, ax = plt.subplots(figsize=(12.6, 6.8), layout="constrained")
    ax.axis("off")
    ax.set_xlim(0, 126)
    ax.set_ylim(0, 68)
    ax.set_title("三张图是先后，不是三个数相加", fontsize=15, color=INK, pad=6)

    # 五站从左到右。生活顺序：大照片 → 裁小块 → 洗成相片 → 网格再取一次 → 塞进相框。
    stations = [
        (2, "1  片源纹理", "整张 360 的一帧"),
        (27, "2  按视线截取", "只留眼前这一窗"),
        (52, "3  眼缓冲", "洗成一张平面图"),
        (77, "4  镜片网格", "再取一次颜色"),
        (102, "5  面板像素", "塞进固定相框"),
    ]
    for x, title, sub in stations:
        ax.text(x + 10, 63.2, title, ha="center", va="center", fontsize=12, color=INK, fontweight="bold")
        ax.text(x + 10, 59.6, sub, ha="center", va="center", fontsize=10, color=MUTED)

    # --- 1 全景皮，盖住整个球 ---
    ax.add_patch(Circle((8.2, 46.6), 3.1, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.2))
    ax.text(8.2, 46.6, "球", ha="center", va="center", fontsize=9, color=TEAL)
    pano_x, pano_y, pano_w, pano_h = 4.2, 32.2, 16.6, 8.3
    ax.add_patch(Rectangle((pano_x, pano_y), pano_w, pano_h, facecolor=PAPER_CARD, edgecolor=INK, lw=1.2))
    _grid_in_box(ax, pano_x, pano_y, pano_w, pano_h, 8, 4, "#cfc4b2", 0.5)
    ax.add_patch(
        Rectangle((pano_x + 6.2, pano_y + 2.3), 4.4, 3.6, facecolor=WAVE, edgecolor=WAVE, lw=1.0, alpha=0.85)
    )
    ax.text(12.5, 29.4, "7680×3840 或 5248×2624", ha="center", fontsize=8.5, color=INK)
    ax.text(12.5, 26.8, "暖色小块才是眼前", ha="center", fontsize=8.5, color=WAVE)

    _arrow(ax, 22.2, 26.6, 40.5, "截取")

    # --- 2 裁出来的窗口 ---
    ax.add_patch(
        FancyBboxPatch(
            (28.2, 33.5),
            17.6,
            14.5,
            boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor="#f7f1e8",
            edgecolor=MUTED,
            lw=1.0,
            linestyle=(0, (3, 2)),
        )
    )
    ax.add_patch(Rectangle((32.4, 36.2), 9.2, 8.4, facecolor=SOFT, edgecolor=WAVE, lw=1.6))
    _grid_in_box(ax, 32.4, 36.2, 9.2, 8.4, 4, 4, WAVE, 0.7)
    ax.text(37.0, 30.6, "大图上的其余像素", ha="center", fontsize=8.5, color=MUTED)
    ax.text(37.0, 28.2, "这一帧不进眼睛", ha="center", fontsize=8.5, color=MUTED)

    _arrow(ax, 47.2, 51.6, 40.5, "画进去")

    # --- 3 眼缓冲，宽是旋钮 ---
    ax.add_patch(Rectangle((54.0, 31.6), 16.0, 16.0, facecolor=SOFT, edgecolor=WAVE, lw=1.6))
    _grid_in_box(ax, 54.0, 31.6, 16.0, 16.0, 6, 6, "#a33b1c", 0.55)
    ax.text(62.0, 39.6, "宽可调", ha="center", va="center", fontsize=11, color=WAVE, fontweight="bold")
    ax.text(62.0, 28.6, "例如 1000 / 1920 / 2560", ha="center", fontsize=8.5, color=INK)
    ax.text(62.0, 26.2, "一只眼睛一张", ha="center", fontsize=8.5, color=MUTED)

    _arrow(ax, 72.2, 76.6, 40.5, "再采样")

    # --- 4 镜片网格：桶形弯一弯，表示「再取一次」 ---
    cx, cy, radius = 87.0, 39.6, 8.0
    lens = Circle((cx, cy), radius, facecolor=PAPER_CARD, edgecolor=TEAL, lw=1.5, zorder=2)
    ax.add_patch(lens)
    k = 0.22
    ts = np.linspace(-1.0, 1.0, 28)
    for i in range(5):
        p = -1.0 + 2.0 * i / 4.0
        xs, ys = [], []
        for t in ts:
            rr = p * p + t * t
            xs.append(cx + p * (1 + k * rr) * radius * 0.72)
            ys.append(cy + t * (1 + k * rr) * radius * 0.72)
        ax.plot(xs, ys, color=TEAL, lw=0.8, zorder=3)
        xs, ys = [], []
        for t in ts:
            rr = t * t + p * p
            xs.append(cx + t * (1 + k * rr) * radius * 0.72)
            ys.append(cy + p * (1 + k * rr) * radius * 0.72)
        ax.plot(xs, ys, color=TEAL, lw=0.8, zorder=3)
    ax.text(87.0, 28.6, "网格会再取一次颜色", ha="center", fontsize=8.5, color=TEAL)
    ax.text(87.0, 26.2, "怎么弯，留到第 9 篇", ha="center", fontsize=8.5, color=MUTED)

    _arrow(ax, 97.2, 101.6, 40.5, "贴上")

    # --- 5 面板 ---
    ax.add_patch(
        FancyBboxPatch(
            (104.2, 30.8),
            17.2,
            17.2,
            boxstyle="round,pad=0.12,rounding_size=0.5",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.8,
        )
    )
    ax.text(112.8, 41.2, "1920", ha="center", va="center", fontsize=14, color=TEAL, fontweight="bold")
    ax.text(112.8, 37.6, "×1920", ha="center", va="center", fontsize=14, color=TEAL, fontweight="bold")
    ax.text(112.8, 27.4, "相框大小先固定", ha="center", fontsize=8.5, color=INK)
    ax.text(112.8, 25.0, "用来比较前面的宽", ha="center", fontsize=8.5, color=MUTED)

    ax.add_patch(
        FancyBboxPatch(
            (2.0, 2.2),
            122.0,
            16.2,
            boxstyle="round,pad=0.2,rounding_size=0.5",
            facecolor="#f7f1e8",
            edgecolor="#e3d9c8",
            lw=0.8,
        )
    )
    ax.text(
        63.0,
        13.6,
        "生活顺序：先拍一张盖住整个房间的大照片，再按视线裁出眼前这一小块、洗成另一张相片，最后才塞进相框。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        63.0,
        8.6,
        "片源宽、眼缓冲宽、屏幕宽是三张图各自的宽。要分开看。加在一起，得不出清不清楚。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    ax.text(
        63.0,
        4.4,
        "多余的大缩放，出在第 3 站和第 5 站对不齐的时候：1000 要放大，2560 要缩小。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=WAVE,
    )

    save_fig(fig, "ch01_pipeline.png")


def _paint_case(ax, eye_w, screen_w):
    """把一张眼缓冲贴进固定大小的屏幕方框，用格子粗细表示放大或缩小。"""
    kind = verdict(screen_w, eye_w)
    color = verdict_color(kind)
    ratio = scale_ratio(screen_w, eye_w)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.4)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(f"{eye_w}  →  {screen_w}\n{kind}    r ≈ {ratio:.2f}", color=color, fontsize=13, pad=8)

    frame = FancyBboxPatch(
        (1.15, 3.15),
        7.7,
        7.7,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=PAPER_CARD,
        edgecolor=color,
        lw=2.0,
    )
    ax.add_patch(frame)

    n = int(round(8 * eye_w / screen_w))
    n = max(4, min(15, n))
    inset = 0.28
    left, bottom = 1.15 + inset, 3.15 + inset
    side = 7.7 - 2 * inset
    cell = side / n
    gap = min(0.07, cell * 0.18)
    for i in range(n):
        for j in range(n):
            invented = kind == "浪费" and (i + j) % 3 == 0
            if kind == "放大":
                fc = "#f0b79a"
            elif kind == "合适":
                fc = "#b7ddd8"
            else:
                fc = "#f6d0c2" if invented else "#e4d2c0"
            ax.add_patch(
                Rectangle(
                    (left + i * cell + gap / 2, bottom + j * cell + gap / 2),
                    cell - gap,
                    cell - gap,
                    facecolor=fc,
                    edgecolor="none",
                )
            )

    note = {
        "放大": "格子少，被拉大\n一块变大，边缘发虚",
        "合适": "格子和相框差不多\n少做一次大缩放",
        "浪费": "浅色是插出来的点\n缩回同一块屏，常常更软",
    }[kind]
    ax.text(5.0, 2.15, note, ha="center", va="center", fontsize=10, color=INK, linespacing=1.35)

    # 宽度条：暖色或青色是眼缓冲，青色竖线是屏幕。
    max_ref = 3200
    x0, unit = 1.15, 7.7 / max_ref
    eye_len = unit * eye_w
    screen_len = unit * screen_w
    ax.add_patch(Rectangle((x0, 0.55), eye_len, 0.38, facecolor=color, edgecolor="none"))
    ax.plot([x0 + screen_len, x0 + screen_len], [0.38, 1.15], color=TEAL, lw=1.5)
    ax.text(x0, 0.18, f"眼缓冲 {eye_w}", ha="left", va="bottom", fontsize=8.5, color=color)
    ax.text(x0 + screen_len, 1.22, "屏", ha="center", va="bottom", fontsize=8, color=TEAL)


def plot_three_scales():
    """图 1-2：1000 / 1920 / 2560 贴到同一块 1920 屏。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5.8), layout="constrained")
    fig.suptitle("同一块 1920×1920 的屏，三种眼缓冲", fontsize=15, color=INK)
    for ax, eye_w in zip(axes, (1000, 1920, 2560)):
        _paint_case(ax, eye_w, SCREEN_W)
    save_fig(fig, "ch01_three_scales.png")


def plot_my_scale(screen_w, eye_w):
    """「改这里」的那张图：当前这对宽，落在放大、合适还是浪费。"""
    kind = verdict(screen_w, eye_w)
    color = verdict_color(kind)
    ratio = scale_ratio(screen_w, eye_w)
    limit = margin_limit(screen_w)

    fig = plt.figure(figsize=(11.2, 5.6), layout="constrained")
    ax_pic = fig.add_subplot(1, 2, 1)
    ax_line = fig.add_subplot(1, 2, 2)
    fig.suptitle(f"改这里：眼缓冲 {eye_w}，屏幕 {screen_w}  →  {kind}", fontsize=14, color=color)

    _paint_case(ax_pic, eye_w, screen_w)

    right = max(3600, eye_w * 1.2, limit * 1.35)
    ax_line.set_xlim(0, right)
    ax_line.set_ylim(0, 2.3)
    ax_line.axvspan(0, screen_w, color=SOFT, alpha=0.95, zorder=0)
    ax_line.axvspan(screen_w, limit, color=TEAL_SOFT, alpha=0.95, zorder=0)
    ax_line.axvspan(limit, right, color="#f8e4dc", alpha=0.95, zorder=0)
    ax_line.axvline(screen_w, color=TEAL, lw=1.2, ls="--", zorder=2)
    ax_line.axvline(limit, color=WAVE, lw=1.0, ls=":", zorder=2)
    ax_line.plot([eye_w], [0.78], "o", ms=13, color=color, zorder=4)
    ax_line.annotate(
        f"{eye_w}\nr ≈ {ratio:.2f}",
        xy=(eye_w, 0.78),
        xytext=(eye_w, 1.85),
        ha="center",
        va="bottom",
        fontsize=11,
        color=color,
        arrowprops=dict(arrowstyle="-", color=color, lw=1.0),
        zorder=5,
    )

    def _band_label(x, text, band_color):
        if 0 <= x <= right:
            ax_line.text(x, 0.28, text, ha="center", va="center", fontsize=11, color=band_color, fontweight="bold")

    _band_label(screen_w * 0.5, "放大", WAVE)
    _band_label((screen_w + limit) / 2, "合适", TEAL)
    _band_label((limit + right) / 2, "浪费", WAVE)
    ax_line.set_yticks([])
    ax_line.set_xlabel("眼缓冲宽度（像素）")
    ax_line.set_title("1.0～1.3 倍屏幕是合适余量", fontsize=12, color=INK)
    finish(ax_line)
    save_fig(fig, "ch01_my_scale.png")


def self_check():
    """屏幕宽、眼缓冲宽 → 放大 / 合适 / 浪费。边界用 1.3 倍，含等于。"""
    cases = [
        (1920, 800, "放大"),
        (1920, 1000, "放大"),
        (1920, 1919, "放大"),
        (1920, 1920, "合适"),
        (1920, 2200, "合适"),
        (1920, 2496, "合适"),
        (1920, 2497, "浪费"),
        (1920, 2560, "浪费"),
        (1920, 3200, "浪费"),
        (1000, 999, "放大"),
        (1000, 1000, "合适"),
        (1000, 1300, "合适"),
        (1000, 1301, "浪费"),
    ]
    for screen_w, eye_w, expect in cases:
        got = verdict(screen_w, eye_w)
        if got != expect:
            raise AssertionError(f"屏幕 {screen_w}，眼缓冲 {eye_w}：期望 {expect}，得到 {got}")

    if margin_limit(1920) != 2496:
        raise AssertionError(f"1.3×1920 应该是 2496，得到 {margin_limit(1920)}")
    if abs(scale_ratio(1920, 1920) - 1.0) > 1e-9:
        raise AssertionError("一样宽时倍数应该是 1")
    if abs(scale_ratio(1920, 2496) - 1.3) > 1e-9:
        raise AssertionError("2496/1920 应该是 1.3")

    # 「改这里」只改图，不改判定规则。这里打印当前选择，方便你对一下图。
    mine = verdict(MY_SCREEN_W, MY_EYE_W)
    print(
        f"改这里：屏幕 {MY_SCREEN_W}，眼缓冲 {MY_EYE_W}，"
        f"r ≈ {scale_ratio(MY_SCREEN_W, MY_EYE_W):.2f} → {mine}"
    )
    print("自检通过")


def main():
    use_style()
    plot_pipeline()
    plot_three_scales()
    plot_my_scale(MY_SCREEN_W, MY_EYE_W)
    self_check()


if __name__ == "__main__":
    main()
