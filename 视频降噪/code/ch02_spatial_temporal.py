"""第 2 篇：空域还是时域——两把刷子。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch02_spatial_temporal.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch02_spatial_temporal.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch02_my_compare.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch02_my_compare.png。
# MY_MOTION：物体每帧水平平移的像素（0 = 完全静止）。
# MY_N_FRAMES：时域平均用几帧（建议奇数，如 3 / 5 / 7）。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
MY_MOTION = 0
MY_N_FRAMES = 5
MY_SIGMA = 0.12
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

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


def make_clean_frame(h, w, bar_x, bar_w=18):
    """合成一张干净帧：灰底 + 一条竖亮条（可平移模拟运动）。"""
    img = np.full((h, w), 0.42, dtype=np.float64)
    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.88
    # 细纹理：几道水平淡线，方便看出空域糊边
    for y in (h // 4, h // 2, 3 * h // 4):
        img[y : y + 2, :] *= 0.85
    return img


def add_awgn(img, sigma, rng):
    noisy = img + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0.0, 1.0)


def spatial_box(img, radius=2):
    """极简空域均值：方框邻居平均（教学用，故意会糊边）。"""
    k = 2 * radius + 1
    pad = np.pad(img, radius, mode="edge")
    out = np.zeros_like(img)
    for dy in range(k):
        for dx in range(k):
            out += pad[dy : dy + img.shape[0], dx : dx + img.shape[1]]
    return out / (k * k)


def temporal_mean(frames):
    return np.mean(np.stack(frames, axis=0), axis=0)


def build_clip(h, w, n_frames, motion, sigma, seed=0):
    """生成一段短视频：竖条每帧平移 motion 像素，再叠 AWGN。"""
    rng = np.random.default_rng(seed)
    mid = n_frames // 2
    base_x = w // 2 - 9 - mid * motion
    cleans, noisies = [], []
    for t in range(n_frames):
        clean = make_clean_frame(h, w, base_x + t * motion)
        noisy = add_awgn(clean, sigma, rng)
        cleans.append(clean)
        noisies.append(noisy)
    return cleans, noisies


def plot_two_brushes():
    """图 2-1：空域刷 vs 时域刷示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), layout="constrained")

    # 左：空域——当前帧上的邻居十字
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("空域刷：只刷这一帧", color=INK, fontsize=13)

    ax.add_patch(
        FancyBboxPatch(
            (1.2, 1.0),
            7.6,
            6.0,
            boxstyle="round,pad=0.15,rounding_size=0.3",
            facecolor=PAPER_CARD,
            edgecolor=INK,
            linewidth=1.4,
        )
    )
    ax.text(5.0, 6.5, "当前帧（一张图）", ha="center", fontsize=11, color=MUTED)

    # 像素格子
    cx, cy = 5.0, 3.8
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)]:
        color = WAVE if (dx, dy) == (0, 0) else TEAL_SOFT
        ec = WAVE if (dx, dy) == (0, 0) else TEAL
        ax.add_patch(
            Rectangle(
                (cx + dx * 0.85 - 0.35, cy + dy * 0.85 - 0.35),
                0.7,
                0.7,
                facecolor=color,
                edgecolor=ec,
                linewidth=1.5 if (dx, dy) == (0, 0) else 1.0,
            )
        )
    ax.annotate(
        "中心像素",
        xy=(cx, cy),
        xytext=(cx + 2.4, cy + 1.6),
        fontsize=10,
        color=WAVE,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.2),
    )
    ax.text(5.0, 1.55, "向四周邻居「借颜色」再平均", ha="center", fontsize=11, color=TEAL)

    # 右：时域——多帧叠起来
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("时域刷：多刷前后帧", color=INK, fontsize=13)

    for i, (ox, oy, alpha, label) in enumerate(
        [
            (1.6, 4.6, 0.45, "前一帧"),
            (2.4, 3.4, 0.7, "当前帧"),
            (3.2, 2.2, 0.45, "后一帧"),
        ]
    ):
        ax.add_patch(
            FancyBboxPatch(
                (ox, oy),
                5.0,
                2.4,
                boxstyle="round,pad=0.12,rounding_size=0.25",
                facecolor=PAPER_CARD,
                edgecolor=TEAL if i == 1 else MUTED,
                linewidth=2.0 if i == 1 else 1.2,
                alpha=alpha + 0.3,
            )
        )
        ax.text(ox + 2.5, oy + 1.9, label, ha="center", fontsize=10, color=INK if i == 1 else MUTED)
        # 同一位置的像素点
        ax.scatter([ox + 2.5], [oy + 1.0], s=90, c=WAVE if i == 1 else TEAL, zorder=5, edgecolors=INK)

    ax.annotate(
        "",
        xy=(8.4, 3.4),
        xytext=(8.4, 5.8),
        arrowprops=dict(arrowstyle="<->", color=WAVE, lw=1.6),
    )
    ax.text(8.85, 4.6, "时间", rotation=90, va="center", fontsize=11, color=WAVE)
    ax.text(5.0, 0.55, "同一位置：前后帧叠着平均", ha="center", fontsize=11, color=TEAL)

    save_fig(fig, "ch02_two_brushes.png")


def plot_still_win():
    """图 2-2：静止时，时域平均更干净且少糊边。"""
    h, w = 96, 160
    n, motion, sigma = 5, 0, 0.14
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=2)
    mid = n // 2
    spa = spatial_box(noisies[mid], radius=2)
    tmp = temporal_mean(noisies)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净参考（静止竖条）"),
        (axes[0, 1], noisies[mid], f"单帧含噪（σ={sigma}）"),
        (axes[1, 0], spa, "空域均值（半径 2）\n边缘被抹糊"),
        (axes[1, 1], tmp, f"时域平均（N={n}，静止）\n沙少了，边还在"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    fig.suptitle("静止场景：时域刷往往更赚", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch02_still_win.png")


def plot_motion_ghost():
    """图 2-3：运动时，时域平均拖影；空域只糊边。"""
    h, w = 96, 160
    n, motion, sigma = 5, 6, 0.12
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=7)
    mid = n // 2
    spa = spatial_box(noisies[mid], radius=2)
    tmp = temporal_mean(noisies)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净参考（当前帧位置）"),
        (axes[0, 1], noisies[mid], "单帧含噪（竖条在动）"),
        (axes[1, 0], spa, "空域均值\n边糊，但没有拖影"),
        (axes[1, 1], tmp, f"时域平均（未对齐）\n出现拖影 / 鬼影"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    # 在拖影图上标意示箭头
    axes[1, 1].annotate(
        "拖影",
        xy=(w * 0.55, h * 0.5),
        xytext=(w * 0.78, h * 0.22),
        color=WAVE,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )

    fig.suptitle("运动场景：盲目时域平均会拖影", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch02_motion_ghost.png")


def plot_decision_tree():
    """图 2-4：简单决策树——先问动不动。"""
    fig, ax = plt.subplots(figsize=(10.0, 6.4), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("决策树（教学版）：先问「动不动」", fontsize=14, color=INK, pad=8)

    def box(x, y, w, h, text, face, edge, lw=1.6):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.12,rounding_size=0.28",
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    def arrow(x1, y1, x2, y2, label="", color=MUTED):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=14,
                lw=1.4,
                color=color,
            )
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + 0.15, my + 0.15, label, fontsize=10, color=color)

    # 根
    box(3.6, 6.4, 4.8, 1.1, "画面里关键物体\n相对帧间有没有明显位移？", SOFT, WAVE, 2.0)

    # 静止分支
    arrow(4.6, 6.4, 2.4, 5.1, "几乎不动", TEAL)
    box(0.6, 3.9, 3.6, 1.2, "优先考虑时域\n（多帧平均 / 时域滤波）", TEAL_SOFT, TEAL, 1.8)
    arrow(2.4, 3.9, 2.4, 2.7)
    box(0.6, 1.5, 3.6, 1.2, "细节还糊？\n再减弱空域，或换保边滤波\n（第 3 篇）", PAPER_CARD, MUTED)

    # 运动分支
    arrow(7.4, 6.4, 9.6, 5.1, "在动", WAVE)
    box(7.8, 3.9, 3.6, 1.2, "别直接硬平均！\n先对齐 / 估运动\n或先靠空域", SOFT, WAVE, 1.8)
    arrow(9.6, 3.9, 9.6, 2.7)
    box(7.8, 1.5, 3.6, 1.2, "对齐后再融合\n（第 4–5 篇）\n或空时块匹配（第 6 篇）", PAPER_CARD, MUTED)

    tip = FancyBboxPatch(
        (3.2, 0.15),
        5.6,
        0.95,
        boxstyle="round,pad=0.1,rounding_size=0.25",
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=1.4,
    )
    ax.add_patch(tip)
    ax.text(
        6.0,
        0.62,
        "口诀：静止赚时域；一动就要对齐或改刷空域。",
        ha="center",
        va="center",
        fontsize=11,
        color=TEAL,
    )

    save_fig(fig, "ch02_decision_tree.png")


def plot_my_compare():
    """改这里：按用户参数对比空域 vs 时域。"""
    h, w = 100, 168
    motion = int(MY_MOTION)
    n = max(1, int(MY_N_FRAMES))
    sigma = float(MY_SIGMA)
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=11)
    mid = n // 2
    spa = spatial_box(noisies[mid], radius=2)
    tmp = temporal_mean(noisies) if n > 1 else noisies[0].copy()

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6), layout="constrained")
    titles = [
        "干净当前帧",
        "含噪当前帧",
        "空域均值",
        f"时域平均 N={n}",
    ]
    imgs = [cleans[mid], noisies[mid], spa, tmp]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    tag = "静止" if motion == 0 else f"运动={motion}px/帧"
    fig.suptitle(
        f"我的对比：{tag}，σ={sigma:.3f}",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch02_my_compare.png")


def self_check():
    """教学自检：静止时域护边且降噪；运动时域拖影更明显。"""
    h, w = 64, 96

    # 静止：平坦区时域方差应明显低于单帧；整体 MSE 也优于空域（σ 稍大、N 稍多）
    cleans_s, still_noisy = build_clip(h, w, 9, 0, 0.18, seed=3)
    clean_s = cleans_s[4]
    spa_s = spatial_box(still_noisy[4], radius=2)
    tmp_s = temporal_mean(still_noisy)
    err_spa_s = float(np.mean((spa_s - clean_s) ** 2))
    err_tmp_s = float(np.mean((tmp_s - clean_s) ** 2))
    assert err_tmp_s < err_spa_s, (err_tmp_s, err_spa_s)

    # 取远离竖条的左缘平坦区，时域标准差应约为单帧的 1/√N 量级
    flat = slice(0, 12)
    std_one = float(np.std(still_noisy[4][:, flat]))
    std_tmp = float(np.std(tmp_s[:, flat]))
    assert std_tmp < std_one / 2.0, (std_tmp, std_one)

    # 运动：时域平均相对「当前干净帧」的误差应大于空域（拖影代价）
    cleans_m, noisy_m = build_clip(h, w, 5, 5, 0.10, seed=5)
    spa_m = spatial_box(noisy_m[2], radius=2)
    tmp_m = temporal_mean(noisy_m)
    err_spa_m = float(np.mean((spa_m - cleans_m[2]) ** 2))
    err_tmp_m = float(np.mean((tmp_m - cleans_m[2]) ** 2))
    assert err_tmp_m > err_spa_m, (err_tmp_m, err_spa_m)

    # 理想静止 AWGN：N 帧平均后标准差约降为 1/√N
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=(9, 2000))
    avg_std = float(np.std(noise.mean(axis=0), ddof=0))
    expected = 1.0 / np.sqrt(9)
    assert abs(avg_std - expected) < 0.05, (avg_std, expected)

    print(
        f"自检：静止 MSE 空域={err_spa_s:.5f} 时域={err_tmp_s:.5f}；"
        f"平坦区 std 单帧={std_one:.4f} 时域={std_tmp:.4f}；"
        f"运动 MSE 空域={err_spa_m:.5f} 时域={err_tmp_m:.5f}；"
        f"1/√N 标准差≈{avg_std:.3f}（期望 {expected:.3f}）"
    )
    print("自检通过")


def main():
    use_style()
    plot_two_brushes()
    plot_still_win()
    plot_motion_ghost()
    plot_decision_tree()
    plot_my_compare()
    self_check()


if __name__ == "__main__":
    main()
