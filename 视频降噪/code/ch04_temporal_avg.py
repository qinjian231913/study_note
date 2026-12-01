"""第 4 篇：时域平均——多帧叠在一起。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch04_temporal_avg.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch04_temporal_avg.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch04_my_stack.png；课文对照图按固定参数重画。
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
# 只影响 ch04_my_stack.png。
# MY_N_FRAMES：平均用几帧（建议奇数，如 1 / 4 / 9 / 16）。
# MY_MOTION：物体每帧水平平移的像素（0 = 完全静止）。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
MY_N_FRAMES = 9
MY_MOTION = 0
MY_SIGMA = 0.15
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


def make_clean_frame(h, w, bar_x, bar_w=16):
    """灰底 + 竖亮条 + 几道水平淡线（方便看出拖影与糊边）。"""
    img = np.full((h, w), 0.40, dtype=np.float64)
    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.90
    for y in (h // 5, h // 2, 4 * h // 5):
        img[y : y + 2, :] *= 0.82
    return img


def add_awgn(img, sigma, rng):
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def temporal_mean(frames):
    return np.mean(np.stack(frames, axis=0), axis=0)


def build_clip(h, w, n_frames, motion, sigma, seed=0):
    """短视频：竖条每帧平移 motion 像素，再叠 AWGN。"""
    rng = np.random.default_rng(seed)
    mid = n_frames // 2
    base_x = w // 2 - 8 - mid * motion
    cleans, noisies = [], []
    for t in range(n_frames):
        clean = make_clean_frame(h, w, base_x + t * motion)
        noisy = add_awgn(clean, sigma, rng)
        cleans.append(clean)
        noisies.append(noisy)
    return cleans, noisies


def flat_patch_std(img, x0=4, x1=28, y0=8, y1=40):
    """取远离竖条的平坦区标准差。"""
    return float(np.std(img[y0:y1, x0:x1]))


def plot_stack_idea():
    """图 4-1：多帧叠平均示意。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.4), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("时域平均：把同一位置的前后帧叠起来", fontsize=14, color=INK, pad=6)

    # 左侧：三帧卡片
    for i, (oy, alpha, label, sand) in enumerate(
        [
            (5.4, 0.55, "第 t−1 帧", True),
            (3.5, 0.85, "第 t 帧（当前）", True),
            (1.6, 0.55, "第 t+1 帧", True),
        ]
    ):
        ax.add_patch(
            FancyBboxPatch(
                (0.6, oy),
                4.6,
                1.55,
                boxstyle="round,pad=0.1,rounding_size=0.22",
                facecolor=PAPER_CARD,
                edgecolor=TEAL if i == 1 else MUTED,
                linewidth=2.0 if i == 1 else 1.2,
                alpha=alpha + 0.15,
            )
        )
        ax.text(2.9, oy + 1.15, label, ha="center", fontsize=11, color=INK if i == 1 else MUTED)
        # 同一格像素
        ax.add_patch(
            Rectangle(
                (2.55, oy + 0.25),
                0.7,
                0.7,
                facecolor=WAVE if i == 1 else TEAL_SOFT,
                edgecolor=WAVE if i == 1 else TEAL,
                linewidth=1.4,
            )
        )
        if sand:
            rng = np.random.default_rng(10 + i)
            xs = 1.1 + rng.random(12) * 3.6
            ys = oy + 0.2 + rng.random(12) * 0.9
            ax.scatter(xs, ys, s=8, c=MUTED, alpha=0.45, zorder=4)

    ax.annotate(
        "",
        xy=(6.4, 4.0),
        xytext=(5.5, 4.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.8),
    )
    ax.text(6.0, 4.55, "同一格\n取平均", ha="center", fontsize=11, color=WAVE)

    # 右侧：结果
    ax.add_patch(
        FancyBboxPatch(
            (6.9, 2.4),
            6.2,
            3.4,
            boxstyle="round,pad=0.12,rounding_size=0.28",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(10.0, 5.2, "平均结果", ha="center", fontsize=13, color=TEAL, fontweight="bold")
    ax.add_patch(
        Rectangle((9.55, 3.5), 0.9, 0.9, facecolor=WAVE, edgecolor=INK, linewidth=1.5)
    )
    ax.text(10.0, 3.0, "真画面留下 · 乱跳被冲淡", ha="center", fontsize=12, color=INK)
    ax.text(
        10.0,
        2.55,
        "口诀：独立噪声、N 帧平均 → 约 1/√N",
        ha="center",
        fontsize=11,
        color=WAVE,
    )

    ax.text(
        7.0,
        0.55,
        "前提：画面几乎没挪（同一格仍是同一真实点）。一挪，就会把不同位置叠成拖影。",
        ha="left",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch04_stack_idea.png")


def plot_sqrt_n_law():
    """图 4-2：1/√N 曲线 + 实测平坦区标准差。"""
    sigma0 = 0.18
    ns = np.array([1, 2, 4, 9, 16, 25])
    theory = sigma0 / np.sqrt(ns)

    # 实测：平坦常数图 + AWGN，多次平均
    rng = np.random.default_rng(0)
    flat = np.full((48, 64), 0.5, dtype=np.float64)
    measured = []
    for n in ns:
        frames = [add_awgn(flat, sigma0, rng) for _ in range(int(n))]
        avg = temporal_mean(frames)
        measured.append(float(np.std(avg)))
    measured = np.array(measured)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    ax = axes[0]
    ax.plot(ns, theory, "o-", color=TEAL, lw=2.2, ms=8, label=r"理论 $\sigma/\sqrt{N}$")
    ax.plot(ns, measured, "s--", color=WAVE, lw=1.8, ms=7, label="实测平坦区 std")
    ax.set_xlabel("平均帧数 N")
    ax.set_ylabel("噪声标准差（约）")
    ax.set_title("口诀锁定：约降为 1/√N", fontsize=13)
    ax.set_xticks(ns)
    finish(ax)
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        12,
        sigma0 * 0.72,
        "N=4 → 约减半\nN=9 → 约 1/3\nN=16 → 约 1/4",
        fontsize=11,
        color=MUTED,
        va="top",
    )

    ax = axes[1]
    h, w = 56, 84
    panels = []
    for n in (1, 4, 16):
        _, noisies = build_clip(h, w, n, 0, sigma0, seed=20 + n)
        panels.append((n, temporal_mean(noisies)))

    axes[1].axis("off")
    axes[1].set_title("静止竖条：N 越大沙越淡", fontsize=13, color=INK, pad=8)
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    for i, (n, img) in enumerate(panels):
        iax = inset_axes(
            axes[1],
            width="28%",
            height="72%",
            loc="center left",
            bbox_to_anchor=(0.02 + i * 0.33, 0.02, 1, 1),
            bbox_transform=axes[1].transAxes,
            borderpad=0,
        )
        iax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        iax.set_title(f"N={n}\n≈1/√{n}={1/np.sqrt(n):.2f}", fontsize=10, color=INK)
        iax.set_xticks([])
        iax.set_yticks([])
        for spine in iax.spines.values():
            spine.set_color(TEAL if n > 1 else MUTED)

    fig.suptitle(
        rf"理想静止 + 独立 AWGN：$\sigma_{{\mathrm{{avg}}}} \approx \sigma / \sqrt{{N}}$",
        fontsize=13,
        color=INK,
        y=1.02,
    )
    save_fig(fig, "ch04_sqrt_n.png")


def plot_still_clean():
    """图 4-3：静止多帧平均——干净。"""
    h, w = 100, 168
    n, motion, sigma = 9, 0, 0.16
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=4)
    mid = n // 2
    avg = temporal_mean(noisies)
    # 也画 N=1、N=4 对照
    avg4 = temporal_mean(noisies[mid - 2 : mid + 2 + 1])

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净参考（静止）"),
        (axes[0, 1], noisies[mid], f"单帧含噪（N=1）\n平坦区沙很粗"),
        (axes[1, 0], avg4, f"时域平均 N=4\n约 1/√4 = 0.50×"),
        (axes[1, 1], avg, f"时域平均 N=9\n约 1/√9 = 0.33×"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    std1 = flat_patch_std(noisies[mid])
    std9 = flat_patch_std(avg)
    fig.suptitle(
        f"静止场景：沙子按 √N 往下掉（实测平坦区 std：{std1:.3f} → {std9:.3f}）",
        fontsize=13,
        color=INK,
        y=1.02,
    )
    save_fig(fig, "ch04_still_clean.png")


def plot_motion_ghost():
    """图 4-4：平移 → 拖影。"""
    h, w = 100, 168
    n, motion, sigma = 9, 5, 0.12
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=8)
    mid = n // 2
    avg = temporal_mean(noisies)
    avg3 = temporal_mean(noisies[mid - 1 : mid + 2])

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净当前帧位置"),
        (axes[0, 1], noisies[mid], "单帧含噪（条在平移）"),
        (axes[1, 0], avg3, "未对齐平均 N=3\n拖影已露头"),
        (axes[1, 1], avg, "未对齐平均 N=9\n拖影更长更淡"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    axes[1, 1].annotate(
        "拖影 / 鬼影",
        xy=(w * 0.52, h * 0.48),
        xytext=(w * 0.72, h * 0.18),
        color=WAVE,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )
    fig.suptitle("运动场景：同一坐标硬叠 = 欢迎拖影", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch04_motion_ghost.png")


def plot_need_align():
    """图 4-5：引出「先对齐再平均」。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.6), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("出路：先把邻居拧回「同一真实点」，再平均", fontsize=14, color=INK)

    def box(x, y, w, h, text, face, edge, lw=1.6, fs=11):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.1,rounding_size=0.25",
                facecolor=face,
                edgecolor=edge,
                linewidth=lw,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    def arrow(x1, y1, x2, y2, color=MUTED):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=14,
                lw=1.5,
                color=color,
            )
        )

    box(3.5, 5.6, 5.0, 1.1, "多帧要叠，但画面在动？", SOFT, WAVE, 2.0, 12)
    arrow(6.0, 5.6, 6.0, 4.7, WAVE)

    box(0.4, 3.3, 3.4, 1.3, "① 硬平均\n（本篇已演示）\n→ 拖影", PAPER_CARD, MUTED)
    box(4.3, 3.3, 3.4, 1.3, "② 先对齐再平均\n光流 / 块运动\n（第 5 篇）", TEAL_SOFT, TEAL, 2.0)
    box(8.2, 3.3, 3.4, 1.3, "③ 运动大就少叠\n缩短 N / 降权\n或退回空域", PAPER_CARD, MUTED)

    arrow(2.1, 3.3, 2.1, 2.2)
    arrow(6.0, 3.3, 6.0, 2.2, TEAL)
    arrow(9.9, 3.3, 9.9, 2.2)

    box(0.4, 0.9, 3.4, 1.2, "沙少了，结构错了\n往往更刺眼", SOFT, WAVE)
    box(4.3, 0.9, 3.4, 1.2, "目标：对齐后\n再享受 1/√N", TEAL_SOFT, TEAL, 2.0)
    box(8.2, 0.9, 3.4, 1.2, "保结构优先\n少借时间邻居", PAPER_CARD, MUTED)

    ax.text(
        6.0,
        0.25,
        "本篇钉死：未对齐的时域平均 ≈ 欢迎拖影；下一篇教「拧齐再叠」。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch04_need_align.png")


def plot_my_stack():
    """改这里：按用户参数叠帧。"""
    h, w = 100, 168
    n = max(1, int(MY_N_FRAMES))
    motion = int(MY_MOTION)
    sigma = float(MY_SIGMA)
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=11)
    mid = n // 2
    avg = temporal_mean(noisies) if n > 1 else noisies[0].copy()

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), layout="constrained")
    titles = [
        "干净当前帧",
        f"含噪当前帧 σ={sigma:.3f}",
        f"时域平均 N={n}",
    ]
    imgs = [cleans[mid], noisies[mid], avg]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    tag = "静止" if motion == 0 else f"运动={motion}px/帧"
    factor = 1.0 / np.sqrt(n)
    fig.suptitle(
        f"我的叠帧：{tag}，理想降噪因子 ≈ 1/√{n} = {factor:.3f}",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch04_my_stack.png")


def self_check():
    """教学自检：1/√N；静止降噪；运动拖影代价。"""
    # 1) 纯噪声平均：标准差约 1/√N
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=(16, 4000))
    avg_std = float(np.std(noise.mean(axis=0), ddof=0))
    expected = 1.0 / np.sqrt(16)
    assert abs(avg_std - expected) < 0.04, (avg_std, expected)

    # 2) 静止：N=9 平坦区 std 应接近单帧的 1/3
    h, w = 72, 112
    cleans, noisies = build_clip(h, w, 9, 0, 0.20, seed=3)
    mid = 4
    avg = temporal_mean(noisies)
    std1 = flat_patch_std(noisies[mid])
    std9 = flat_patch_std(avg)
    ratio = std9 / max(std1, 1e-8)
    assert 0.22 < ratio < 0.48, (std1, std9, ratio)  # 理论 ≈ 0.333

    # 静止平均相对干净帧的 MSE 应明显低于单帧
    mse1 = float(np.mean((noisies[mid] - cleans[mid]) ** 2))
    mse9 = float(np.mean((avg - cleans[mid]) ** 2))
    assert mse9 < mse1 * 0.45, (mse1, mse9)

    # 3) 运动：未对齐平均相对「当前干净帧」误差大于单帧（拖影）
    cleans_m, noisies_m = build_clip(h, w, 9, 6, 0.08, seed=5)
    avg_m = temporal_mean(noisies_m)
    mse_one = float(np.mean((noisies_m[4] - cleans_m[4]) ** 2))
    mse_avg = float(np.mean((avg_m - cleans_m[4]) ** 2))
    assert mse_avg > mse_one, (mse_one, mse_avg)

    print(
        f"自检：1/√16 实测 std={avg_std:.4f}（期望 {expected:.4f}）；"
        f"静止平坦区 std {std1:.4f}→{std9:.4f}（比≈{ratio:.3f}，理论≈0.333）；"
        f"静止 MSE {mse1:.5f}→{mse9:.5f}；"
        f"运动 MSE 单帧={mse_one:.5f} 平均={mse_avg:.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_stack_idea()
    plot_sqrt_n_law()
    plot_still_clean()
    plot_motion_ghost()
    plot_need_align()
    plot_my_stack()
    self_check()


if __name__ == "__main__":
    main()
