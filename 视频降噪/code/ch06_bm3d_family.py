"""第 6 篇：块匹配家族——从 BM3D 到视频。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch06_bm3d_family.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch06_bm3d_family.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch06_my_bm3d.png；课文对照图按固定参数重画。

本篇是教学简化：分组 → 变换域收缩 → 聚合；不是完整 BM3D / VBM4D 参考实现。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from numpy.fft import fft2, ifft2

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch06_my_bm3d.png。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
# MY_MAX_GROUP：每组最多堆多少块（越大通常越稳，但慢）。
# MY_HARD_THR：变换域硬阈值倍数（相对 σ）；越大砍得越狠，细节越少。
# MY_USE_TEMPORAL：是否到邻帧搜相似块（教学版 V-BM3D 味道）。
MY_SIGMA = 0.12
MY_MAX_GROUP = 8
MY_HARD_THR = 2.7
MY_USE_TEMPORAL = True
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


def make_clean(h=96, w=128):
    """灰底 + 竖亮条 + 棋盘角 + 横纹，方便看出护边与纹理。"""
    img = np.full((h, w), 0.42, dtype=np.float64)
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 1, :] *= 0.78

    # 竖亮条
    img[:, w // 2 - 6 : w // 2 + 6] = 0.90

    # 左下小棋盘
    tile = 6
    for y in range(h - 28, h - 4):
        for x in range(6, 30):
            if ((y // tile) + (x // tile)) % 2 == 0:
                img[y, x] = 0.78
            else:
                img[y, x] = 0.28

    # 右上斜纹纹理区
    yy, xx = np.mgrid[8:40, w - 40 : w - 8]
    img[8:40, w - 40 : w - 8] = 0.35 + 0.25 * ((xx + yy) % 8 < 4)

    return img


def add_awgn(img, sigma, rng):
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def extract_patch(img, y, x, ps):
    return img[y : y + ps, x : x + ps].astype(np.float64)


def patch_distance(a, b):
    d = a - b
    return float(np.mean(d * d))


def collect_similar(
    frames,
    ref_t,
    ry,
    rx,
    ps=8,
    search=17,
    max_group=8,
    use_temporal=True,
    dist_thr=None,
):
    """在当前帧（可选邻帧）搜索窗里找与参考块相似的块。返回 (patches, locs)。"""
    ref = frames[ref_t]
    h, w = ref.shape
    ref_patch = extract_patch(ref, ry, rx, ps)
    half = search // 2

    t_list = [ref_t]
    if use_temporal and len(frames) > 1:
        for dt in (-1, 1):
            tt = ref_t + dt
            if 0 <= tt < len(frames):
                t_list.append(tt)

    cands = []
    for t in t_list:
        img = frames[t]
        y0 = max(0, ry - half)
        y1 = min(h - ps + 1, ry + half + 1)
        x0 = max(0, rx - half)
        x1 = min(w - ps + 1, rx + half + 1)
        step = 2  # 教学加速：隔点搜
        for y in range(y0, y1, step):
            for x in range(x0, x1, step):
                if t == ref_t and y == ry and x == rx:
                    continue
                p = extract_patch(img, y, x, ps)
                d = patch_distance(ref_patch, p)
                cands.append((d, t, y, x, p))

    cands.sort(key=lambda z: z[0])
    if dist_thr is None:
        # 自适应：噪声越大，允许更松的「像」
        dist_thr = 0.03 + 0.45 * float(np.var(ref_patch))

    group = [(0.0, ref_t, ry, rx, ref_patch)]
    for item in cands:
        if len(group) >= max_group:
            break
        if item[0] <= dist_thr:
            group.append(item)

    patches = [g[4] for g in group]
    locs = [(g[1], g[2], g[3]) for g in group]
    return patches, locs


def hard_threshold_stack(stack, thr):
    """对块堆做二维 FFT，再沿堆维平均频谱后硬阈值——教学简化，非标准 3D 变换。"""
    # stack: (G, ps, ps)
    g = stack.shape[0]
    specs = np.stack([fft2(p) for p in stack], axis=0)
    # 沿堆维协作：平均频谱（相似结构同相相长，噪声更散）
    mean_spec = np.mean(specs, axis=0)
    mag = np.abs(mean_spec)
    mask = mag >= thr
    cleaned = mean_spec * mask
    # 每个块都用同一清洁频谱重建（教学版：组内共享结构）
    out = np.real(ifft2(cleaned))
    return np.clip(out, 0.0, 1.0), float(mask.mean()), g


def hard_threshold_per_patch(stack, thr):
    """备选：逐块 2D FFT 硬阈值后再平均——演示「没有分组协作」时较弱。"""
    cleaned = []
    keep_rates = []
    for p in stack:
        spec = fft2(p)
        mask = np.abs(spec) >= thr
        keep_rates.append(float(mask.mean()))
        cleaned.append(np.real(ifft2(spec * mask)))
    out = np.mean(np.stack(cleaned, axis=0), axis=0)
    return np.clip(out, 0.0, 1.0), float(np.mean(keep_rates)), len(stack)


def toy_bm3d_like(
    frames,
    sigma,
    ps=8,
    search=17,
    max_group=8,
    hard_thr_mult=2.7,
    use_temporal=True,
    stride=6,
    seed_ref=None,
):
    """教学简化流水线：分组 → 变换域收缩 → 聚合。

    只处理中间帧（或单帧）。返回去噪图、平均组大小、平均保留率。
    """
    if isinstance(frames, np.ndarray) and frames.ndim == 2:
        frames = [frames]
    ref_t = len(frames) // 2
    noisy = frames[ref_t]
    h, w = noisy.shape
    acc = np.zeros_like(noisy, dtype=np.float64)
    wgt = np.zeros_like(noisy, dtype=np.float64)

    thr = hard_thr_mult * sigma * ps  # FFT 系数尺度的粗略教学阈值
    group_sizes = []
    keep_rates = []

    ys = list(range(0, h - ps + 1, stride))
    xs = list(range(0, w - ps + 1, stride))
    if seed_ref is not None:
        # 确保「改这里」实验至少覆盖几个关键位置
        pass

    for ry in ys:
        for rx in xs:
            patches, _ = collect_similar(
                frames,
                ref_t,
                ry,
                rx,
                ps=ps,
                search=search,
                max_group=max_group,
                use_temporal=use_temporal,
            )
            stack = np.stack(patches, axis=0)
            cleaned, keep, gsz = hard_threshold_stack(stack, thr)
            group_sizes.append(gsz)
            keep_rates.append(keep)
            # 聚合：把清洁块叠回参考位置（教学版只写回参考块坐标）
            acc[ry : ry + ps, rx : rx + ps] += cleaned
            wgt[ry : ry + ps, rx : rx + ps] += 1.0

    # 没覆盖到的像素回退到原图
    out = noisy.copy()
    mask = wgt > 0
    out[mask] = acc[mask] / wgt[mask]
    return out, float(np.mean(group_sizes)), float(np.mean(keep_rates))


def gaussian_blur(img, k=5):
    """朴素对照：盒式近似模糊。"""
    pad = k // 2
    padded = np.pad(img, pad, mode="edge")
    out = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            out[y, x] = padded[y : y + k, x : x + k].mean()
    return out


def build_clip(h, w, n_frames, motion, sigma, seed=0):
    """竖条每帧平移；返回干净 / 含噪列表。"""
    rng = np.random.default_rng(seed)
    mid = n_frames // 2
    base = make_clean(h, w)
    cleans, noisies = [], []
    for t in range(n_frames):
        dx = (t - mid) * motion
        clean = np.roll(base, int(dx), axis=1)
        if dx > 0:
            clean[:, :dx] = base[:, :1]
        elif dx < 0:
            clean[:, dx:] = base[:, -1:]
        cleans.append(clean)
        noisies.append(add_awgn(clean, sigma, rng))
    return cleans, noisies


# ---------- 课文图 ----------


def plot_three_steps():
    """图 6-1：分组 → 变换域收缩 → 聚合。"""
    fig, ax = plt.subplots(figsize=(11.2, 3.4), layout="constrained")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.set_title("BM3D 家族三步：分组 → 变换域收缩 → 聚合", fontsize=13, color=INK, pad=8)

    boxes = [
        (0.35, 0.55, 2.9, 2.2, SOFT, "① 分组\nGrouping", "找长得像的小块\n叠成一摞 3D 堆"),
        (4.15, 0.55, 2.9, 2.2, TEAL_SOFT, "② 变换域收缩\nShrinkage", "进「频率房间」\n砍小系数（噪声）"),
        (7.95, 0.55, 2.9, 2.2, PAPER_CARD, "③ 聚合\nAggregation", "清洁块叠回原图\n重叠处加权平均"),
    ]
    for x, y, w, h, fc, title, body in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=fc,
                edgecolor=INK,
                linewidth=1.2,
            )
        )
        ax.text(x + w / 2, y + h - 0.55, title, ha="center", va="center", fontsize=12, color=INK, fontweight="bold")
        ax.text(x + w / 2, y + 0.7, body, ha="center", va="center", fontsize=11, color=MUTED)

    for x0, x1 in ((3.25, 4.05), (7.05, 7.85)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 1.65),
                (x1, 1.65),
                arrowstyle="-|>",
                mutation_scale=14,
                color=WAVE,
                lw=2,
            )
        )

    ax.text(
        5.6,
        0.22,
        "视频版（V-BM3D / VBM4D）：在第 ① 步把搜索窗扩到前后帧",
        ha="center",
        fontsize=11,
        color=TEAL,
    )
    save_fig(fig, "ch06_three_steps.png")


def plot_grouping_idea():
    """图 6-2：相似块如何叠成堆。"""
    rng = np.random.default_rng(2)
    clean = make_clean(80, 110)
    noisy = add_awgn(clean, 0.12, rng)
    ps = 10
    # 参考：竖条附近
    ry, rx = 30, 45
    patches, locs = collect_similar(
        [noisy], 0, ry, rx, ps=ps, search=25, max_group=6, use_temporal=False, dist_thr=0.08
    )

    fig = plt.figure(figsize=(11.0, 4.0), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.15])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(noisy, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax0.add_patch(Rectangle((rx - 0.5, ry - 0.5), ps, ps, fill=False, edgecolor=WAVE, lw=2))
    for _, y, x in locs[1:]:
        ax0.add_patch(Rectangle((x - 0.5, y - 0.5), ps, ps, fill=False, edgecolor=TEAL, lw=1.2, linestyle="--"))
    ax0.set_title("含噪图里找相似块", fontsize=12, color=INK)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.text(rx + ps / 2, ry - 3, "参考", ha="center", color=WAVE, fontsize=10)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.axis("off")
    ax1.set_xlim(0, 4)
    ax1.set_ylim(0, 6)
    # 画成一摞卡片
    for i, p in enumerate(patches[:6]):
        yb = 0.4 + i * 0.75
        ax1.add_patch(
            FancyBboxPatch(
                (0.6, yb),
                2.6,
                0.65,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=PAPER_CARD,
                edgecolor=TEAL if i else WAVE,
                linewidth=1.4,
            )
        )
        # 迷你灰度条表示块内容
        strip = np.mean(p, axis=0)
        for j, v in enumerate(strip):
            ax1.add_patch(
                Rectangle(
                    (0.75 + j * 0.22, yb + 0.15),
                    0.2,
                    0.35,
                    facecolor=(v, v, v),
                    edgecolor="none",
                )
            )
    ax1.set_title("叠成 3D 堆", fontsize=12, color=INK)
    ax1.text(2.0, 5.55, f"本组 {len(patches)} 块", ha="center", color=MUTED, fontsize=11)

    ax2 = fig.add_subplot(gs[0, 2])
    # 展示组内平均 vs 单块
    stack = np.stack(patches, axis=0)
    mean_p = np.mean(stack, axis=0)
    ax2.imshow(
        np.hstack([patches[0], mean_p]),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax2.axvline(ps - 0.5, color=WAVE, lw=1.2)
    ax2.set_title("单块 | 组内平均（直觉）", fontsize=12, color=INK)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.text(ps / 2, -1.2, "还吵", ha="center", color=MUTED, fontsize=10)
    ax2.text(ps + ps / 2, -1.2, "沙淡一点", ha="center", color=TEAL, fontsize=10)

    fig.suptitle("分组：先找「像」的邻居，再捆成一摞", fontsize=13, color=INK)
    save_fig(fig, "ch06_grouping.png")


def plot_shrink_idea():
    """图 6-3：变换域收缩示意。"""
    rng = np.random.default_rng(4)
    clean = make_clean(64, 64)
    noisy = add_awgn(clean, 0.15, rng)
    ps = 16
    patch = noisy[24:40, 24:40]
    clean_p = clean[24:40, 24:40]

    spec = fft2(patch)
    thr = 2.5 * 0.15 * ps
    mask = np.abs(spec) >= thr
    cleaned_spec = spec * mask
    restored = np.clip(np.real(ifft2(cleaned_spec)), 0, 1)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), layout="constrained")

    axes[0, 0].imshow(patch, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0, 0].set_title("含噪小块", color=INK)
    axes[0, 1].imshow(np.log1p(np.abs(np.fft.fftshift(spec))), cmap="magma", interpolation="nearest")
    axes[0, 1].set_title("变换域幅度（示意）", color=INK)
    axes[0, 2].imshow(mask.astype(float), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0, 2].set_title("硬阈值掩膜：亮=保留", color=INK)

    axes[1, 0].imshow(restored, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 0].set_title("收缩后再回来", color=INK)
    axes[1, 1].imshow(clean_p, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 1].set_title("干净对照", color=INK)

    # 系数直方图
    mags = np.abs(spec).ravel()
    axes[1, 2].hist(mags, bins=40, color=TEAL, edgecolor=INK, alpha=0.85)
    axes[1, 2].axvline(thr, color=WAVE, lw=2, label=f"阈值 ≈ {thr:.2f}")
    axes[1, 2].set_title("系数大小分布", color=INK)
    axes[1, 2].set_xlabel("幅度")
    axes[1, 2].legend(frameon=False, fontsize=10)
    axes[1, 2].spines["top"].set_visible(False)
    axes[1, 2].spines["right"].set_visible(False)

    for ax in axes.ravel()[:5]:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("变换域收缩：大系数（结构）留，小系数（噪声）砍", fontsize=13, color=INK)
    save_fig(fig, "ch06_shrink.png")


def plot_aggregate_idea():
    """图 6-4：重叠块聚合。"""
    fig, ax = plt.subplots(figsize=(10.2, 3.6), layout="constrained")
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.set_title("聚合：清洁块叠回原图，重叠处投票", fontsize=13, color=INK)

    # 大底图
    ax.add_patch(Rectangle((0.4, 0.6), 4.2, 2.6, facecolor="#ece7dc", edgecolor=INK, lw=1.2))
    ax.text(2.5, 3.35, "原图像格子", ha="center", color=MUTED, fontsize=11)

    colors = [WAVE, TEAL, GOLD, "#5b7c99"]
    offsets = [(0.7, 1.4), (1.6, 1.1), (2.4, 1.6), (1.9, 1.9)]
    for (x, y), c, i in zip(offsets, colors, range(1, 5)):
        ax.add_patch(
            Rectangle((x, y), 1.5, 1.2, facecolor=c, alpha=0.28, edgecolor=c, lw=1.6)
        )
        ax.text(x + 0.75, y + 0.6, f"块{i}", ha="center", va="center", color=INK, fontsize=11)

    ax.add_patch(
        FancyArrowPatch((4.8, 1.9), (5.7, 1.9), arrowstyle="-|>", mutation_scale=14, color=WAVE, lw=2)
    )

    ax.add_patch(
        FancyBboxPatch(
            (5.9, 0.7),
            3.8,
            2.4,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.4,
        )
    )
    ax.text(7.8, 2.55, "重叠像素", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(
        7.8,
        1.7,
        "每个清洁块投一票\n票数多 → 更稳\n最后 ÷ 票数",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch06_aggregate.png")


def plot_video_search():
    """图 6-5：V-BM3D / VBM4D 在时间维扩搜索。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), layout="constrained")
    titles = ["前一帧 t−1", "当前帧 t（参考）", "后一帧 t+1"]
    rng = np.random.default_rng(7)
    cleans, noisies = build_clip(72, 100, 3, motion=4, sigma=0.1, seed=7)

    ps = 10
    ry, rx = 28, 40
    # 在三帧里找组
    patches, locs = collect_similar(
        noisies, 1, ry, rx, ps=ps, search=21, max_group=8, use_temporal=True, dist_thr=0.09
    )

    for ax, img, title, t_idx in zip(axes, noisies, titles, range(3)):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, color=INK, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        for tt, y, x in locs:
            if tt != t_idx:
                continue
            color = WAVE if (tt == 1 and y == ry and x == rx) else TEAL
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), ps, ps, fill=False, edgecolor=color, lw=1.8))

    # 标注命中数
    counts = [sum(1 for tt, _, _ in locs if tt == i) for i in range(3)]
    fig.suptitle(
        f"视频扩展：相似块可来自邻帧（本例组大小 {len(locs)}："
        f"t−1有{counts[0]} · t有{counts[1]} · t+1有{counts[2]}）",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch06_video_search.png")


def plot_family_ladder():
    """图 6-6：从单帧 BM3D 到 VBM4D 的台阶。"""
    fig, ax = plt.subplots(figsize=(10.8, 3.5), layout="constrained")
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    ax.set_title("家族台阶：搜索空间越来越大", fontsize=13, color=INK)

    items = [
        (0.35, "BM3D", "单帧\n空间里找相似块\n→ 3D 堆", SOFT),
        (3.85, "V-BM3D", "多帧\n时空里找相似块\n仍多是 3D 堆", TEAL_SOFT),
        (7.35, "VBM4D", "多帧\n堆本身带时间维\n→ 4D 体积", PAPER_CARD),
    ]
    for x, name, body, fc in items:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.55),
                3.0,
                2.4,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=fc,
                edgecolor=INK,
                lw=1.2,
            )
        )
        ax.text(x + 1.5, 2.45, name, ha="center", fontsize=14, color=WAVE if name != "V-BM3D" else TEAL, fontweight="bold")
        ax.text(x + 1.5, 1.35, body, ha="center", va="center", fontsize=11, color=MUTED)

    for x0, x1 in ((3.35, 3.75), (6.85, 7.25)):
        ax.add_patch(
            FancyArrowPatch((x0, 1.75), (x1, 1.75), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.6)
        )
    save_fig(fig, "ch06_family_ladder.png")


def plot_simple_vs_bm3d():
    """图 6-7：模糊 / 单帧简化 BM3D / 带时域搜索对照。"""
    rng = np.random.default_rng(9)
    cleans, noisies = build_clip(80, 112, 3, motion=3, sigma=0.12, seed=9)
    mid = 1
    clean = cleans[mid]
    noisy = noisies[mid]
    blur = gaussian_blur(noisy, k=5)

    den_spatial, g1, k1 = toy_bm3d_like(
        [noisy],
        sigma=0.12,
        ps=8,
        search=15,
        max_group=8,
        hard_thr_mult=2.7,
        use_temporal=False,
        stride=5,
    )
    den_temp, g2, k2 = toy_bm3d_like(
        noisies,
        sigma=0.12,
        ps=8,
        search=15,
        max_group=8,
        hard_thr_mult=2.7,
        use_temporal=True,
        stride=5,
    )

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4), layout="constrained")
    panels = [
        (axes[0, 0], clean, "干净当前帧"),
        (axes[0, 1], noisy, "含噪当前帧"),
        (axes[0, 2], blur, "朴素模糊（糊边）"),
        (axes[1, 0], den_spatial, f"简化 BM3D（仅空域）\n组均 {g1:.1f}"),
        (axes[1, 1], den_temp, f"简化 + 邻帧搜索\n组均 {g2:.1f}"),
        (axes[1, 2], np.abs(den_temp - clean), "邻帧版 |误差|（越暗越好）"),
    ]
    for ax, img, title in panels:
        if "误差" in title:
            ax.imshow(img, cmap="magma", vmin=0, vmax=0.25, interpolation="nearest")
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    fig.suptitle(
        f"教学对照：模糊 MSE={mse(blur, clean):.4f} · "
        f"仅空域={mse(den_spatial, clean):.4f} · "
        f"邻帧搜索={mse(den_temp, clean):.4f}",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch06_simple_vs_bm3d.png")
    return mse(den_spatial, clean), mse(den_temp, clean)


def plot_my_bm3d():
    """改这里：按用户参数跑简化流程。"""
    sigma = float(MY_SIGMA)
    max_group = int(MY_MAX_GROUP)
    thr_mult = float(MY_HARD_THR)
    use_temp = bool(MY_USE_TEMPORAL)

    cleans, noisies = build_clip(80, 112, 3, motion=3, sigma=sigma, seed=11)
    mid = 1
    frames = noisies if use_temp else [noisies[mid]]
    den, gsz, keep = toy_bm3d_like(
        frames,
        sigma=sigma,
        ps=8,
        search=15,
        max_group=max_group,
        hard_thr_mult=thr_mult,
        use_temporal=use_temp,
        stride=5,
    )
    blur = gaussian_blur(noisies[mid], k=5)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.5), layout="constrained")
    titles = ["干净", "含噪", "朴素模糊", f"简化BM3D族\n组均{gsz:.1f}"]
    for ax, img, title in zip(axes, [cleans[mid], noisies[mid], blur, den], titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    tag = "邻帧搜索开" if use_temp else "仅空域"
    fig.suptitle(
        f"我的实验：σ={sigma:.3f}，max_group={max_group}，thr×={thr_mult:g}，{tag}，保留率≈{keep:.2f}",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch06_my_bm3d.png")


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def self_check():
    """教学自检：简化流程应优于朴素模糊；邻帧搜索组更大或误差不更差。"""
    cleans, noisies = build_clip(64, 96, 3, motion=2, sigma=0.12, seed=3)
    mid = 1
    clean = cleans[mid]
    noisy = noisies[mid]
    blur = gaussian_blur(noisy, k=5)

    den_s, g_s, _ = toy_bm3d_like(
        [noisy], 0.12, ps=8, search=13, max_group=8, hard_thr_mult=2.7, use_temporal=False, stride=6
    )
    den_t, g_t, _ = toy_bm3d_like(
        noisies, 0.12, ps=8, search=13, max_group=8, hard_thr_mult=2.7, use_temporal=True, stride=6
    )

    err_blur = mse(blur, clean)
    err_s = mse(den_s, clean)
    err_t = mse(den_t, clean)

    # 1) 简化 BM3D 应明显好于糊边模糊
    assert err_s < err_blur * 0.85, (err_s, err_blur)

    # 2) 邻帧搜索平均组大小应 ≥ 仅空域（至少不更小太多）
    assert g_t + 0.05 >= g_s * 0.9, (g_t, g_s)

    # 3) 邻帧版误差不应显著差于仅空域（允许小幅波动）
    assert err_t <= err_s * 1.25, (err_t, err_s)

    # 4) 硬阈值过狠会过度平滑：极大阈值时结果应更接近常数（方差下降）
    den_harsh, _, keep_h = toy_bm3d_like(
        [noisy], 0.12, ps=8, search=11, max_group=4, hard_thr_mult=12.0, use_temporal=False, stride=8
    )
    assert float(np.std(den_harsh)) < float(np.std(noisy)) * 0.85
    assert keep_h < 0.55

    print(
        f"自检：模糊 MSE={err_blur:.5f} 空域={err_s:.5f} 邻帧={err_t:.5f}；"
        f"组大小 空域={g_s:.2f} 邻帧={g_t:.2f}；狠阈值保留率={keep_h:.2f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_three_steps()
    plot_grouping_idea()
    plot_shrink_idea()
    plot_aggregate_idea()
    plot_video_search()
    plot_family_ladder()
    plot_simple_vs_bm3d()
    plot_my_bm3d()
    self_check()


if __name__ == "__main__":
    main()
