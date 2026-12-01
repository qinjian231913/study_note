"""第 0 篇：沙子、雪花、色斑——视频噪声长什么样。

在「视频降噪」文件夹里运行：

    set MPLCONFIGDIR=%TEMP%\\mpl-cache
    python code/ch00_grain.py

课文对照图每次按固定示意重画。顶部「改这里」只影响 ch00_my_noise.png。
本篇少公式；图是教学示意，不是相机实测。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch00_my_noise.png。课文三张图不受这里控制。
# 噪声强度 σ：相对 0～1 亮度（教学用）。越大沙子越狠。
MY_SIGMA = 0.08
# 假想「糊掉式降噪」半径（像素）。越大沙子越少，纹也越糊。
MY_BLUR = 0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_clean_scene(h=160, w=240):
    """教学用干净夜景：暗底 + 竖条纹理 + 一盏暖灯。"""
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.12 + 0.06 * (xx / w)
    # 竖条「睫毛 / 窗格」纹理——后面要用来演示「抹沙怕抹纹」
    bars = 0.045 * np.sin(xx * 0.55)
    # 一块稍亮的墙面
    wall = 0.08 * ((xx > w * 0.55) & (xx < w * 0.92) & (yy > h * 0.25) & (yy < h * 0.85))
    # 灯：右上角亮斑
    cx, cy = w * 0.78, h * 0.28
    lamp = 0.55 * np.exp(-(((xx - cx) ** 2) / (2 * 18**2) + ((yy - cy) ** 2) / (2 * 12**2)))
    img = np.clip(base + bars + wall + lamp, 0.0, 1.0)
    return img.astype(np.float64)


def add_awgn(img, sigma, rng):
    """加性高斯白噪声；σ 相对 0～1。"""
    noisy = img + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0.0, 1.0)


def add_chroma_spots(img, amount, rng):
    """色度噪示意：在暗部叠红/青小斑。返回 RGB。"""
    h, w = img.shape
    rgb = np.stack([img, img, img], axis=-1)
    mask = img < 0.28
    n = int(mask.sum() * amount)
    if n <= 0:
        return np.clip(rgb, 0.0, 1.0)
    ys, xs = np.where(mask)
    pick = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    for i in pick:
        y, x = int(ys[i]), int(xs[i])
        if rng.random() < 0.5:
            rgb[y, x, 0] = min(1.0, rgb[y, x, 0] + 0.35)
            rgb[y, x, 1] *= 0.7
            rgb[y, x, 2] *= 0.7
        else:
            rgb[y, x, 2] = min(1.0, rgb[y, x, 2] + 0.35)
            rgb[y, x, 0] *= 0.7
            rgb[y, x, 1] *= 0.85
    return np.clip(rgb, 0.0, 1.0)


def add_block_noise(img, block=8, strength=0.12, rng=None):
    """压缩块噪示意：按块加偏置，块边界更脏。"""
    if rng is None:
        rng = np.random.default_rng(0)
    h, w = img.shape
    out = img.copy()
    for y0 in range(0, h, block):
        for x0 in range(0, w, block):
            y1, x1 = min(h, y0 + block), min(w, x0 + block)
            bias = rng.normal(0.0, strength)
            out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] + bias, 0.0, 1.0)
            # 块边界稍微加重
            out[y0, x0:x1] = np.clip(out[y0, x0:x1] + 0.04 * np.sign(bias), 0.0, 1.0)
            out[y0:y1, x0] = np.clip(out[y0:y1, x0] + 0.04 * np.sign(bias), 0.0, 1.0)
    return out


def box_blur(img, radius):
    """极简盒式模糊：半径 0 原样返回。用积分图，避免双重 Python 循环。"""
    r = int(radius)
    if r <= 0:
        return img.copy()
    k = 2 * r + 1
    pad = np.pad(img, ((r, r), (r, r)), mode="edge")
    integ = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)), mode="constant")
    h, w = img.shape
    y0 = np.arange(h)[:, None]
    x0 = np.arange(w)[None, :]
    y1 = y0 + k
    x1 = x0 + k
    s = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    return s / float(k * k)


def draw_three_looks():
    """图 0-1：三种常见噪声长相。"""
    rng = np.random.default_rng(7)
    clean = make_clean_scene(140, 200)
    grain = add_awgn(clean, 0.10, rng)
    chroma = add_chroma_spots(clean * 0.85 + 0.02, 0.18, rng)
    block = add_block_noise(clean, block=10, strength=0.10, rng=rng)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    panels = (
        (axes[0], grain, "灰度", "沙子 / 亮度噪", "整幅像撒了细沙，暗处更明显"),
        (axes[1], chroma, "彩色", "雪花 / 色斑", "暗部跳出红青小点，像彩色雪花"),
        (axes[2], block, "灰度", "块状噪", "一块一块脏，像压缩拧太狠"),
    )
    for ax, img, mode, title, sub in panels:
        if mode == "彩色":
            ax.imshow(img, interpolation="nearest")
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, pad=8)
        ax.set_xlabel(sub, fontsize=9, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(1.0)

    fig.suptitle("视频噪声常见三种长相（教学示意）", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_three_looks.png")


def draw_dark_bloom():
    """图 0-2：亮处相对干净、暗处发花。"""
    rng = np.random.default_rng(21)
    h, w = 150, 280
    yy, xx = np.mgrid[0:h, 0:w]
    # 左暗右亮
    clean = 0.08 + 0.72 * (xx / (w - 1)) ** 1.4
    clean = np.clip(clean + 0.03 * np.sin(xx * 0.4), 0.0, 1.0)
    # 暗处 σ 更大（示意高 ISO / 增益）
    sigma = 0.02 + 0.14 * (1.0 - clean)
    noise = rng.normal(0.0, 1.0, size=clean.shape) * sigma
    noisy = np.clip(clean + noise, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("理想干净（示意）")
    axes[0].set_xlabel("左暗 → 右亮", fontsize=9, color=MUTED)
    axes[1].imshow(noisy, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("高 ISO / 暗部发花")
    axes[1].set_xlabel("同样纹理，暗侧沙子更狠", fontsize=9, color=MUTED)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)

    # 标注
    axes[1].annotate(
        "暗部：沙更密",
        xy=(40, 75),
        xytext=(70, 30),
        color=WAVE,
        fontsize=10,
        fontweight="600",
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.3),
    )
    axes[1].annotate(
        "亮部：相对干净",
        xy=(230, 75),
        xytext=(160, 120),
        color=TEAL,
        fontsize=10,
        fontweight="600",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
    )

    fig.suptitle("夜景高 ISO：不是整幅均匀脏，往往是暗处先「发花」", y=1.03, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_dark_bloom.png")


def draw_sand_vs_edge():
    """图 0-3：抹沙 vs 留纹的取舍。"""
    rng = np.random.default_rng(3)
    clean = make_clean_scene(150, 220)
    noisy = add_awgn(clean, 0.09, rng)
    soft = box_blur(noisy, radius=2)

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7))
    for ax, img, title, sub, color in (
        (axes[0], clean, "干净参考", "竖条纹清晰", TEAL),
        (axes[1], noisy, "有噪声", "沙子盖住细节", WAVE),
        (axes[2], soft, "糊掉式「降噪」", "沙少了，纹也糊了", MUTED),
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, color=color, fontsize=12)
        ax.set_xlabel(sub, fontsize=9, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.4)

    fig.suptitle("本专题要拧的旋钮：去沙，别把睫毛 / 窗格一起抹掉", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_sand_vs_edge.png")


def draw_my_noise():
    """练习图：用「改这里」的 σ 与模糊半径。"""
    sigma = float(MY_SIGMA)
    blur = int(MY_BLUR)
    if sigma < 0:
        raise SystemExit("MY_SIGMA 不能为负。")
    if blur < 0:
        raise SystemExit("MY_BLUR 不能为负。")

    rng = np.random.default_rng(11)
    clean = make_clean_scene(150, 220)
    noisy = add_awgn(clean, sigma, rng)
    result = box_blur(noisy, radius=blur)

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7))
    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("干净")
    axes[1].imshow(noisy, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"加噪 σ={sigma:.3f}")
    axes[2].imshow(result, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title(f"再盒式模糊 r={blur}")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)

    tip = "模糊半径为 0：只看加噪。" if blur == 0 else "模糊越大，沙越少，竖条也越糊——体会「想抹沙怕抹纹」。"
    fig.suptitle(f"我的练习　{tip}", y=1.02, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch00_my_noise.png")


def self_check():
    needed = [
        "ch00_three_looks.png",
        "ch00_dark_bloom.png",
        "ch00_sand_vs_edge.png",
        "ch00_my_noise.png",
    ]
    for name in needed:
        path = FIG / name
        assert path.is_file(), f"缺少图：{path}"
        assert path.stat().st_size > 1000, f"图太小，可能没画好：{path}"

    rng = np.random.default_rng(0)
    clean = make_clean_scene(64, 96)
    assert clean.min() >= 0.0 and clean.max() <= 1.0
    noisy = add_awgn(clean, 0.05, rng)
    assert noisy.shape == clean.shape
    # 有噪声时，平均绝对差应明显大于 0
    assert float(np.mean(np.abs(noisy - clean))) > 0.01

    soft = box_blur(noisy, radius=1)
    assert soft.shape == noisy.shape
    # 模糊后局部起伏应更小（粗检：差分能量下降）
    def rough(img):
        return float(np.mean(np.abs(np.diff(img, axis=1))))

    assert rough(soft) < rough(noisy) * 0.95

    assert float(MY_SIGMA) >= 0.0
    assert int(MY_BLUR) >= 0
    print("自检通过")


def main():
    use_style()
    draw_three_looks()
    draw_dark_bloom()
    draw_sand_vs_edge()
    draw_my_noise()
    self_check()


if __name__ == "__main__":
    main()
