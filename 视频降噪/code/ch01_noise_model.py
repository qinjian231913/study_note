"""第 1 篇：噪声模型——高斯白噪声先当尺子。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_noise_model.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch01_noise_model.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch01_my_sigma.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch01_my_sigma.png。
# MY_SIGMA：加性高斯白噪声的标准差（相对 0–1 亮度）。
# 试 0.02（细沙）、0.08（明显）、0.18（很脏）。
MY_SIGMA = 0.08
MY_SEED = 7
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


def make_clean_scene(h=180, w=280):
    """合成一张「干净」灰阶示意：渐变天空 + 竖条纹理 + 暗块，方便看见噪声与细节。"""
    yy, xx = np.mgrid[0:h, 0:w]
    sky = 0.22 + 0.55 * (1.0 - yy / max(h - 1, 1))
    # 竖条：像睫毛 / 栏杆一类细纹
    bars = 0.12 * np.sin(2 * np.pi * xx / 14.0) * (yy > h * 0.35)
    # 左下暗块、右上亮斑
    blob = 0.28 * np.exp(-((xx - w * 0.72) ** 2 + (yy - h * 0.28) ** 2) / (2 * 28**2))
    dark = -0.18 * np.exp(-((xx - w * 0.28) ** 2 + (yy - h * 0.72) ** 2) / (2 * 36**2))
    # 一条细斜边
    edge = 0.0 * xx
    edge = np.where(np.abs((yy - 20) - 0.55 * (xx - 40)) < 1.2, 0.35, 0.0)
    img = sky + bars + blob + dark + edge
    return np.clip(img, 0.0, 1.0).astype(np.float64)


def add_awgn(clean, sigma, rng):
    """观测 = 干净 + 高斯白噪声；再夹到 [0, 1]。"""
    noise = rng.normal(0.0, sigma, size=clean.shape)
    return np.clip(clean + noise, 0.0, 1.0), noise


def plot_clean_vs_noisy():
    """图 1-1：干净 vs 叠了 AWGN。"""
    rng = np.random.default_rng(3)
    clean = make_clean_scene()
    sigma = 0.08
    noisy, _ = add_awgn(clean, sigma, rng)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")
    for ax, img, title in (
        (axes[0], clean, "干净信号 I0（示意）"),
        (axes[1], noisy, f"观测 I = I0 + n　（σ = {sigma:.2f}）"),
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=13, color=INK, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(1.1)

    tip = fig.suptitle(
        "同一张「底片」：左边没沙，右边撒了加性高斯白噪声（AWGN）",
        fontsize=12,
        color=MUTED,
        y=1.02,
    )
    _ = tip
    save_fig(fig, "ch01_clean_vs_noisy.png")


def plot_sigma_meaning():
    """图 1-2：σ 是噪声直方图的「胖瘦」——高斯钟形。"""
    rng = np.random.default_rng(11)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained")

    # 左：一维噪声样本 + ±σ 带
    n = 240
    sigma = 0.10
    samples = rng.normal(0.0, sigma, size=n)
    ax = axes[0]
    ax.fill_between(
        np.arange(n),
        -sigma,
        sigma,
        color=TEAL_SOFT,
        alpha=0.9,
        label="±σ 带（约 68% 落这里）",
        zorder=1,
    )
    ax.fill_between(
        np.arange(n),
        -2 * sigma,
        2 * sigma,
        color=SOFT,
        alpha=0.55,
        label="±2σ 带（约 95%）",
        zorder=0,
    )
    ax.plot(samples, color=WAVE, lw=1.1, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_xlim(0, n - 1)
    ax.set_ylim(-0.42, 0.42)
    ax.set_xlabel("像素序号（随便排）", fontsize=11)
    ax.set_ylabel("噪声值 n", fontsize=11)
    ax.set_title(f"噪声在零附近乱跳（σ = {sigma:.2f}）", fontsize=13, color=INK)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#e6dccb", lw=0.8)
    ax.set_axisbelow(True)

    # 右：直方图 vs 理论高斯密度
    many = rng.normal(0.0, sigma, size=40000)
    ax = axes[1]
    ax.hist(
        many,
        bins=60,
        density=True,
        color=TEAL,
        alpha=0.35,
        edgecolor=TEAL,
        linewidth=0.6,
        label="仿真直方图",
    )
    xs = np.linspace(-0.45, 0.45, 400)
    pdf = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(xs**2) / (2 * sigma**2))
    ax.plot(xs, pdf, color=WAVE, lw=2.2, label="高斯理论曲线")
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.axvline(sigma, color=TEAL, lw=1.4, ls="--")
    ax.axvline(-sigma, color=TEAL, lw=1.4, ls="--")
    ax.annotate(
        "σ",
        xy=(sigma, pdf.max() * 0.55),
        xytext=(sigma + 0.06, pdf.max() * 0.75),
        color=TEAL,
        fontsize=14,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    ax.set_xlim(-0.45, 0.45)
    ax.set_xlabel("噪声值 n", fontsize=11)
    ax.set_ylabel("相对出现次数", fontsize=11)
    ax.set_title("直方图胖瘦 ≈ σ 大小", fontsize=13, color=INK)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#e6dccb", lw=0.8)
    ax.set_axisbelow(True)

    save_fig(fig, "ch01_sigma_hist.png")


def plot_sigma_ladder():
    """图 1-3：同一干净图，σ 从小到大。"""
    clean = make_clean_scene(h=140, w=220)
    sigmas = [0.02, 0.06, 0.12, 0.20]
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.6), layout="constrained")
    for ax, sigma, seed in zip(axes, sigmas, [1, 2, 3, 4]):
        rng = np.random.default_rng(seed)
        noisy, _ = add_awgn(clean, sigma, rng)
        ax.imshow(noisy, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"σ = {sigma:.2f}", fontsize=12, color=INK if sigma < 0.15 else WAVE)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(WAVE if sigma >= 0.15 else INK)
            spine.set_linewidth(1.4 if sigma >= 0.15 else 1.0)

    fig.suptitle(
        "σ 越大，沙子越粗——教学尺子拧的就是这个旋钮",
        fontsize=12,
        color=MUTED,
    )
    save_fig(fig, "ch01_sigma_ladder.png")


def plot_other_noise_peek():
    """图 1-4：点到泊松 / 色度 / 压缩——只示意，不抢 AWGN 的戏。"""
    rng = np.random.default_rng(21)
    clean = make_clean_scene(h=130, w=200)

    # AWGN 对照
    awgn, _ = add_awgn(clean, 0.07, rng)

    # 泊松味：暗处相对更吵（用简化：按亮度开方缩放噪声）
    base = np.clip(clean, 1e-3, 1.0)
    # 光子计数示意：lambda 与亮度成正比
    counts = rng.poisson(lam=base * 80.0) / 80.0
    poisson = np.clip(counts, 0.0, 1.0)

    # 色度噪声示意：灰度底 + 彩色斑点（RGB）
    chroma = np.stack([clean, clean, clean], axis=-1)
    chroma = chroma + rng.normal(0.0, 0.09, size=chroma.shape)
    # 故意让 R/B 通道更吵一点
    chroma[..., 0] += rng.normal(0.0, 0.05, size=clean.shape)
    chroma[..., 2] += rng.normal(0.0, 0.05, size=clean.shape)
    chroma = np.clip(chroma, 0.0, 1.0)

    # 压缩块噪声示意：分块量化 + 块边界跳变
    block = 16
    h, w = clean.shape
    quant = clean.copy()
    for y0 in range(0, h, block):
        for x0 in range(0, w, block):
            tile = quant[y0 : y0 + block, x0 : x0 + block]
            # 粗量化：块内压成少数档
            q = np.round(tile * 6.0) / 6.0
            quant[y0 : y0 + block, x0 : x0 + block] = q
    # 强化块边
    compress = quant.copy()
    compress[::block, :] = np.clip(compress[::block, :] + 0.04, 0, 1)
    compress[:, ::block] = np.clip(compress[:, ::block] + 0.04, 0, 1)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), layout="constrained")
    panels = [
        (axes[0, 0], awgn, "AWGN（本专题默认尺子）", False),
        (axes[0, 1], poisson, "泊松味：暗部相对更吵（示意）", False),
        (axes[1, 0], chroma, "色度噪声：彩色沙粒（示意）", True),
        (axes[1, 1], compress, "压缩块感：方格接缝（示意）", False),
    ]
    for ax, img, title, is_rgb in panels:
        if is_rgb:
            ax.imshow(img, interpolation="nearest")
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(1.0)

    tip = FancyBboxPatch(
        (0, 0),
        1,
        1,
        transform=fig.transFigure,
        boxstyle="round,pad=0.01,rounding_size=0.01",
        facecolor="none",
        edgecolor="none",
    )
    _ = tip
    fig.suptitle(
        "真实相机不止一种噪声——后面算法评估仍先用 AWGN 当统一尺子",
        fontsize=12,
        color=MUTED,
    )
    save_fig(fig, "ch01_other_noise_peek.png")


def plot_formula_card():
    """图 1-5：公式卡片——I = I₀ + n，n ~ N(0, σ²)。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.5, 0.6),
        9.0,
        4.8,
        boxstyle="round,pad=0.25,rounding_size=0.35",
        facecolor=PAPER_CARD,
        edgecolor=WAVE,
        linewidth=2.0,
    )
    ax.add_patch(card)
    ax.text(5.0, 4.7, "教学尺子：加性高斯白噪声（AWGN）", ha="center", fontsize=15, color=INK)
    ax.text(5.0, 3.85, "I  =  I0  +  n", ha="center", fontsize=28, color=WAVE)
    ax.text(
        5.0,
        2.95,
        "观测画面  =  干净亮度  +  噪声",
        ha="center",
        fontsize=13,
        color=MUTED,
    )
    ax.text(5.0, 2.15, "n ~ N(0,  σ²)", ha="center", fontsize=22, color=TEAL)
    ax.text(
        5.0,
        1.35,
        "噪声均值约 0，胖瘦由 σ 决定；「白」≈ 各像素彼此独立乱跳",
        ha="center",
        fontsize=12,
        color=INK,
    )
    ax.add_patch(Rectangle((1.2, 0.85), 0.35, 0.35, facecolor=WAVE, edgecolor="none"))
    ax.text(1.7, 1.02, "本专题默认用这把尺子做实验与对比", va="center", fontsize=11, color=MUTED)
    save_fig(fig, "ch01_formula_card.png")


def plot_my_sigma():
    """练习图：跟随 MY_SIGMA。"""
    rng = np.random.default_rng(MY_SEED)
    clean = make_clean_scene(h=160, w=260)
    sigma = float(MY_SIGMA)
    noisy, noise = add_awgn(clean, sigma, rng)
    residual = noisy - clean

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), layout="constrained")
    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("干净 I0", fontsize=12, color=INK)
    axes[1].imshow(noisy, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"观测 I　MY_SIGMA = {sigma:.3f}", fontsize=12, color=WAVE)
    # 残差放大显示
    show = residual / max(3 * sigma, 1e-6)
    axes[2].imshow(show, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    axes[2].set_title("残差 I - I0（颜色夸大）", fontsize=12, color=TEAL)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(1.0)

    emp = float(np.std(noise))
    fig.suptitle(
        f"改这里：σ 设定 {sigma:.3f}，样本标准差约 {emp:.3f}",
        fontsize=12,
        color=MUTED,
    )
    save_fig(fig, "ch01_my_sigma.png")
    return sigma, emp


def self_check():
    rng = np.random.default_rng(0)
    clean = make_clean_scene(h=64, w=64)
    sigma = 0.05
    noisy, noise = add_awgn(clean, sigma, rng)
    assert clean.shape == noisy.shape
    assert np.all(noisy >= 0.0) and np.all(noisy <= 1.0)
    emp = float(np.std(noise))
    # 有限样本，允许偏差
    assert abs(emp - sigma) < 0.02, f"噪声标准差偏离过大: {emp}"
    assert 0.001 <= float(MY_SIGMA) <= 0.5, "MY_SIGMA 建议落在 0.001～0.5"
    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_clean_vs_noisy()
    plot_sigma_meaning()
    plot_sigma_ladder()
    plot_other_noise_peek()
    plot_formula_card()
    sigma, emp = plot_my_sigma()
    print(f"MY_SIGMA = {sigma:.4f}，样本噪声标准差 ≈ {emp:.4f}")
    self_check()


if __name__ == "__main__":
    main()
