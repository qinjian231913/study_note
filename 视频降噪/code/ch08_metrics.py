"""第 8 篇：怎么说「更好」——PSNR 与肉眼。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch08_metrics.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch08_metrics.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch08_my_metrics.png；课文对照图按固定参数重画。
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
# 只影响 ch08_my_metrics.png。
# MY_SIGMA：加到干净图上的 AWGN 标准差（像素值 0–1）。
# MY_BLUR：过度平滑核边长（奇数；1 = 不糊）。用来造「高 PSNR 也可能糊」的对照。
# MY_SHIFT：整体平移像素数。平移几乎「看起来差不多」，但 PSNR 会暴跌——体会指标盲区。
MY_SIGMA = 0.10
MY_BLUR = 5
MY_SHIFT = 0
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


def make_clean(h=96, w=160):
    """灰底 + 竖亮条 + 细斜纹 + 右侧棋盘小块：方便看出糊边 / 丢纹。"""
    img = np.full((h, w), 0.42, dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    # 淡斜纹纹理
    stripe = 0.06 * np.sin((xx + yy) * 0.45)
    img = np.clip(img + stripe, 0.0, 1.0)
    # 竖亮边
    img[:, 48:58] = 0.92
    # 水平细线
    for y in (h // 4, h // 2, 3 * h // 4):
        img[y : y + 1, :] = np.clip(img[y : y + 1, :] * 0.55, 0.0, 1.0)
    # 右侧小棋盘
    tile = 6
    for y0 in range(h // 3, 2 * h // 3, tile):
        for x0 in range(w - 40, w - 8, tile):
            if ((y0 // tile) + (x0 // tile)) % 2 == 0:
                img[y0 : y0 + tile, x0 : x0 + tile] = 0.78
            else:
                img[y0 : y0 + tile, x0 : x0 + tile] = 0.22
    return img


def add_awgn(img, sigma, rng):
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def box_blur(img, k):
    k = int(k)
    if k <= 1:
        return img.copy()
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(img, pad, mode="edge")
    # 前缀和：integ[y+1, x+1] = sum of padded[0:y+1, 0:x+1]
    integ = np.pad(padded.astype(np.float64), ((1, 0), (1, 0)), mode="constant")
    integ = integ.cumsum(0).cumsum(1)
    h, w = img.shape
    y0 = np.arange(h)
    x0 = np.arange(w)
    # 在 padded 上窗口 [y:y+k, x:x+k] → integ 用 +1 偏移
    yy0 = y0[:, None]
    xx0 = x0[None, :]
    total = (
        integ[yy0 + k, xx0 + k]
        - integ[yy0, xx0 + k]
        - integ[yy0 + k, xx0]
        + integ[yy0, xx0]
    )
    return (total / (k * k)).astype(np.float64)


def shift_xy(img, dx):
    dx = int(round(dx))
    if dx == 0:
        return img.copy()
    out = np.roll(img, dx, axis=1)
    if dx > 0:
        out[:, :dx] = img[:, :1]
    else:
        out[:, dx:] = img[:, -1:]
    return out


def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b, data_max=1.0):
    m = mse(a, b)
    if m <= 1e-16:
        return float("inf")
    return 10.0 * np.log10((data_max ** 2) / m)


def fmt_psnr(v):
    if np.isinf(v):
        return "∞"
    return f"{v:.2f} dB"


def plot_psnr_ladder():
    """同一干净图，噪声 σ 阶梯：MSE↑、PSNR↓。"""
    use_style()
    clean = make_clean(80, 140)
    sigmas = [0.0, 0.05, 0.10, 0.18]
    rng = np.random.default_rng(8)

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.4))
    for ax, sig in zip(axes, sigmas):
        if sig == 0:
            img = clean
            title = "干净参考\nMSE=0  PSNR=∞"
        else:
            img = add_awgn(clean, sig, rng)
            m = mse(img, clean)
            p = psnr(img, clean)
            title = f"σ={sig:.2f}\nMSE={m:.4f}\nPSNR={fmt_psnr(p)}"
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(WAVE if sig >= 0.10 else TEAL)
            spine.set_linewidth(1.4)

    fig.suptitle("噪声越大 → MSE 越大 → PSNR 越小（教学尺子）", fontsize=13, color=INK)
    fig.tight_layout()
    save_fig(fig, "ch08_psnr_ladder.png")


def plot_formula_card():
    """公式卡片：MSE → PSNR。"""
    use_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_facecolor(PAPER_CARD)
    fig.patch.set_facecolor(PAPER_CARD)

    box = FancyBboxPatch(
        (0.4, 0.5),
        9.2,
        5.0,
        boxstyle="round,pad=0.15,rounding_size=0.25",
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=1.6,
    )
    ax.add_patch(box)

    ax.text(5, 5.0, "教学尺子：先 MSE，再 PSNR", ha="center", va="center", fontsize=15, color=INK, fontweight="bold")
    ax.text(5, 3.9, r"$\mathrm{MSE}=\frac{1}{HW}\sum_{x,y}(I(x,y)-\hat{I}(x,y))^{2}$", ha="center", va="center", fontsize=14, color=INK)
    ax.text(5, 3.05, "白话：每个像素差多少，平方后全图平均。差越大，MSE 越大。", ha="center", va="center", fontsize=11, color=MUTED)
    ax.text(5, 2.15, r"$\mathrm{PSNR}=10\log_{10}(\mathrm{MAX}^{2}/\mathrm{MSE})$", ha="center", va="center", fontsize=14, color=INK)
    ax.text(5, 1.3, "白话：MAX 是像素满量程（本课 0–1 图用 1）。MSE 越小，PSNR 越大。", ha="center", va="center", fontsize=11, color=MUTED)
    ax.text(5, 0.75, "单位：分贝 dB。同一次实验里，数字越大通常表示「平均误差越小」。", ha="center", va="center", fontsize=10.5, color=WAVE)

    save_fig(fig, "ch08_formula_card.png")


def plot_same_mse_diff_look():
    """故意构造：几乎相同的 MSE，观感完全不同。"""
    use_style()
    clean = make_clean(96, 160)
    rng = np.random.default_rng(21)

    # A：均匀残留噪声
    noisy = add_awgn(clean, 0.085, rng)
    # B：略糊 + 微调幅度，使 MSE 接近 A
    soft = box_blur(clean, 5)
    # 再掺一点点噪声，便于视觉「脏」但不主导
    soft = add_awgn(soft, 0.012, rng)
    m_a = mse(noisy, clean)
    m_b = mse(soft, clean)
    # 把 soft 向 clean 拉近一点或推远一点，逼近同一 MSE
    # soft' = clean + alpha*(soft-clean)；调 alpha 使 MSE≈m_a
    delta = soft - clean
    # MSE(alpha*delta) = alpha^2 * mean(delta^2)
    base = float(np.mean(delta ** 2))
    alpha = np.sqrt(m_a / max(base, 1e-12))
    soft_match = np.clip(clean + alpha * delta, 0.0, 1.0)
    m_b2 = mse(soft_match, clean)

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    panels = [
        (clean, "干净参考\nMSE=0", TEAL),
        (noisy, f"残留沙子\nMSE={m_a:.5f}\nPSNR={fmt_psnr(psnr(noisy, clean))}", WAVE),
        (soft_match, f"边缘发糊\nMSE={m_b2:.5f}\nPSNR={fmt_psnr(psnr(soft_match, clean))}", GOLD),
    ]
    for ax, (img, title, color) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.5)

    fig.suptitle(
        "MSE / PSNR 几乎一样，肉眼却在「沙」和「糊」之间二选一——指标不认边",
        fontsize=12.5,
        color=INK,
    )
    fig.tight_layout()
    save_fig(fig, "ch08_same_mse_diff_look.png")
    print(f"  same-mse 对照：A={m_a:.6f} B原始={m_b:.6f} B匹配={m_b2:.6f}")


def plot_psnr_vs_eye():
    """高 PSNR 的糊 vs 稍低 PSNR 但更利的边；再加平移「看起来像、分数崩」。"""
    use_style()
    clean = make_clean(96, 160)
    rng = np.random.default_rng(42)

    # 中等过糊：平坦区误差小，PSNR 往往体面；边已肉。
    oversoft = box_blur(clean, 5)
    # 更明显的残留沙：边还在，但 PSNR 通常低于上面的过糊——用来打脸「分高=好看」。
    mild = add_awgn(clean, 0.14, rng)
    shifted = shift_xy(clean, 3)

    p_soft = psnr(oversoft, clean)
    p_mild = psnr(mild, clean)
    panels = [
        (clean, "干净参考", TEAL),
        (
            oversoft,
            f"过糊：边肉，但常能刷分\nPSNR={fmt_psnr(p_soft)}"
            + (f"\n（高于右侧留沙）" if p_soft > p_mild else ""),
            GOLD,
        ),
        (
            mild,
            f"边利、沙子更多\nPSNR={fmt_psnr(p_mild)}"
            + (f"\n（分更低，边更利）" if p_soft > p_mild else ""),
            WAVE,
        ),
        (
            shifted,
            f"整幅平移 3px\n几乎「看起来还是它」\nPSNR={fmt_psnr(psnr(shifted, clean))}",
            "#8b4513",
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.5))
    for ax, (img, title, color) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.4)

    fig.suptitle("指标高 ≠ 好看：过糊可刷分；平移一看就「还在」却把 PSNR 打崩", fontsize=12.5, color=INK)
    fig.tight_layout()
    save_fig(fig, "ch08_psnr_vs_eye.png")


def plot_eye_checklist():
    """肉眼清单示意：边 / 纹 / 闪。"""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    h, w = 90, 120
    clean = make_clean(h, w)
    rng = np.random.default_rng(7)

    # 1 边缘
    soft = box_blur(clean, 7)
    axes[0].imshow(np.hstack([clean[:, : w // 2], soft[:, w // 2 :]]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].axvline(w / 2, color=WAVE, lw=1.2, ls="--")
    axes[0].set_title("① 看边缘\n左清右糊？灰带变宽了吗？", fontsize=10, color=INK)

    # 2 纹理
    tex = clean.copy()
    # 抹掉右侧棋盘感
    tex[:, w - 40 : w - 8] = box_blur(clean, 9)[:, w - 40 : w - 8]
    axes[1].imshow(tex, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].add_patch(Rectangle((w - 42, h // 3 - 2), 36, h // 3 + 4, fill=False, edgecolor=WAVE, lw=1.5))
    axes[1].set_title("② 看纹理\n棋盘 / 斜纹还在吗？\n还是被抹成塑料皮？", fontsize=10, color=INK)

    # 3 闪烁：三帧亮度抖动示意
    f0 = add_awgn(clean, 0.04, rng)
    f1 = np.clip(clean * 1.08 + rng.normal(0, 0.03, clean.shape), 0, 1)
    f2 = np.clip(clean * 0.92 + rng.normal(0, 0.03, clean.shape), 0, 1)
    strip = np.hstack([f0[:, 30:50], f1[:, 30:50], f2[:, 30:50]])
    axes[2].imshow(strip, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title("③ 看时域闪烁\n连播几帧：亮度/颗粒\n是否在「呼吸」？", fontsize=10, color=INK)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(TEAL)
            spine.set_linewidth(1.2)

    fig.suptitle("肉眼清单（比单看 PSNR 更贴近「好不好看」）", fontsize=13, color=INK)
    fig.tight_layout()
    save_fig(fig, "ch08_eye_checklist.png")


def plot_my_metrics():
    """改这里：干净 / 含噪 / 平滑 / 平移 四联 + 指标。"""
    use_style()
    clean = make_clean(96, 160)
    rng = np.random.default_rng(0)
    noisy = add_awgn(clean, MY_SIGMA, rng)
    soft = box_blur(clean, MY_BLUR) if MY_BLUR > 1 else clean.copy()
    # 平滑版也带一点教学噪声，避免「太平」
    if MY_SIGMA > 0 and MY_BLUR > 1:
        soft = add_awgn(soft, MY_SIGMA * 0.25, rng)
    moved = shift_xy(clean, MY_SHIFT)

    imgs = [clean, noisy, soft, moved]
    titles = [
        "干净参考",
        f"含噪 σ={MY_SIGMA:.3f}\nPSNR={fmt_psnr(psnr(noisy, clean))}",
        f"平滑核={MY_BLUR}\nPSNR={fmt_psnr(psnr(soft, clean))}",
        f"平移={MY_SHIFT}px\nPSNR={fmt_psnr(psnr(moved, clean))}",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.5))
    colors = [TEAL, WAVE, GOLD, "#8b4513"]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.4)

    fig.suptitle("我的指标对照（只受「改这里」影响）", fontsize=13, color=INK)
    fig.tight_layout()
    save_fig(fig, "ch08_my_metrics.png")


def self_check():
    clean = make_clean(64, 96)
    rng = np.random.default_rng(1)

    # 1) 完全相同 → MSE=0，PSNR 无穷
    assert mse(clean, clean) == 0.0
    assert np.isinf(psnr(clean, clean))

    # 2) σ 越大 PSNR 越小
    n1 = add_awgn(clean, 0.05, rng)
    n2 = add_awgn(clean, 0.15, rng)
    p1, p2 = psnr(n1, clean), psnr(n2, clean)
    assert p1 > p2 + 3.0, (p1, p2)

    # 3) 同一对图：MSE 与 PSNR 互为单调关系（公式自洽）
    m = mse(n1, clean)
    p_from_m = 10.0 * np.log10(1.0 / m)
    assert abs(p_from_m - p1) < 1e-9

    # 4) 平移：肉眼几乎还在，PSNR 应明显掉（相对零误差）
    shifted = shift_xy(clean, 2)
    p_shift = psnr(shifted, clean)
    assert p_shift < 30.0, p_shift

    # 5) 过糊相对轻度噪声：可能 PSNR 更高但边更软——只断言「两者 MSE 可比且都 >0」
    soft = box_blur(clean, 7)
    mild = add_awgn(clean, 0.05, np.random.default_rng(2))
    assert mse(soft, clean) > 0 and mse(mild, clean) > 0

    print(
        f"自检：σ=0.05 PSNR={p1:.2f}dB；σ=0.15 PSNR={p2:.2f}dB；"
        f"平移2px PSNR={p_shift:.2f}dB；过糊MSE={mse(soft, clean):.5f} 轻噪MSE={mse(mild, clean):.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_formula_card()
    plot_psnr_ladder()
    plot_same_mse_diff_look()
    plot_psnr_vs_eye()
    plot_eye_checklist()
    plot_my_metrics()
    self_check()


if __name__ == "__main__":
    main()
