"""第 11 篇（收官）：自己拧 · 强度、帧数、运动场景。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch11_playground.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch11_playground.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch11_my_playground.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch11_my_playground.png。课文对照图不看这些开关。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。越大沙越多。
# MY_SPATIAL：空域强度（高斯 σ，像素）。0≈不空域糊；越大越容易「糊边」。
# MY_N_FRAMES：时域平均用几帧（建议奇数：1 / 3 / 5 / 7 / 9）。
# MY_MOTION：物体每帧水平平移像素。0=完全静止；>0 且未对齐易拖影。
# MY_ALIGN：True=按已知平移对齐后再平均；False=硬叠（运动场景会拖）。
MY_SIGMA = 0.14
MY_SPATIAL = 0.8
MY_N_FRAMES = 5
MY_MOTION = 4
MY_ALIGN = True
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"
PURPLE = "#6b4c9a"
PURPLE_SOFT = "#efe8f6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_clean_frame(h, w, bar_x, bar_w=14):
    """灰底 + 竖亮条 + 水平细线 + 左下角棋盘（方便看出糊 / 拖影）。"""
    img = np.full((h, w), 0.40, dtype=np.float64)
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 1, :] *= 0.78
    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.92
    tile = 5
    for y in range(h - 34, h - 6):
        for x in range(6, 34):
            if ((y // tile) + (x // tile)) % 2 == 0:
                img[y, x] = 0.22
            else:
                img[y, x] = 0.58
    return img


def add_awgn(img, sigma, rng):
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def shift_image(img, dx):
    """整幅水平平移；边缘用边缘像素填充。"""
    sx = int(round(dx))
    out = np.roll(img, sx, axis=1)
    if sx > 0:
        out[:, :sx] = img[:, :1]
    elif sx < 0:
        out[:, sx:] = img[:, -1:]
    return out


def build_clip(h, w, n_frames, motion, sigma, seed=0):
    rng = np.random.default_rng(seed)
    mid = n_frames // 2
    base_x = w // 2 - 7 - mid * motion
    cleans, noisies = [], []
    for t in range(n_frames):
        clean = make_clean_frame(h, w, base_x + t * motion)
        cleans.append(clean)
        noisies.append(add_awgn(clean, sigma, rng))
    return cleans, noisies


def spatial_smooth(img, strength):
    if strength <= 0.05:
        return img.copy()
    return cv2.GaussianBlur(img.astype(np.float64), (0, 0), float(strength))


def temporal_mean(frames):
    return np.mean(np.stack(frames, axis=0), axis=0)


def aligned_mean(frames, motion):
    """已知每帧平移 motion 像素：把邻帧拧回中帧再平均。"""
    n = len(frames)
    mid = n // 2
    warped = []
    for t, fr in enumerate(frames):
        dx = -(t - mid) * motion
        warped.append(shift_image(fr, dx))
    return temporal_mean(warped)


def denoise_pipeline(noisies, motion, spatial, align):
    """教学管线：可选对齐时域平均 → 再空域。"""
    n = len(noisies)
    mid = n // 2
    if n == 1:
        fused = noisies[0].copy()
    elif align and abs(motion) > 0:
        fused = aligned_mean(noisies, motion)
    else:
        fused = temporal_mean(noisies)
    return spatial_smooth(fused, spatial), mid


def flat_std(img, x0=4, x1=28, y0=8, y1=40):
    return float(np.std(img[y0:y1, x0:x1]))


def chess_contrast(img, x0=6, x1=34, y0=None, y1=None):
    h = img.shape[0]
    if y0 is None:
        y0 = h - 34
    if y1 is None:
        y1 = h - 6
    patch = img[y0:y1, x0:x1]
    return float(np.std(patch))


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def self_check():
    """锁住：1/√N、对齐收益、空域过强伤棋盘、主线篇号顺序。"""
    # 1) 纯噪声平均：标准差约 1/√N
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=(16, 4000))
    avg_std = float(np.std(noise.mean(axis=0), ddof=0))
    expected = 1.0 / np.sqrt(16)
    assert abs(avg_std - expected) < 0.04, (avg_std, expected)

    h, w = 72, 112
    # 2) 静止：N=9 平坦区 std 接近单帧的 1/3
    cleans, noisies = build_clip(h, w, 9, 0, 0.20, seed=3)
    mid = 4
    avg = temporal_mean(noisies)
    std1 = flat_std(noisies[mid])
    std9 = flat_std(avg)
    ratio = std9 / max(std1, 1e-8)
    assert 0.22 < ratio < 0.48, (std1, std9, ratio)

    # 3) 运动：未对齐平均 MSE 大于对齐平均
    cleans_m, noisies_m = build_clip(h, w, 7, 5, 0.10, seed=7)
    mid_m = 3
    hard = temporal_mean(noisies_m)
    good = aligned_mean(noisies_m, 5)
    mse_hard = mse(hard, cleans_m[mid_m])
    mse_good = mse(good, cleans_m[mid_m])
    assert mse_hard > mse_good * 1.15, (mse_hard, mse_good)

    # 4) 空域过强：棋盘对比度应明显下降
    clean = make_clean_frame(h, w, w // 2 - 7)
    soft = spatial_smooth(clean, 3.5)
    assert chess_contrast(soft) < chess_contrast(clean) * 0.55

    # 5) 四条主线篇号不重叠、顺序正确
    lines = {
        "噪声": (0, 2),
        "滤波": (3, 5),
        "权衡": (6, 8),
        "落地": (9, 11),
    }
    assert lines["噪声"][1] < lines["滤波"][0]
    assert lines["滤波"][1] < lines["权衡"][0]
    assert lines["权衡"][1] < lines["落地"][0]

    print(
        f"自检：1/√16 实测 std={avg_std:.4f}（期望 {expected:.4f}）；"
        f"静止平坦区比≈{ratio:.3f}；"
        f"运动硬叠 MSE={mse_hard:.5f} > 对齐 MSE={mse_good:.5f}"
    )
    print("自检通过")


def plot_knob_compare():
    """图 11-1：四列对照——干净 / 含噪 / 只空域 / 时域+对齐。"""
    h, w = 80, 120
    sigma, spatial, n, motion = 0.14, 0.9, 5, 4
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=11)
    mid = n // 2
    spat = spatial_smooth(noisies[mid], spatial)
    fused, _ = denoise_pipeline(noisies, motion, spatial, align=True)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6), layout="constrained")
    panels = [
        (cleans[mid], "干净当前帧", MUTED),
        (noisies[mid], f"含噪 σ={sigma:.2f}", WAVE),
        (spat, f"只空域 · 强度={spatial:.1f}", GOLD),
        (fused, f"时域 N={n}+对齐", TEAL),
    ]
    for ax, (img, title, edge) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=edge)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(edge)
            spine.set_linewidth(1.6)

    fig.suptitle(
        "收官对照：同一竖条，拧 σ / 空域 / 时域帧数 / 对齐",
        fontsize=13,
        color=INK,
    )
    fig.text(
        0.5,
        0.01,
        "运动 4 px/帧。右列先对齐再平均，再轻轻空域——沙少、边还在。左下角棋盘用来查「糊没糊」。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_knob_compare.png")


def plot_roadmap():
    """图 11-2：四条主线短回顾。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.2), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("本专题四条主线（收官回顾）", color=INK, pad=8)

    rows = [
        (0.4, 4.6, SOFT, WAVE, "① 先认噪声", "第 0–2 篇\n沙子长什么样\n空域 vs 时域"),
        (3.7, 4.6, TEAL_SOFT, TEAL, "② 经典滤波", "第 3–5 篇\n空域保边\n平均 · 对齐融合"),
        (7.0, 4.6, GOLD_SOFT, GOLD, "③ 块匹配与权衡", "第 6–8 篇\nBM3D 家族\n糊闪拖 · 评价"),
        (10.3, 4.6, PURPLE_SOFT, PURPLE, "④ 落地与动手", "第 9–11 篇\n链路 · 深度鸟瞰\n本篇自己拧"),
    ]
    for x, y, face, edge, title, body in rows:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 2.4),
                2.9,
                3.0,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(
            x + 1.45,
            y + 0.25,
            title,
            ha="center",
            va="center",
            fontsize=13,
            color=edge,
            fontweight="bold",
            zorder=3,
        )
        ax.text(
            x + 1.45,
            y - 1.15,
            body,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            linespacing=1.45,
            zorder=3,
        )

    for x0, x1 in ((3.35, 3.65), (6.65, 6.95), (9.95, 10.25)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 3.5),
                (x1, 3.5),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.6,
                color=MUTED,
                zorder=4,
            )
        )

    ax.text(
        7.0,
        0.55,
        "口诀：先看动不动；再选空域 / 时域；运动要先对齐；拧完看边、纹、闪。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch11_roadmap.png")


def plot_still_vs_motion():
    """图 11-3：静止赚 √N；运动硬叠亏拖影。"""
    h, w = 72, 112
    sigma, n = 0.16, 9
    cleans0, noisies0 = build_clip(h, w, n, 0, sigma, seed=2)
    cleans1, noisies1 = build_clip(h, w, n, 6, sigma, seed=2)
    mid = n // 2
    avg0 = temporal_mean(noisies0)
    avg1 = temporal_mean(noisies1)

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), layout="constrained")
    top = [
        (cleans0[mid], "静止 · 干净"),
        (noisies0[mid], f"静止 · 含噪 σ={sigma:.2f}"),
        (avg0, f"静止 · 硬叠 N={n}"),
    ]
    bot = [
        (cleans1[mid], "运动 · 干净当前帧"),
        (noisies1[mid], "运动 · 含噪当前帧"),
        (avg1, f"运动 · 硬叠 N={n}（拖影）"),
    ]
    for ax, (img, title) in zip(axes[0], top):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=TEAL if "硬叠" in title else INK)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax, (img, title) in zip(axes[1], bot):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=WAVE if "拖影" in title else INK)
        ax.set_xticks([])
        ax.set_yticks([])

    std0 = flat_std(avg0)
    std_n = flat_std(noisies0[mid])
    fig.suptitle(
        f"同一 N={n}：静止平坦区更干净（std {std_n:.3f}→{std0:.3f}≈1/√N）；运动硬叠出拖影",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.5,
        0.01,
        "教学口诀：独立噪声、N 帧平均，标准差约降为 1/√N——前提是静止且对齐。一动，硬叠就变成拖影。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_still_vs_motion.png")


def plot_align_switch():
    """图 11-4：对齐开关开关对照。"""
    h, w = 72, 112
    sigma, spatial, n, motion = 0.12, 0.6, 7, 5
    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=9)
    mid = n // 2
    off, _ = denoise_pipeline(noisies, motion, spatial, align=False)
    on, _ = denoise_pipeline(noisies, motion, spatial, align=True)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6), layout="constrained")
    panels = [
        (cleans[mid], "干净当前帧"),
        (noisies[mid], "含噪当前帧"),
        (off, "对齐关 · 硬叠"),
        (on, "对齐开 · 拧回再平均"),
    ]
    colors = [MUTED, MUTED, WAVE, TEAL]
    for ax, (img, title), c in zip(axes, panels, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=c)
        ax.set_xticks([])
        ax.set_yticks([])

    mse_off = mse(off, cleans[mid])
    mse_on = mse(on, cleans[mid])
    fig.suptitle(
        f"对齐开关：运动 {motion} px/帧 · 硬叠 MSE={mse_off:.4f} · 对齐 MSE={mse_on:.4f}",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.5,
        0.01,
        "本专题的「对齐」= 光流 / 已知位移把邻帧拧到当前，再融合。细节推到拼接防抖专题；这里只练开关直觉。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_align_switch.png")


def plot_formula_card():
    """图 11-5：收官公式卡（√N + 管线）。"""
    fig, ax = plt.subplots(figsize=(9.6, 5.0), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("收官公式卡（配人话）", color=INK, pad=8)

    cards = [
        (0.4, 3.2, SOFT, WAVE, "噪声尺子", "I = I0 + n\nn ~ N(0, σ²)\nσ 越大 → 沙越厚"),
        (3.5, 3.2, TEAL_SOFT, TEAL, "时域 1/√N", "σ_avg ≈ σ / √N\n静止 · 对齐 · 独立\nN↑ → 沙↓"),
        (6.6, 3.2, GOLD_SOFT, GOLD, "教学管线", "对齐? → 平均\n→ 空域强度\n拧完看边与棋盘"),
    ]
    for x, y, face, edge, title, body in cards:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 2.2),
                2.9,
                3.0,
                boxstyle="round,pad=0.08,rounding_size=0.16",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
            )
        )
        ax.text(
            x + 1.45,
            y + 0.45,
            title,
            ha="center",
            va="center",
            fontsize=14,
            color=edge,
            fontweight="bold",
        )
        ax.text(
            x + 1.45,
            y - 0.95,
            body,
            ha="center",
            va="center",
            fontsize=12,
            color=INK,
            linespacing=1.5,
        )

    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.25),
            9.2,
            1.15,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=PAPER_CARD,
            edgecolor=MUTED,
            linewidth=1.4,
        )
    )
    ax.text(
        5.0,
        0.82,
        "记得：σ 控沙的厚度；空域控「刷多狠」；N 控「借几帧」；对齐开关控「动起来还敢不敢叠」。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch11_formula_card.png")


def plot_mine():
    """改这里：按用户旋钮出四列对比。"""
    h, w = 80, 120
    n = max(1, int(MY_N_FRAMES))
    if n % 2 == 0:
        n += 1  # 教学上用奇数帧，方便取「当前」
    motion = int(MY_MOTION)
    sigma = float(MY_SIGMA)
    spatial = float(MY_SPATIAL)
    align = bool(MY_ALIGN)

    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=21)
    mid = n // 2
    spat = spatial_smooth(noisies[mid], spatial)
    fused, _ = denoise_pipeline(noisies, motion, spatial, align=align)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.8), layout="constrained")
    tag_align = "对齐开" if align else "对齐关"
    tag_motion = "静止" if motion == 0 else f"运动={motion}px/帧"
    panels = [
        (cleans[mid], "干净当前帧"),
        (noisies[mid], f"含噪 σ={sigma:.3f}"),
        (spat, f"只空域 · {spatial:.1f}"),
        (fused, f"管线 · N={n} · {tag_align}"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    flat_n = flat_std(noisies[mid])
    flat_f = flat_std(fused)
    chess_f = chess_contrast(fused)
    fig.suptitle(
        f"我的练习场：{tag_motion} · 平坦区 std {flat_n:.3f}→{flat_f:.3f} · 棋盘对比 {chess_f:.3f}",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.5,
        0.01,
        "只改顶部「改这里」再运行，就会重画本图。课文其他图参数固定。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_my_playground.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_knob_compare()
    plot_roadmap()
    plot_still_vs_motion()
    plot_align_switch()
    plot_formula_card()
    plot_mine()
    print("第 11 篇配图已生成。")


if __name__ == "__main__":
    main()
