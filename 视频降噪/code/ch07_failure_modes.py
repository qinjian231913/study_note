"""第 7 篇：糊、闪、拖影——三种翻车对照。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch07_failure_modes.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch07_failure_modes.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch07_my_fail.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch07_my_fail.png。
# MY_STRENGTH：空域平滑强度（高斯 σ，0.3～4）。越大越容易「糊」。
# MY_TEMPORAL_N：时域窗口帧数（奇数，如 1 / 3 / 5 / 7）。越大越容易闪/拖。
# MY_MOTION：物体每帧水平平移像素。>0 且窗口大、置信低时易拖影。
# MY_MOTION_CONF：运动置信 0～1。1=完全相信对齐；0=不信、退回硬平均（拖影风险）。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
MY_STRENGTH = 2.2
MY_TEMPORAL_N = 5
MY_MOTION = 5
MY_MOTION_CONF = 0.2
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


def make_clean_frame(h, w, bar_x, bar_w=14):
    """灰底 + 竖亮条 + 细水平纹理，方便看出糊边 / 拖影。"""
    img = np.full((h, w), 0.40, dtype=np.float64)
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 1, :] *= 0.78
    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.92
    # 左下角棋盘小纹理：过平滑时最先消失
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
    """空域过平滑的教学替身：高斯模糊。strength≈σ（像素）。"""
    if strength <= 0.05:
        return img.copy()
    # OpenCV 的 σ；ksize=0 表示由 σ 自动推核大小
    out = cv2.GaussianBlur(img.astype(np.float64), (0, 0), float(strength))
    return out


def temporal_mean(frames):
    return np.mean(np.stack(frames, axis=0), axis=0)


def aligned_fuse(frames, motion, conf):
    """教学版：用已知平移对齐，再按运动置信融合。

    conf=1 → 完美对齐后等权平均；
    conf=0 → 完全不信对齐，退回硬平均（运动时拖影）；
    中间 → 对齐结果与硬平均按 conf 插值。
    """
    n = len(frames)
    mid = n // 2
    warped = []
    for t, fr in enumerate(frames):
        dx = -(t - mid) * motion  # 邻帧拧到当前
        warped.append(shift_image(fr, dx))
    good = temporal_mean(warped)
    bad = temporal_mean(frames)
    conf = float(np.clip(conf, 0.0, 1.0))
    return conf * good + (1.0 - conf) * bad


def denoise_pipeline(frames, motion, strength, conf):
    """空域强度 + 时域融合（受运动置信影响）的简易管线。"""
    mid = len(frames) // 2
    fused = aligned_fuse(frames, motion, conf)
    # 当前帧也做一点空域；强度大 → 糊
    out = spatial_smooth(fused, strength)
    return out, frames[mid]


def plot_three_failures():
    """总览：三种翻车并排对照。"""
    h, w = 90, 150
    sigma = 0.12
    cleans, noisies = build_clip(h, w, 5, 6, sigma, seed=7)
    mid = 2

    # 1) 过平滑：强度拧爆
    over = spatial_smooth(noisies[mid], strength=3.5)

    # 2) 时域闪烁：同一底图用不同强度，差一张「闪一下」的差图
    mild = spatial_smooth(noisies[mid], strength=0.6)
    flicker_a = spatial_smooth(add_awgn(cleans[mid], sigma, np.random.default_rng(1)), 0.5)
    flicker_b = spatial_smooth(add_awgn(cleans[mid], sigma, np.random.default_rng(2)), 2.6)
    flicker_diff = np.clip(np.abs(flicker_a - flicker_b) * 3.5, 0, 1)

    # 3) 运动拖影：硬平均
    smear = temporal_mean(noisies)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净参考", TEAL),
        (axes[0, 1], noisies[mid], "含噪单帧", MUTED),
        (axes[0, 2], over, "翻车① 过平滑 → 糊", WAVE),
        (axes[1, 0], mild, "强度合适（对照）", TEAL),
        (axes[1, 1], flicker_diff, "翻车② 帧间差 → 闪", WAVE),
        (axes[1, 2], smear, "翻车③ 硬叠 → 拖影", WAVE),
    ]
    for ax, img, title, color in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("三种翻车一眼对照：糊 · 闪 · 拖影", fontsize=14, color=INK)
    save_fig(fig, "ch07_three_failures.png")


def plot_oversmooth():
    """过平滑阶梯：强度从小到大。"""
    h, w = 100, 160
    clean = make_clean_frame(h, w, w // 2 - 7)
    rng = np.random.default_rng(3)
    noisy = add_awgn(clean, 0.12, rng)
    strengths = [0.0, 0.8, 1.8, 3.5]
    labels = ["含噪原图", "轻度 σ=0.8", "中度 σ=1.8", "过平滑 σ=3.5"]

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.5), layout="constrained")
    for ax, s, lab in zip(axes, strengths, labels):
        img = noisy if s == 0 else spatial_smooth(noisy, s)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        color = WAVE if s >= 3.0 else (TEAL if s > 0 else MUTED)
        ax.set_title(lab, fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        if s >= 3.0:
            ax.text(
                0.5,
                -0.12,
                "边糊 · 棋盘没了",
                transform=ax.transAxes,
                ha="center",
                fontsize=10,
                color=WAVE,
            )
    fig.suptitle("旋钮① 强度：拧过头 = 去沙也去纹", fontsize=13, color=INK)
    save_fig(fig, "ch07_oversmooth.png")


def plot_flicker():
    """时域闪烁：同一场景、不同帧用不同强度 → 时间曲线抖。"""
    h, w = 80, 140
    clean = make_clean_frame(h, w, w // 2 - 7)
    rng = np.random.default_rng(9)
    n = 9
    # 稳定管线：每帧同一强度
    stable = []
    # 闪烁管线：强度在 0.4～2.8 之间乱跳（模拟参数抖动 / 自适应不稳）
    flaky = []
    strengths_flaky = [0.5, 2.4, 0.6, 2.7, 0.4, 2.5, 0.7, 2.6, 0.5]
    # 用棋盘区对比度当「清晰度」：乱跳时曲线抖，肉眼对应一糊一清的闪
    chess = (slice(h - 34, h - 6), slice(6, 34))
    contrast_stable = []
    contrast_flaky = []
    for t in range(n):
        noisy = add_awgn(clean, 0.12, rng)
        s_ok = spatial_smooth(noisy, 0.9)
        s_bad = spatial_smooth(noisy, strengths_flaky[t])
        stable.append(s_ok)
        flaky.append(s_bad)
        contrast_stable.append(float(np.std(s_ok[chess])))
        contrast_flaky.append(float(np.std(s_bad[chess])))

    fig = plt.figure(figsize=(11.2, 5.8), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    # 上排：稳定三帧 + 闪烁三帧差
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(stable[1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax0.set_title("稳定·第2帧", fontsize=11, color=TEAL)
    ax0.set_xticks([])
    ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(stable[4], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax1.set_title("稳定·第5帧", fontsize=11, color=TEAL)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(flaky[1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax2.set_title("乱拧·第2帧（轻）", fontsize=11, color=WAVE)
    ax2.set_xticks([])
    ax2.set_yticks([])

    ax3 = fig.add_subplot(gs[0, 3])
    ax3.imshow(flaky[4], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax3.set_title("乱拧·第5帧（重）", fontsize=11, color=WAVE)
    ax3.set_xticks([])
    ax3.set_yticks([])

    # 下排：棋盘对比度随时间（乱跳 = 清晰度忽高忽低 → 闪）
    axc = fig.add_subplot(gs[1, :])
    xs = np.arange(1, n + 1)
    axc.plot(xs, contrast_stable, "-o", color=TEAL, lw=2, label="强度固定 → 平稳")
    axc.plot(xs, contrast_flaky, "-o", color=WAVE, lw=2, label="强度乱跳 → 闪烁")
    axc.set_xlabel("帧序号")
    axc.set_ylabel("棋盘区对比度（std）")
    axc.set_title("旋钮② 时域参数不一致 → 清晰度忽高忽低地「闪」", fontsize=12, color=INK)
    axc.legend(frameon=False, loc="upper right")
    axc.spines["top"].set_visible(False)
    axc.spines["right"].set_visible(False)
    axc.grid(True, color="#e6dccb", zorder=0)
    axc.set_axisbelow(True)

    save_fig(fig, "ch07_flicker.png")


def plot_smear():
    """运动拖影：硬平均 vs 高置信对齐。"""
    h, w = 100, 170
    cleans, noisies = build_clip(h, w, 5, 6, 0.12, seed=4)
    mid = 2
    hard = temporal_mean(noisies)
    good = aligned_fuse(noisies, motion=6, conf=1.0)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.6), layout="constrained")
    imgs = [cleans[mid], noisies[mid], hard, good]
    titles = ["干净当前帧", "含噪当前帧", "置信≈0：硬叠 → 拖影", "置信=1：对齐融合"]
    colors = [TEAL, MUTED, WAVE, TEAL]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("旋钮③ 运动置信：不信对齐 → 拖影；信且对齐对 → 边在沙少", fontsize=12, color=INK)
    save_fig(fig, "ch07_smear.png")


def plot_knobs():
    """三旋钮对照卡片。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    cards = [
        (0.3, 3.2, "① 强度", "空域 / 块匹配力度", "太小：沙还在\n太大：边糊、纹理没", WAVE),
        (3.5, 3.2, "② 时域窗口", "借几帧来投票", "太大 + 不稳：闪\n运动未对齐：拖", TEAL),
        (6.7, 3.2, "③ 运动置信", "对齐结果信几成", "低：退回硬叠拖影\n高且估错：假影", GOLD),
    ]
    for x, y, title, sub, tip, color in cards:
        box = FancyBboxPatch(
            (x, y - 0.2),
            2.8,
            2.4,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=PAPER_CARD,
            edgecolor=color,
            linewidth=2.2,
        )
        ax.add_patch(box)
        ax.text(x + 1.4, y + 1.9, title, ha="center", fontsize=14, color=color, fontweight="bold")
        ax.text(x + 1.4, y + 1.45, sub, ha="center", fontsize=11, color=INK)
        ax.text(x + 1.4, y + 0.55, tip, ha="center", va="center", fontsize=10, color=MUTED)

    # 底部：锐化提醒
    foot = FancyBboxPatch(
        (0.3, 0.35),
        9.4,
        1.5,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=1.6,
    )
    ax.add_patch(foot)
    ax.text(
        5.0,
        1.35,
        "和锐化的关系（先记一句）",
        ha="center",
        fontsize=13,
        color=WAVE,
        fontweight="bold",
    )
    ax.text(
        5.0,
        0.75,
        "降噪后再猛锐化，会把残余沙子重新放大——\n"
        "像擦桌子：先擦干净再抛光；湿布还沾灰时猛抛，灰会抹成一道道。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.set_title("工程旋钮对照表（第 7 篇要拧的三颗）", fontsize=14, color=INK, pad=8)
    save_fig(fig, "ch07_knobs.png")


def plot_sharpen_trap():
    """降噪后猛锐 → 残余噪声回潮。"""
    h, w = 100, 160
    clean = make_clean_frame(h, w, w // 2 - 7)
    rng = np.random.default_rng(12)
    noisy = add_awgn(clean, 0.14, rng)
    mild = spatial_smooth(noisy, 1.2)

    # 简单锐化：原图 + 残差增益
    def sharpen(img, amount):
        blur = cv2.GaussianBlur(img.astype(np.float64), (0, 0), 0.8)
        return np.clip(img + amount * (img - blur), 0, 1)

    sharp_ok = sharpen(mild, 0.4)
    sharp_hard = sharpen(mild, 2.2)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.5), layout="constrained")
    imgs = [noisy, mild, sharp_ok, sharp_hard]
    titles = ["含噪", "轻度降噪", "降噪 + 轻锐", "降噪 + 猛锐"]
    colors = [MUTED, TEAL, TEAL, WAVE]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[3].text(
        0.5,
        -0.12,
        "沙子又回来了",
        transform=axes[3].transAxes,
        ha="center",
        fontsize=10,
        color=WAVE,
    )
    fig.suptitle("降噪后再猛锐：残余噪声被放大", fontsize=13, color=INK)
    save_fig(fig, "ch07_sharpen_trap.png")


def plot_my_fail():
    """改这里：按用户旋钮生成四种对照。"""
    h, w = 100, 170
    n = max(1, int(MY_TEMPORAL_N))
    if n % 2 == 0:
        n += 1
    motion = int(MY_MOTION)
    strength = float(MY_STRENGTH)
    conf = float(MY_MOTION_CONF)
    sigma = float(MY_SIGMA)

    cleans, noisies = build_clip(h, w, n, motion, sigma, seed=11)
    mid = n // 2
    out, cur = denoise_pipeline(noisies, motion, strength, conf)
    hard = temporal_mean(noisies) if n > 1 else noisies[0].copy()
    # 仅空域、不管时域
    spat_only = spatial_smooth(cur, strength)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.7), layout="constrained")
    imgs = [cleans[mid], cur, spat_only, out]
    titles = [
        "干净当前帧",
        "含噪当前帧",
        f"只拧强度 σ={strength:g}",
        f"完整管线 N={n} 置信={conf:g}",
    ]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    # 诊断标签
    tags = []
    if strength >= 2.8:
        tags.append("强度偏大→糊风险")
    if motion > 0 and conf < 0.45 and n >= 3:
        tags.append("置信偏低→拖影风险")
    if n >= 7 and conf < 0.6:
        tags.append("窗口偏大需对齐")
    if not tags:
        tags.append("参数相对温和")
    fig.suptitle(
        f"我的翻车实验：运动={motion}px/帧 · σ噪声={sigma:.3f} · " + "；".join(tags),
        fontsize=12,
        color=WAVE if "风险" in "".join(tags) else TEAL,
    )
    # 顺带对比硬平均边缘，供自检外的肉眼参考
    _ = hard
    save_fig(fig, "ch07_my_fail.png")


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def self_check():
    """教学自检：三种翻车可复现；旋钮方向正确。"""
    h, w = 72, 120

    # 1) 过平滑：强模糊相对干净图的边缘应更「摊」（梯度均值上升或棋盘对比下降）
    clean = make_clean_frame(h, w, w // 2 - 7)
    rng = np.random.default_rng(0)
    noisy = add_awgn(clean, 0.12, rng)
    mild = spatial_smooth(noisy, 0.7)
    heavy = spatial_smooth(noisy, 3.5)
    # 棋盘区对比：过平滑应更小
    chess = (slice(h - 34, h - 6), slice(6, 34))
    contrast_mild = float(np.std(mild[chess]))
    contrast_heavy = float(np.std(heavy[chess]))
    assert contrast_heavy < contrast_mild * 0.55, (contrast_heavy, contrast_mild)

    # 2) 闪烁：强度乱跳时，相邻帧整图差应远大于固定强度
    clean2 = make_clean_frame(h, w, w // 2 - 7)
    rng2 = np.random.default_rng(1)
    stable_frames, flaky_frames = [], []
    flaky_s = [0.5, 2.5, 0.6, 2.8, 0.4, 2.6]
    for t in range(6):
        nimg = add_awgn(clean2, 0.12, rng2)
        stable_frames.append(spatial_smooth(nimg, 0.9))
        flaky_frames.append(spatial_smooth(nimg, flaky_s[t]))
    diff_stable = [mse(stable_frames[i], stable_frames[i + 1]) for i in range(5)]
    diff_flaky = [mse(flaky_frames[i], flaky_frames[i + 1]) for i in range(5)]
    mean_diff_stable = float(np.mean(diff_stable))
    mean_diff_flaky = float(np.mean(diff_flaky))
    assert mean_diff_flaky > mean_diff_stable * 3.0, (mean_diff_flaky, mean_diff_stable)

    # 3) 拖影：运动时硬平均 MSE > 高置信对齐
    cleans, noisies = build_clip(h, w, 5, 5, 0.12, seed=2)
    mid = 2
    hard = temporal_mean(noisies)
    good = aligned_fuse(noisies, motion=5, conf=1.0)
    bad_conf = aligned_fuse(noisies, motion=5, conf=0.0)
    err_hard = mse(hard, cleans[mid])
    err_good = mse(good, cleans[mid])
    err_bad = mse(bad_conf, cleans[mid])
    assert err_good < err_hard * 0.55, (err_good, err_hard)
    assert abs(err_bad - err_hard) < 1e-9  # conf=0 即硬平均

    # 4) 猛锐放大残余噪声：相对干净图的误差应变差
    mild2 = spatial_smooth(noisy, 0.6)
    blur = cv2.GaussianBlur(mild2.astype(np.float64), (0, 0), 0.8)
    sharp = np.clip(mild2 + 2.5 * (mild2 - blur), 0, 1)
    err_mild = mse(mild2, clean)
    err_sharp = mse(sharp, clean)
    assert err_sharp > err_mild * 1.15, (err_sharp, err_mild)

    print(
        f"自检：棋盘对比 轻={contrast_mild:.4f} 重={contrast_heavy:.4f}；"
        f"闪烁帧差 稳={mean_diff_stable:.6f} 乱={mean_diff_flaky:.6f}；"
        f"拖影 MSE 硬={err_hard:.5f} 对齐={err_good:.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_three_failures()
    plot_oversmooth()
    plot_flicker()
    plot_smear()
    plot_knobs()
    plot_sharpen_trap()
    plot_my_fail()
    self_check()


if __name__ == "__main__":
    main()
