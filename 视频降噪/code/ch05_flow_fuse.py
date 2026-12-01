"""第 5 篇：对齐后再融合——光流帮你找对应点。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch05_flow_fuse.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch05_flow_fuse.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch05_my_fuse.png；课文对照图按固定参数重画。

本篇用「整幅平移」模拟光流对齐，不展开光流求解；细节见「视频图片拼接防抖」专题。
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
# 只影响 ch05_my_fuse.png。
# MY_MOTION：物体每帧水平平移的像素（>0 才看得出对齐价值）。
# MY_N_FRAMES：参与融合的帧数（建议奇数，如 3 / 5 / 7）。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
# MY_FLOW_ERROR：故意给错的光流误差（像素）。0 = 完美对齐；加大可看假影。
# MY_OCCLUDE：是否在右侧加一块「露出/遮挡」区域（True/False）。
MY_MOTION = 6
MY_N_FRAMES = 5
MY_SIGMA = 0.12
MY_FLOW_ERROR = 0
MY_OCCLUDE = False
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


def make_clean_frame(h, w, bar_x, bar_w=16, occlude=False, occlude_x=None):
    """灰底 + 竖亮条；可选右侧遮挡块（模拟前后帧露出不同内容）。"""
    img = np.full((h, w), 0.40, dtype=np.float64)
    # 细水平纹理，方便看出错位
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 1, :] *= 0.82

    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.90

    if occlude:
        ox = w - 36 if occlude_x is None else int(occlude_x)
        # 一块较暗的「门框/前景」，位置固定；物体条穿过时会像被挡住
        img[:, ox : ox + 22] = 0.22
        img[h // 3 : 2 * h // 3, ox + 4 : ox + 18] = 0.55
    return img


def add_awgn(img, sigma, rng):
    noisy = img + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0.0, 1.0)


def shift_image(img, dx, dy=0.0):
    """用滚动近似整幅平移；空出来的边用边缘填充。教学用，代替真正的光流 warp。"""
    h, w = img.shape
    sx = int(round(dx))
    sy = int(round(dy))
    out = np.roll(np.roll(img, sy, axis=0), sx, axis=1)
    if sx > 0:
        out[:, :sx] = img[:, :1]
    elif sx < 0:
        out[:, sx:] = img[:, -1:]
    if sy > 0:
        out[:sy, :] = img[:1, :]
    elif sy < 0:
        out[sy:, :] = img[-1:, :]
    return out


def build_clip(h, w, n_frames, motion, sigma, seed=0, occlude=False):
    """竖条每帧平移 motion 像素；返回干净帧、含噪帧、相对当前帧的真位移。"""
    rng = np.random.default_rng(seed)
    mid = n_frames // 2
    base_x = w // 2 - 8 - mid * motion
    cleans, noisies, true_dx = [], [], []
    for t in range(n_frames):
        clean = make_clean_frame(h, w, base_x + t * motion, occlude=occlude)
        noisy = add_awgn(clean, sigma, rng)
        cleans.append(clean)
        noisies.append(noisy)
        # 邻帧相对当前帧：要把邻帧拧到当前，需要把内容往回搬 (-(t-mid)*motion)
        true_dx.append(-(t - mid) * motion)
    return cleans, noisies, true_dx


def naive_temporal_mean(frames):
    return np.mean(np.stack(frames, axis=0), axis=0)


def aligned_fuse(frames, shifts, weights=None):
    """先按 shifts 把每帧 warp 到参考，再加权平均。

    shifts[i]：第 i 帧相对参考帧的位移（像素），warp 时用 shift_image(frame, shifts[i])。
    约定：shifts 表示「邻帧内容应往哪个方向挪，才能对齐到参考」。
    """
    warped = [shift_image(f, dx) for f, dx in zip(frames, shifts)]
    stack = np.stack(warped, axis=0)
    if weights is None:
        return stack.mean(axis=0), warped
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    fused = np.tensordot(w, stack, axes=(0, 0))
    return fused, warped


def reliability_weights(n, mid, flow_errors):
    """教学权重：流误差越大，权重越低；当前帧权重最高。"""
    w = []
    for i, err in enumerate(flow_errors):
        if i == mid:
            w.append(1.0)
        else:
            # 误差 0 → 权 1；误差大 → 权趋近 0.15
            w.append(0.15 + 0.85 * np.exp(-0.35 * abs(err)))
    return w


def plot_pipeline():
    """图 5-1：对齐再融合四步流水线。"""
    fig, ax = plt.subplots(figsize=(11.2, 4.2), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("对齐后再融合：四步流水线（教学版）", fontsize=14, color=INK, pad=6)

    def card(x, y, title, body, face, edge):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                2.8,
                3.2,
                boxstyle="round,pad=0.12,rounding_size=0.28",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.8,
            )
        )
        ax.text(x + 1.4, y + 2.55, title, ha="center", fontsize=12, color=edge, fontweight="bold")
        ax.text(x + 1.4, y + 1.35, body, ha="center", va="center", fontsize=10.5, color=INK)

    cards = [
        (0.4, 0.7, "① 取邻帧", "前一帧 / 当前 / 后一帧\n都带着各自的沙子", TEAL_SOFT, TEAL),
        (3.7, 0.7, "② 估运动", "光流或块平移\n「对应点挪了多少」", SOFT, WAVE),
        (7.0, 0.7, "③ Warp 对齐", "把邻帧拧到当前坐标\n同一物体叠在一起", TEAL_SOFT, TEAL),
        (10.3, 0.7, "④ 加权融合", "可信的帧权重大\n遮挡 / 错流降权", SOFT, WAVE),
    ]
    for c in cards:
        card(*c)

    for x0 in (3.2, 6.5, 9.8):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 2.3),
                (x0 + 0.45, 2.3),
                arrowstyle="-|>",
                mutation_scale=14,
                lw=1.6,
                color=MUTED,
            )
        )

    ax.text(
        7.0,
        0.25,
        "口诀：先找对应点 → 再叠 → 再平均。没对齐就平均 = 欢迎拖影。",
        ha="center",
        fontsize=11,
        color=TEAL,
    )
    save_fig(fig, "ch05_pipeline.png")


def plot_warp_idea():
    """图 5-2：平移示意——邻帧拧到当前。"""
    h, w = 72, 140
    motion = 18
    clean0 = make_clean_frame(h, w, w // 2 - 8 - motion)
    clean1 = make_clean_frame(h, w, w // 2 - 8)
    warped = shift_image(clean0, motion)  # 把前帧往右拧，对齐当前

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), layout="constrained")
    panels = [
        (axes[0], clean0, "邻帧（竖条偏左）"),
        (axes[1], clean1, "当前帧（竖条居中）"),
        (axes[2], warped, "邻帧 warp 之后\n与当前对齐"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    # 箭头：从左往右拧
    axes[0].annotate(
        "",
        xy=(w * 0.62, h * 0.5),
        xytext=(w * 0.38, h * 0.5),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.0),
    )
    axes[0].text(w * 0.48, h * 0.22, "要挪这么多", color=WAVE, fontsize=11, ha="center")

    fig.suptitle("白话光流：告诉你「挪几个像素」就能对齐", fontsize=14, color=INK)
    save_fig(fig, "ch05_warp_idea.png")


def plot_naive_vs_aligned():
    """图 5-3：未对齐平均 vs 对齐后融合。"""
    h, w = 96, 168
    n, motion, sigma = 5, 6, 0.12
    cleans, noisies, true_dx = build_clip(h, w, n, motion, sigma, seed=4)
    mid = n // 2
    naive = naive_temporal_mean(noisies)
    fused, _ = aligned_fuse(noisies, true_dx)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净参考（当前帧）"),
        (axes[0, 1], noisies[mid], f"含噪当前帧（σ={sigma}）"),
        (axes[1, 0], naive, "未对齐时域平均\n拖影 / 鬼影"),
        (axes[1, 1], fused, "对齐后再融合\n沙少了，边还在"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    axes[1, 0].annotate(
        "拖影",
        xy=(w * 0.52, h * 0.5),
        xytext=(w * 0.78, h * 0.22),
        color=WAVE,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )
    axes[1, 1].annotate(
        "对齐成功",
        xy=(w * 0.48, h * 0.5),
        xytext=(w * 0.72, h * 0.2),
        color=TEAL,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5),
    )

    fig.suptitle("同样 5 帧、同样在动：差就差在「先对齐」", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch05_naive_vs_aligned.png")


def plot_occlusion_and_badflow():
    """图 5-4：遮挡与错误流场假影。"""
    h, w = 96, 168
    n, motion, sigma = 5, 7, 0.10
    cleans, noisies, true_dx = build_clip(h, w, n, motion, sigma, seed=9, occlude=True)
    mid = n // 2

    # 完美对齐（但仍有遮挡区：门框固定、条在动 → 部分像素找不到真对应）
    good, _ = aligned_fuse(noisies, true_dx)

    # 故意给错光流：全体多偏 8 像素
    bad_shifts = [dx + 8 for dx in true_dx]
    bad_shifts[mid] = 0
    bad, _ = aligned_fuse(noisies, bad_shifts)

    # 遮挡区降权示意：右侧固定块附近对邻帧降权
    weights = []
    for i in range(n):
        if i == mid:
            weights.append(1.0)
        else:
            weights.append(0.35)  # 全局降权邻帧，模拟「遮挡不可信」
    cautious, _ = aligned_fuse(noisies, true_dx, weights=weights)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0), layout="constrained")
    panels = [
        (axes[0, 0], cleans[mid], "干净当前帧\n（右侧有固定前景）"),
        (axes[0, 1], good, "完美流 + 等权融合\n遮挡附近易脏"),
        (axes[1, 0], bad, "错误光流（偏了 8px）\n假影 / 重影"),
        (axes[1, 1], cautious, "对齐后对邻帧降权\n假影减轻，沙略多"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    axes[1, 0].annotate(
        "假影",
        xy=(w * 0.55, h * 0.48),
        xytext=(w * 0.78, h * 0.2),
        color=WAVE,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )

    fig.suptitle("遮挡与错误流：对齐不是万能符", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch05_occlusion_badflow.png")


def plot_weight_bars():
    """图 5-5：融合权重示意。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.0), layout="constrained")
    labels = ["t−2", "t−1", "当前 t", "t+1", "t+2"]
    # 三种策略
    equal = [1, 1, 1, 1, 1]
    trust = [0.45, 0.75, 1.0, 0.75, 0.45]
    reject = [0.15, 0.25, 1.0, 0.25, 0.15]  # 怀疑邻帧流不可信

    x = np.arange(len(labels))
    width = 0.25
    ax.bar(x - width, equal, width, label="等权（全信）", color=MUTED, edgecolor=INK)
    ax.bar(x, trust, width, label="距离衰减", color=TEAL, edgecolor=INK)
    ax.bar(x + width, reject, width, label="发现错流 → 降权", color=WAVE, edgecolor=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("相对权重")
    ax.set_ylim(0, 1.25)
    ax.set_title("加权融合：谁可信，谁说话大声", fontsize=13, color=INK)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#e6dccb", zorder=0)
    ax.set_axisbelow(True)
    ax.text(
        2,
        1.12,
        "当前帧永远最可信；邻帧流越可疑，权越低",
        ha="center",
        fontsize=11,
        color=TEAL,
    )
    save_fig(fig, "ch05_weight_bars.png")


def plot_my_fuse():
    """改这里：按用户参数对比未对齐 / 对齐 / 带误差对齐。"""
    h, w = 100, 170
    motion = int(MY_MOTION)
    n = max(1, int(MY_N_FRAMES))
    if n % 2 == 0:
        n += 1
    sigma = float(MY_SIGMA)
    flow_err = float(MY_FLOW_ERROR)
    occlude = bool(MY_OCCLUDE)

    cleans, noisies, true_dx = build_clip(h, w, n, motion, sigma, seed=11, occlude=occlude)
    mid = n // 2
    naive = naive_temporal_mean(noisies) if n > 1 else noisies[0].copy()

    used_shifts = [dx + (0 if i == mid else flow_err) for i, dx in enumerate(true_dx)]
    errs = [abs(flow_err) if i != mid else 0 for i in range(n)]
    weights = reliability_weights(n, mid, errs)
    fused, _ = aligned_fuse(noisies, used_shifts, weights=weights)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.6), layout="constrained")
    titles = [
        "干净当前帧",
        "含噪当前帧",
        f"未对齐平均 N={n}",
        f"对齐融合（流误差={flow_err:g}）",
    ]
    imgs = [cleans[mid], noisies[mid], naive, fused]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    tag = "静止" if motion == 0 else f"运动={motion}px/帧"
    occ = "，含遮挡块" if occlude else ""
    fig.suptitle(
        f"我的融合：{tag}，σ={sigma:.3f}{occ}",
        fontsize=13,
        color=INK,
    )
    save_fig(fig, "ch05_my_fuse.png")


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def self_check():
    """教学自检：对齐优于未对齐；错误流变差；静止时对齐≈普通平均。"""
    h, w = 64, 112

    # 1) 运动场景：完美对齐 MSE 应明显小于未对齐
    cleans, noisies, true_dx = build_clip(h, w, 5, 5, 0.12, seed=3)
    mid = 2
    naive = naive_temporal_mean(noisies)
    good, _ = aligned_fuse(noisies, true_dx)
    err_naive = mse(naive, cleans[mid])
    err_good = mse(good, cleans[mid])
    assert err_good < err_naive * 0.55, (err_good, err_naive)

    # 2) 故意错误流：应比完美对齐差
    bad_shifts = [dx + 6 for dx in true_dx]
    bad_shifts[mid] = 0
    bad, _ = aligned_fuse(noisies, bad_shifts)
    err_bad = mse(bad, cleans[mid])
    assert err_bad > err_good * 1.4, (err_bad, err_good)

    # 3) 静止：对齐（位移全 0）与普通平均几乎一致
    cleans0, noisies0, dx0 = build_clip(h, w, 5, 0, 0.15, seed=5)
    assert all(d == 0 for d in dx0)
    avg0 = naive_temporal_mean(noisies0)
    fuse0, _ = aligned_fuse(noisies0, dx0)
    assert mse(avg0, fuse0) < 1e-12

    # 4) 理想 AWGN：对齐后平坦区标准差应接近 σ/√N
    flat = slice(0, 10)
    std_one = float(np.std(noisies0[2][:, flat]))
    std_fuse = float(np.std(fuse0[:, flat]))
    assert std_fuse < std_one / 1.8, (std_fuse, std_one)

    print(
        f"自检：运动 MSE 未对齐={err_naive:.5f} 对齐={err_good:.5f} 错流={err_bad:.5f}；"
        f"静止平坦区 std 单帧={std_one:.4f} 融合={std_fuse:.4f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_pipeline()
    plot_warp_idea()
    plot_naive_vs_aligned()
    plot_occlusion_and_badflow()
    plot_weight_bars()
    plot_my_fuse()
    self_check()


if __name__ == "__main__":
    main()
