"""第 2 篇：色调映射 · 大世界塞进小屏幕。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch02_tonemap.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch02_tonemap.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch02_my_tonemap.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch02_my_tonemap.png。
# 场景峰值：窗外阳光大概能到几千 nit；教学用圆整。
MY_SCENE_PEAK = 2000.0
# 屏幕峰值：SDR 示意约 100；常见 HDR 电视几百到一千。
MY_DISPLAY_PEAK = 400.0
# 全局曲线「中间调」锚点（nit）。越大 → 中间越暗、高光压得更狠。
MY_MID_NIT = 100.0
# 局部对比强度 0~1：越大，局部边缘越「立」；0 近似纯全局。
MY_LOCAL_STRENGTH = 0.55
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def map_to_display(L, display_peak, mid=100.0, scene_white=100.0):
    """把场景亮度压进 [0, display_peak]。

    教学示意（不是片源工业管线）：
    - 场景「纸白」附近约落到 min(100, 0.9×屏峰)；
    - 超过纸白的高光，用软肩弯进剩余 headroom，渐近贴屏峰；
    - mid 越大，肩弯得越早（高光更老实，中间更容易闷）。
    """
    L = np.asarray(L, dtype=float)
    peak = float(display_peak)
    white = float(scene_white)
    mid = max(float(mid), 1e-6)
    target_white = min(100.0, peak * 0.9)
    headroom = max(peak - target_white, 1e-6)
    # 纸白以下：近似按比例；纸白以上：excess/(excess+mid) 吃满余量
    base = (L / max(white, 1e-9)) * target_white
    excess = np.maximum(L - white, 0.0)
    shoulder = headroom * (excess / (excess + mid))
    out = np.where(L <= white, base, target_white + shoulder)
    return np.clip(out, 0.0, peak)


def local_boost(L, mapped, strength=0.5, window=31):
    """极简局部色调映射示意：全局结果 + 局部对比残差。

    思路：场景亮度相对局部均值的比，带到映射后的画面上。
    strength=0 → 纯全局；越大越「立」，但可能晕边（这里只做温和示意）。
    """
    L = np.asarray(L, dtype=float)
    mapped = np.asarray(mapped, dtype=float)
    if L.ndim == 1:
        # 1D 条带：用滑动均值当「局部」
        pad = window // 2
        kernel = np.ones(window) / window
        padded = np.pad(L, (pad, pad), mode="edge")
        local_mean = np.convolve(padded, kernel, mode="valid")
    else:
        # 2D：简单盒滤
        from numpy.lib.stride_tricks import sliding_window_view

        pad = window // 2
        padded = np.pad(L, ((pad, pad), (pad, pad)), mode="edge")
        windows = sliding_window_view(padded, (window, window))
        local_mean = windows.mean(axis=(-1, -2))

    ratio = L / np.maximum(local_mean, 1e-6)
    # 把对比残差压到温和范围
    contrast = np.clip(ratio, 0.55, 1.8)
    local = mapped * (1.0 + strength * (contrast - 1.0))
    peak = float(np.max(mapped)) if mapped.size else 1.0
    return np.clip(local, 0.0, max(peak, 1e-6))


def make_scene_strip(n=420):
    """合成一条「窗外 + 室内」亮度剖面（nit）。"""
    x = np.linspace(0, 1, n)
    # 左半：室内墙/脸约 20~80；右半：窗外天空/高光飙到上千
    indoor = 35 + 40 * np.sin(2 * np.pi * 3 * x) ** 2
    outdoor = 180 + 900 * np.exp(-((x - 0.78) ** 2) / (2 * 0.03**2))
    outdoor += 400 * np.exp(-((x - 0.62) ** 2) / (2 * 0.02**2))
    blend = 1 / (1 + np.exp(-(x - 0.48) * 28))
    L = indoor * (1 - blend) + outdoor * blend
    # 加一点云纹理
    L = L + 18 * np.sin(40 * np.pi * x) * blend
    return x, np.clip(L, 1.0, None)


def make_scene_image(h=120, w=360):
    """假图：左暗右亮，中间一道窗框边缘，用来比全局/局部。"""
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx / (w - 1.0)
    y = yy / (h - 1.0)
    indoor = 28 + 22 * (0.5 + 0.5 * np.sin(8 * np.pi * y))
    sky = 220 + 1400 * np.exp(-((x - 0.72) ** 2) / 0.04)
    sky = sky * (0.85 + 0.15 * np.sin(18 * np.pi * y))
    blend = 1 / (1 + np.exp(-(x - 0.45) * 35))
    L = indoor * (1 - blend) + sky * blend
    # 窗框：窄条暗边
    frame = (np.abs(x - 0.45) < 0.018).astype(float)
    L = L * (1 - 0.75 * frame) + 12 * frame
    return L


def fig_overflow():
    """图 2-1：场景亮度远超屏幕能装的高度。"""
    x, L = make_scene_strip()
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.fill_between(x, 0, L, color=WAVE, alpha=0.22, zorder=2)
    ax.plot(x, L, color=WAVE, lw=2.2, label="场景亮度（nit）", zorder=3)
    ax.axhline(100, color=TEAL, lw=2, ls="--", label="SDR 屏示意峰值 ≈ 100 nit", zorder=4)
    ax.axhline(400, color=GOLD, lw=1.6, ls=":", label="常见 HDR 屏峰值 ≈ 400 nit", zorder=4)
    ax.annotate(
        "装不下的高光\n（直接裁会糊白）",
        xy=(0.78, float(L[int(0.78 * (len(L) - 1))])),
        xytext=(0.52, 1600),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
        fontsize=10,
        color=INK,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2200)
    ax.set_xlabel("从左到右：室内 → 窗外")
    ax.set_ylabel("亮度（nit）")
    ax.set_title("场景动态范围 vs 屏幕能装下的高度")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    save_fig(fig, "ch02_overflow.png")


def fig_global_curve():
    """图 2-2：全局压曲线，同一条曲线管整幅。"""
    L = np.linspace(0, 4000, 600)
    y100 = map_to_display(L, 100, mid=100)
    y400 = map_to_display(L, 400, mid=100)
    y1000 = map_to_display(L, 1000, mid=100)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))

    ax = axes[0]
    ax.plot(L, y100, color=WAVE, lw=2.2, label="映到 100 nit 屏")
    ax.plot(L, y400, color=TEAL, lw=2.2, label="映到 400 nit 屏")
    ax.plot(L, y1000, color=GOLD, lw=2.0, label="映到 1000 nit 屏")
    ax.plot([0, 1000], [0, 1000], color=MUTED, lw=1, ls="--", alpha=0.7, label="理想 1:1（装得下才行）")
    ax.set_xlim(0, 2500)
    ax.set_ylim(0, 1100)
    ax.set_xlabel("场景亮度（nit）")
    ax.set_ylabel("映射后亮度（nit）")
    ax.set_title("全局软肩曲线：整幅共用一条")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    x, scene = make_scene_strip(360)
    m100 = map_to_display(scene, 100)
    m400 = map_to_display(scene, 400)
    ax.plot(x, scene, color=MUTED, lw=1.4, alpha=0.75, label="原场景")
    ax.plot(x, m100, color=WAVE, lw=2.2, label="→ 100 nit 屏")
    ax.plot(x, m400, color=TEAL, lw=2.2, label="→ 400 nit 屏")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2200)
    ax.set_xlabel("剖面位置")
    ax.set_ylabel("亮度（nit）")
    ax.set_title("同一条剖面，按屏峰压扁")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch02_global_curve.png")


def fig_local_vs_global():
    """图 2-3：全局压平 vs 局部保住对比。"""
    img = make_scene_image()
    g = map_to_display(img, 100, mid=100)
    loc = local_boost(img, g, strength=0.65, window=25)

    def to_show(arr, peak=100.0):
        # 显示成 0~1 灰阶，按屏峰归一
        return np.clip(arr / peak, 0, 1)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6))

    ax = axes[0, 0]
    ax.imshow(to_show(img, peak=float(img.max())), cmap="gray", aspect="auto", vmin=0, vmax=1)
    ax.set_title("原场景（示意，很亮处会过曝）")
    ax.axis("off")

    ax = axes[0, 1]
    # 画一条横切的亮度曲线对比
    row = img.shape[0] // 2
    xs = np.linspace(0, 1, img.shape[1])
    ax.plot(xs, img[row], color=MUTED, lw=1.5, label="原场景")
    ax.plot(xs, g[row], color=WAVE, lw=2.0, label="全局映射 → 100 nit")
    ax.plot(xs, loc[row], color=TEAL, lw=2.0, label="局部加强")
    ax.set_xlabel("从左到右")
    ax.set_ylabel("亮度（nit）")
    ax.set_title("窗边那一行的亮度剖面")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1, 0]
    ax.imshow(to_show(g, peak=100), cmap="gray", aspect="auto", vmin=0, vmax=1)
    ax.set_title("全局：能塞进屏，但窗边对比变钝")
    ax.axis("off")
    ax.text(
        0.02,
        0.08,
        "整幅共用一条曲线",
        transform=ax.transAxes,
        color=WAVE,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc=SOFT, ec="none"),
    )

    ax = axes[1, 1]
    ax.imshow(to_show(loc, peak=100), cmap="gray", aspect="auto", vmin=0, vmax=1)
    ax.set_title("局部：整体仍压进屏，边缘更「立」")
    ax.axis("off")
    ax.text(
        0.02,
        0.08,
        "全局底 + 局部对比",
        transform=ax.transAxes,
        color=TEAL,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc=TEAL_SOFT, ec="none"),
    )

    fig.suptitle("全局压曲线 vs 局部保持对比（示意假图）", color=INK, fontsize=13, y=1.01)
    fig.tight_layout()
    save_fig(fig, "ch02_local_vs_global.png")


def fig_peak_family():
    """图 2-4：同一内容，按不同屏峰映射。"""
    x, scene = make_scene_strip(400)
    peaks = [100, 400, 1000]
    colors = [WAVE, TEAL, GOLD]
    labels = ["SDR ≈ 100 nit", "HDR 电视 ≈ 400 nit", "亮 HDR ≈ 1000 nit"]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
    for ax, peak, color, label in zip(axes, peaks, colors, labels):
        mapped = map_to_display(scene, peak)
        # 条带图：把映射结果画成热力条
        strip = np.tile(mapped, (48, 1))
        ax.imshow(
            strip,
            aspect="auto",
            cmap="magma",
            vmin=0,
            vmax=peak,
            extent=[0, 1, 0, 1],
            origin="lower",
        )
        ax.set_title(f"{label}\n屏峰 {peak} nit", fontsize=11)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["室内", "窗", "外景"], fontsize=9)
        ax.set_yticks([])
        # 峰值标注
        ax.text(
            0.5,
            -0.18,
            f"映射后最大 ≈ {mapped.max():.0f} nit",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            color=MUTED,
        )
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(2)

    fig.suptitle("同一条 HDR 场景，按屏峰值重新装进盒子", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch02_peak_family.png")


def fig_meta_hint():
    """图 2-5：为什么播放器要知道「片源有多亮」——为 PQ/元数据铺垫。"""
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.4, 3.2, 2.6, 2.0, WAVE, "片源\n「最亮大概到哪」\n(如 MaxCLL)"),
        (3.7, 3.2, 2.6, 2.0, TEAL, "屏幕\n「我自己峰值多少」"),
        (7.0, 3.2, 2.6, 2.0, GOLD, "色调映射\n选曲线 / 压多少"),
    ]
    for x, y, w, h, color, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.2",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    ax.annotate("", xy=(3.55, 4.2), xytext=(3.1, 4.2), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
    ax.annotate("", xy=(6.85, 4.2), xytext=(6.4, 4.2), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))

    ax.text(
        5.0,
        1.6,
        "缺了左边的「有多亮」，播放器只能猜：压狠了发灰，压轻了糊白。\n"
        "下一篇 PQ 把「代码值对 nit」钉死；再往后元数据告诉盒子怎么装。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.45", fc=TEAL_SOFT, ec="none"),
    )
    ax.set_title("色调映射需要两头的尺子", color=INK, fontsize=13, pad=8)
    save_fig(fig, "ch02_meta_hint.png")


def fig_mine():
    """用户「改这里」输出。"""
    x, scene = make_scene_strip(400)
    # 略微缩放场景峰值到 MY_SCENE_PEAK
    scene = scene / max(float(scene.max()), 1e-9) * MY_SCENE_PEAK
    mapped = map_to_display(scene, MY_DISPLAY_PEAK, mid=MY_MID_NIT)
    local = local_boost(scene, mapped, strength=MY_LOCAL_STRENGTH, window=31)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})

    ax = axes[0]
    ax.plot(x, scene, color=MUTED, lw=1.6, label=f"场景（峰≈{scene.max():.0f} nit）")
    ax.plot(x, mapped, color=WAVE, lw=2.2, label=f"全局 → 屏峰 {MY_DISPLAY_PEAK:.0f}")
    ax.plot(x, local, color=TEAL, lw=2.0, label=f"局部 strength={MY_LOCAL_STRENGTH:.2f}")
    ax.axhline(MY_DISPLAY_PEAK, color=GOLD, ls="--", lw=1.4, label="屏峰值上限")
    ax.set_ylabel("亮度（nit）")
    ax.set_title("你的配方：全局曲线 + 局部对比")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    # 条带：上全局下局部
    g_strip = np.tile(mapped / max(MY_DISPLAY_PEAK, 1e-9), (28, 1))
    l_strip = np.tile(local / max(MY_DISPLAY_PEAK, 1e-9), (28, 1))
    ax.imshow(g_strip, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, 1, 0.55, 1.0])
    ax.imshow(l_strip, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, 1, 0.05, 0.50])
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1)
    ax.set_yticks([0.275, 0.775])
    ax.set_yticklabels(["局部", "全局"])
    ax.set_xlabel("室内 → 窗外")
    ax.set_title("映射后的外观条带（越亮越「跳」）")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "ch02_my_tonemap.png")


def self_check():
    """固定抽检：曲线单调、屏峰封顶、局部强度边界。"""
    L = np.array([0.0, 50.0, 100.0, 500.0, 2000.0, 4000.0])
    y = map_to_display(L, 400.0, mid=100.0)
    assert np.all(np.diff(y) >= -1e-9), "全局映射应大致单调不减"
    assert y[-1] <= 400.0 + 1e-6, "不得超过屏峰"
    assert 70.0 <= y[2] <= 110.0, "纸白附近应落在参考白量级，不应顶满 HDR 屏"
    y1000 = map_to_display(L, 1000.0, mid=100.0)
    assert y1000[-1] > y[-1] + 50.0, "更高屏峰应让极端高光明显更亮"
    hard = map_to_display(np.array([1e6]), 100.0)[0]
    assert hard <= 100.0 + 1e-6, "极端高光也要夹在屏峰内"

    img = make_scene_image(64, 160)
    g = map_to_display(img, 100.0)
    z0 = local_boost(img, g, strength=0.0)
    assert np.allclose(z0, g, atol=1e-6), "strength=0 应等于纯全局"

    x, scene = make_scene_strip(200)
    m = map_to_display(scene, MY_DISPLAY_PEAK, mid=MY_MID_NIT)
    assert m.max() <= MY_DISPLAY_PEAK + 1e-6
    print("自检通过")


def main():
    use_style()
    fig_overflow()
    fig_global_curve()
    fig_local_vs_global()
    fig_peak_family()
    fig_meta_hint()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
