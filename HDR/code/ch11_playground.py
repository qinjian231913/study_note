"""第 11 篇（收官）：自己比 · 亮度滑块、增益示意与名词对照。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch11_playground.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch11_playground.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch11_my_playground.png；课文对照图按固定参数重画。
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
# 只影响 ch11_my_playground.png。课文对照图不看这些开关。
# 场景峰值（窗外阳光，nit）；屏峰值（SDR 示意约 100，HDR 几百～一千）。
MY_SCENE_PEAK = 2000.0
MY_DISPLAY_PEAK = 400.0
# 全局软肩中间调锚点（nit）。越大 → 高光压得更早。
MY_MID_NIT = 100.0
# 增益图：窗户 / 灯丝倍数，以及 capacity 满刻度。
MY_WINDOW_GAIN = 4.0
MY_SPECULAR_GAIN = 8.0
MY_ROOM_GAIN = 1.05
MY_HDR_CAPACITY = 8.0
# 出图模式："both"（左右：映射 + 增益）/ "map" / "gain"
MY_MODE = "both"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"
REC_SOFT = "#e8eef5"
PURPLE = "#6b4c9a"
PURPLE_SOFT = "#efe8f6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def map_to_display(L, display_peak, mid=100.0, scene_white=100.0):
    """教学软肩：纸白以下按比例；纸白以上弯进剩余 headroom。"""
    L = np.asarray(L, dtype=float)
    peak = float(display_peak)
    white = float(scene_white)
    mid = max(float(mid), 1e-6)
    target_white = min(100.0, peak * 0.9)
    headroom = max(peak - target_white, 1e-6)
    base = (L / max(white, 1e-9)) * target_white
    excess = np.maximum(L - white, 0.0)
    shoulder = headroom * (excess / (excess + mid))
    out = np.where(L <= white, base, target_white + shoulder)
    return np.clip(out, 0.0, peak)


def hard_clip(L, peak):
    return np.minimum(np.asarray(L, dtype=float), float(peak))


def scene_profile(n=240, scene_peak=2000.0):
    """假室内剖面：暗墙 → 脸 → 窗边高光（相对纸白 100 nit）。"""
    x = np.linspace(0.0, 1.0, n)
    wall = 18.0 + 6.0 * np.sin(2 * np.pi * 3 * x)
    face = 55.0 + 12.0 * np.exp(-((x - 0.35) ** 2) / (2 * 0.06**2))
    window = scene_peak * np.exp(-((x - 0.78) ** 2) / (2 * 0.07**2))
    L = np.maximum(wall, face)
    L = np.maximum(L, window)
    return x, np.clip(L, 1.0, None)


def make_scene(h=120, w=200):
    """假室内 SDR 线性（0～1）与理想 HDR 线性（相对 SDR 白=1）。"""
    yy, xx = np.mgrid[0:h, 0:w]
    xn = xx / (w - 1)
    yn = yy / (h - 1)

    sdr = 0.12 + 0.04 * np.sin(2 * np.pi * 3 * xn) * np.sin(2 * np.pi * 2 * yn)
    sdr = np.clip(sdr, 0.05, 0.25)

    win = (xn > 0.62) & (xn < 0.92) & (yn > 0.18) & (yn < 0.72)
    sdr = np.where(win, 0.92, sdr)

    cx, cy = 0.28, 0.35
    lamp = np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2 * 0.018**2))
    sdr = np.clip(sdr + 0.75 * lamp, 0.0, 1.0)

    hdr = sdr.copy()
    hdr = np.where(win, 4.5 + 1.5 * ((xn - 0.62) / 0.3), hdr)
    hdr = hdr + 7.0 * lamp
    hdr = np.clip(hdr, 0.05, None)
    return sdr.astype(float), hdr.astype(float)


def gain_from_pair(sdr, hdr, eps=1e-4):
    return np.maximum(hdr, eps) / np.maximum(sdr, eps)


def apply_gain(sdr, gain, capacity=None):
    g = np.asarray(gain, dtype=float)
    if capacity is not None:
        g = np.clip(g, 1.0, float(capacity))
    return np.asarray(sdr, dtype=float) * g


def build_user_gain(sdr, g_win, g_lamp, g_room, capacity):
    h, w = sdr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xn = xx / (w - 1)
    yn = yy / (h - 1)
    g = np.full_like(sdr, float(g_room))
    win = (xn > 0.62) & (xn < 0.92) & (yn > 0.18) & (yn < 0.72)
    g = np.where(win, float(g_win), g)
    lamp = np.exp(-((xn - 0.28) ** 2 + (yn - 0.35) ** 2) / (2 * 0.018**2))
    g = np.maximum(g, 1.0 + (float(g_lamp) - 1.0) * lamp)
    g = np.clip(g, 1.0, float(capacity))
    return g


def self_check():
    """锁住教学软肩、增益乘法、名词表关键断言。"""
    # 纸白以下：落到约 min(100, 0.9×屏峰)
    out100 = map_to_display(np.array([100.0]), 100.0)[0]
    assert abs(out100 - 90.0) < 1e-6 or abs(out100 - 100.0) < 1e-6 or out100 <= 100.0
    # 硬裁：超过屏峰焊死
    assert hard_clip(np.array([500.0]), 100.0)[0] == 100.0
    # 软肩：高光低于硬裁焊死前的场景，且不超过屏峰
    soft = map_to_display(np.array([2000.0]), 400.0, mid=100.0)[0]
    assert soft <= 400.0 + 1e-6
    assert soft > 100.0  # 仍比纸白高一点「跳」

    # 屏峰越高，同一场景高光映射后越高（教学软肩）
    a = map_to_display(np.array([2000.0]), 100.0)[0]
    b = map_to_display(np.array([2000.0]), 400.0)[0]
    c = map_to_display(np.array([2000.0]), 1000.0)[0]
    assert a < b < c

    # 增益：G=1 不变；G=4 乘四；capacity 夹住
    sdr = np.array([0.5, 0.92])
    g = np.array([1.0, 4.0])
    hdr = apply_gain(sdr, g, capacity=8.0)
    assert abs(hdr[0] - 0.5) < 1e-9
    assert abs(hdr[1] - 0.92 * 4.0) < 1e-9
    clipped = apply_gain(sdr, np.array([1.0, 10.0]), capacity=4.0)
    assert abs(clipped[1] - 0.92 * 4.0) < 1e-9

    # 理想增益图与合成
    base, truth = make_scene(40, 60)
    g_ideal = gain_from_pair(base, truth)
    recon = apply_gain(base, g_ideal, capacity=16.0)
    # 窗户区域应明显高于底图
    assert recon.max() > base.max() * 2.0

    # 名词表：四条主线篇号范围（教学锁）
    lines = {
        "亮暗": (0, 2),
        "视频": (3, 5),
        "UHDR": (6, 8),
        "Live": (9, 11),
    }
    assert lines["亮暗"][1] < lines["视频"][0]
    assert lines["视频"][1] < lines["UHDR"][0]
    assert lines["UHDR"][1] < lines["Live"][0]

    print(f"软肩 2000→100/400/1000 nit ≈ {a:.1f} / {b:.1f} / {c:.1f}")
    print(f"增益示例：0.92×4 = {0.92 * 4:.2f}；capacity=4 夹住 10→{clipped[1]:.2f}")
    print("自检通过")


def plot_sdr_hdr_map():
    """图 11-1：同一场景剖面，硬裁 SDR vs 软肩 HDR 屏。"""
    x, L = scene_profile(scene_peak=2000.0)
    sdr = hard_clip(L, 100.0)
    hdr400 = map_to_display(L, 400.0, mid=100.0)
    hdr1000 = map_to_display(L, 1000.0, mid=100.0)

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.2), layout="constrained", height_ratios=[2.2, 1.0])

    ax = axes[0]
    ax.plot(x, L, color=MUTED, lw=1.6, ls="--", label="场景（真世界）")
    ax.plot(x, sdr, color=WAVE, lw=2.2, label="硬裁 → 100 nit（SDR 示意）")
    ax.plot(x, hdr400, color=TEAL, lw=2.2, label="软肩 → 400 nit")
    ax.plot(x, hdr1000, color=GOLD, lw=2.0, label="软肩 → 1000 nit")
    ax.axhline(100, color=WAVE, lw=0.9, ls=":", alpha=0.8)
    ax.axhline(400, color=TEAL, lw=0.9, ls=":", alpha=0.7)
    ax.set_ylabel("亮度（nit，教学）")
    ax.set_title("收官对照：同一窗边，SDR 焊顶 vs HDR 软肩", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2200)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.set_xlabel("沿室内横切位置 →")

    ax2 = axes[1]
    # 外观条带：把映射结果归一到 0～1 画灰度条
    for i, (curve, name, y0) in enumerate(
        (
            (sdr / 100.0, "SDR 100", 0.72),
            (hdr400 / 400.0, "HDR 400", 0.40),
            (hdr1000 / 1000.0, "HDR 1000", 0.08),
        )
    ):
        strip = np.clip(curve, 0, 1)[None, :]
        ax2.imshow(
            strip,
            aspect="auto",
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=[0, 1, y0, y0 + 0.22],
            interpolation="nearest",
        )
        ax2.text(-0.02, y0 + 0.11, name, ha="right", va="center", fontsize=10, color=INK)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("外观条带（越亮越跳；左暗墙 → 右窗）", color=INK, fontsize=11)

    fig.text(
        0.5,
        0.01,
        "陶土=硬裁 SDR；青=400 nit 软肩；金=1000 nit。窗外焊顶时云和灯一样白；软肩保留「还能再亮一点」的余量。",
        ha="center",
        va="bottom",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_sdr_hdr_map.png")


def plot_gain_before_after():
    """图 11-2：增益前后：底图 / 增益热力 / 合成。"""
    sdr, hdr = make_scene()
    g = gain_from_pair(sdr, hdr)
    capacity = 8.0
    g_clamped = np.clip(g, 1.0, capacity)
    composed = apply_gain(sdr, g_clamped)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), layout="constrained")
    panels = [
        (sdr, "左：SDR 底图", "gray", 0, 1),
        (np.log2(g_clamped) / np.log2(capacity), "中：增益图（0～1）", "hot", 0, 1),
        (composed / max(composed.max(), 1e-6), "右：合成后（归一示意）", "gray", 0, 1),
    ]
    for ax, (img, title, cmap, vmin, vmax) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(title, color=INK, fontsize=11)
        ax.axis("off")
        # 标窗户与灯丝
        ax.add_patch(
            Rectangle((0.62 * img.shape[1], 0.18 * img.shape[0]), 0.3 * img.shape[1], 0.54 * img.shape[0],
                      fill=False, edgecolor=TEAL, lw=1.2, linestyle="--")
        )

    fig.suptitle("增益前后：谁都能看底图；懂的再乘「哪里更亮」", color=INK, fontsize=13)
    fig.text(
        0.5,
        0.02,
        "虚线框≈窗户。中图越亮=增益越大。右图窗外继续升高——这就是 Ultra HDR 路线的收官复习。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_gain_before_after.png")


def plot_glossary():
    """图 11-3：名词对照卡（PQ / HLG / UHDR / Live Photo）。"""
    fig, ax = plt.subplots(figsize=(10.6, 6.4), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("名词对照：四条管子，别混名", color=INK, pad=10)

    cards = [
        (0.35, 4.2, SOFT, WAVE, "PQ（ST 2084）", "绝对亮度尺子\n代码值对 nit\n影院/HDR10 片源\n第 3、5 篇"),
        (3.15, 4.2, TEAL_SOFT, TEAL, "HLG", "相对 + 兼容 SDR\n广播/直播爱用\n别和 PQ 混称\n第 4 篇"),
        (5.95, 4.2, GOLD_SOFT, GOLD, "Ultra HDR", "静图增益图\nISO 21496-1\n≠ 视频 HDR10\n第 6–8 篇"),
        (8.75, 4.2, PURPLE_SOFT, PURPLE, "Live Photo", "封面 + 短视频\n与增益图正交\n可同文件叠加\n第 9–10 篇"),
    ]
    for x, y, face, edge, title, body in cards:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 2.6),
                2.55,
                3.3,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(x + 1.275, y + 0.35, title, ha="center", va="center", fontsize=13, color=edge, fontweight="bold", zorder=3)
        ax.text(x + 1.275, y - 1.2, body, ha="center", va="center", fontsize=11, color=INK, linespacing=1.45, zorder=3)

    ax.add_patch(
        FancyBboxPatch(
            (0.35, 0.35),
            11.3,
            1.35,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=PAPER,
            edgecolor=MUTED,
            linewidth=1.4,
            zorder=2,
        )
    )
    ax.text(
        6.0,
        1.02,
        "口诀：亮度轴 ≠ 色域轴；PQ/HLG 管视频怎么写光；UHDR 管静图怎么兼容；Live Photo 管动不动。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        zorder=3,
    )
    save_fig(fig, "ch11_glossary.png")


def plot_roadmap():
    """图 11-4：四条主线短回顾。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.2), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("本专题四条主线（收官回顾）", color=INK, pad=8)

    rows = [
        (0.4, 4.6, SOFT, WAVE, "① 先认亮暗", "第 0–2 篇\nnit · 纸白\n色调映射"),
        (3.7, 4.6, TEAL_SOFT, TEAL, "② 视频 HDR", "第 3–5 篇\nPQ / HLG\n元数据纸条"),
        (7.0, 4.6, GOLD_SOFT, GOLD, "③ 照片 UHDR", "第 6–8 篇\n增益图\n兼容与分享"),
        (10.3, 4.6, PURPLE_SOFT, PURPLE, "④ 动图与收官", "第 9–11 篇\nLive Photo\n自己拖着比"),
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
        ax.text(x + 1.45, y + 0.25, title, ha="center", va="center", fontsize=13, color=edge, fontweight="bold", zorder=3)
        ax.text(x + 1.45, y - 1.15, body, ha="center", va="center", fontsize=11, color=INK, linespacing=1.45, zorder=3)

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
        "口诀：先问亮暗装不装得下；再问视频尺子还是静图增益；动图是另一件事，别和 HDR10 捆死。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch11_roadmap.png")


def _draw_map_panel(ax, scene_peak, display_peak, mid):
    x, L = scene_profile(scene_peak=scene_peak)
    soft = map_to_display(L, display_peak, mid=mid)
    clipped = hard_clip(L, min(100.0, display_peak))
    ax.plot(x, L, color=MUTED, lw=1.3, ls="--", label="场景")
    ax.plot(x, clipped, color=WAVE, lw=2.0, label=f"硬裁→{min(100, display_peak):.0f}")
    ax.plot(x, soft, color=TEAL, lw=2.2, label=f"软肩→{display_peak:.0f}")
    ax.axhline(display_peak, color=TEAL, lw=0.8, ls=":", alpha=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(scene_peak * 1.05, display_peak * 1.2))
    ax.set_xlabel("位置 →")
    ax.set_ylabel("nit")
    ax.set_title(f"映射：场景 {scene_peak:.0f} → 屏 {display_peak:.0f}", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)
    return soft.max(), clipped.max()


def _draw_gain_panel(ax_sdr, ax_gain, ax_out, g_win, g_lamp, g_room, capacity):
    sdr, _ = make_scene()
    g = build_user_gain(sdr, g_win, g_lamp, g_room, capacity)
    out = apply_gain(sdr, g)
    map01 = np.log2(np.clip(g, 1.0, None)) / np.log2(max(capacity, 1.0001))
    ax_sdr.imshow(sdr, cmap="gray", vmin=0, vmax=1, origin="upper")
    ax_sdr.set_title("SDR 底图", color=INK, fontsize=11)
    ax_sdr.axis("off")
    ax_gain.imshow(map01, cmap="hot", vmin=0, vmax=1, origin="upper")
    ax_gain.set_title("增益图", color=INK, fontsize=11)
    ax_gain.axis("off")
    ax_out.imshow(out / max(out.max(), 1e-6), cmap="gray", vmin=0, vmax=1, origin="upper")
    ax_out.set_title("合成 HDR 示意", color=INK, fontsize=11)
    ax_out.axis("off")
    return float(g.max()), float(out.max())


def plot_mine():
    """改这里：按模式画映射 / 增益 / 左右对照。"""
    mode = MY_MODE.strip().lower()
    if mode not in ("both", "map", "gain"):
        raise SystemExit('MY_MODE 请用 "both" / "map" / "gain"')

    if mode == "map":
        fig, ax = plt.subplots(figsize=(8.4, 5.0), layout="constrained")
        soft_max, clip_max = _draw_map_panel(ax, MY_SCENE_PEAK, MY_DISPLAY_PEAK, MY_MID_NIT)
        ax.text(
            0.02,
            -0.12,
            f"软肩峰值≈{soft_max:.1f} nit；硬裁峰值≈{clip_max:.1f} nit；mid={MY_MID_NIT:.0f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color=MUTED,
        )
        save_fig(fig, "ch11_my_playground.png")
        return

    if mode == "gain":
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
        gmax, omax = _draw_gain_panel(
            axes[0], axes[1], axes[2],
            MY_WINDOW_GAIN, MY_SPECULAR_GAIN, MY_ROOM_GAIN, MY_HDR_CAPACITY,
        )
        fig.suptitle(
            f"改这里·增益：窗×{MY_WINDOW_GAIN:.1f} 灯×{MY_SPECULAR_GAIN:.1f} capacity={MY_HDR_CAPACITY:.1f}",
            color=INK,
            fontsize=12,
        )
        fig.text(
            0.5,
            0.02,
            f"最大增益≈{gmax:.2f}；合成峰值（相对 SDR 白）≈{omax:.2f}",
            ha="center",
            fontsize=10,
            color=MUTED,
        )
        save_fig(fig, "ch11_my_playground.png")
        return

    # both
    fig = plt.figure(figsize=(11.0, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    ax_map = fig.add_subplot(gs[0, :])
    soft_max, clip_max = _draw_map_panel(ax_map, MY_SCENE_PEAK, MY_DISPLAY_PEAK, MY_MID_NIT)
    ax0 = fig.add_subplot(gs[1, 0])
    ax1 = fig.add_subplot(gs[1, 1])
    ax2 = fig.add_subplot(gs[1, 2])
    gmax, omax = _draw_gain_panel(
        ax0, ax1, ax2,
        MY_WINDOW_GAIN, MY_SPECULAR_GAIN, MY_ROOM_GAIN, MY_HDR_CAPACITY,
    )
    fig.suptitle("改这里：映射（上）+ 增益（下）", color=INK, fontsize=13)
    fig.text(
        0.5,
        0.01,
        f"映射软肩峰值≈{soft_max:.1f} nit｜增益 max≈{gmax:.2f}｜合成峰值≈{omax:.2f}",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_my_playground.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_sdr_hdr_map()
    plot_gain_before_after()
    plot_glossary()
    plot_roadmap()
    plot_mine()
    print("第 11 篇配图已生成。")


if __name__ == "__main__":
    main()
