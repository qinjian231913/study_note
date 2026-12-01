"""第 5 篇：HDR10 / HDR10+ / 杜比视界 · 元数据差在哪。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch05_hdr10_meta.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch05_hdr10_meta.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch05_my_meta.png；课文对照图按固定参数重画。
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
# 只影响 ch05_my_meta.png。
# 整片静态 MaxCLL（nit）：片源「最亮像素」大概到哪。
MY_MAX_CLL = 1200.0
# 整片静态 MaxFALL（nit）：最亮那一帧的「整帧平均亮度」。
MY_MAX_FALL = 280.0
# 本机屏峰值（nit）：播放器色调映射的盒子高度。
MY_DISPLAY_PEAK = 400.0
# 某一镜头自己的「镜头峰值」（模拟动态元数据）。越大 → 这一镜压得更狠。
MY_SCENE_PEAK = 900.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def soft_map(L, display_peak, content_peak, mid=120.0):
    """教学用：按「内容峰值」决定肩弯，把场景压进屏峰。

    content_peak 越大（相对屏峰），高光肩弯得越早——模拟「MaxCLL 很高时
    播放器不敢直通」。不是工业管线公式，只为画图。
    """
    L = np.asarray(L, dtype=float)
    peak = float(display_peak)
    cpeak = max(float(content_peak), 1.0)
    mid = max(float(mid), 1e-6)
    target_white = min(100.0, peak * 0.9)
    headroom = max(peak - target_white, 1e-6)
    # 内容比屏亮得越多，肩锚点越大 → 弯得更早
    ratio = max(cpeak / max(peak, 1e-6), 1.0)
    mid_eff = mid * (0.55 + 0.45 * min(ratio, 4.0))
    white = 100.0
    base = (L / white) * target_white
    excess = np.maximum(L - white, 0.0)
    shoulder = headroom * (excess / (excess + mid_eff))
    out = np.where(L <= white, base, target_white + shoulder)
    return np.clip(out, 0.0, peak)


def scene_timeline(n_frames=8):
    """假片：每镜一个「帧峰值」和「帧平均亮度」（nit）。"""
    peaks = np.array([180, 420, 950, 1100, 260, 700, 1600, 320], dtype=float)
    falls = np.array([40, 90, 220, 310, 55, 160, 380, 70], dtype=float)
    if n_frames != len(peaks):
        x = np.linspace(0, 1, len(peaks))
        xi = np.linspace(0, 1, n_frames)
        peaks = np.interp(xi, x, peaks)
        falls = np.interp(xi, x, falls)
    return peaks, falls


def fig_sticky_note():
    """图 5-1：整部片子贴一张纸条 = 静态元数据。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # 电影胶卷条
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 2.4),
            6.2,
            2.4,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor=PAPER,
            edgecolor=INK,
            linewidth=1.6,
        )
    )
    for i, lab in enumerate(["暗室", "窗边", "烟花", "夜车"]):
        x0 = 0.8 + i * 1.5
        ax.add_patch(
            Rectangle((x0, 2.7), 1.25, 1.8, facecolor=SOFT if i % 2 else TEAL_SOFT, edgecolor=MUTED, lw=1)
        )
        ax.text(x0 + 0.62, 3.55, lab, ha="center", va="center", fontsize=11, color=INK)

    # 静态纸条
    ax.add_patch(
        FancyBboxPatch(
            (7.0, 2.6),
            2.5,
            2.2,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            linewidth=2.0,
        )
    )
    ax.text(
        8.25,
        3.7,
        "整片一张纸条\nMaxCLL = 1000\nMaxFALL = 200\n（静态）",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.annotate(
        "",
        xy=(7.0, 3.7),
        xytext=(6.75, 3.7),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.8),
    )

    ax.text(
        5.0,
        1.1,
        "HDR10：整部片子共用同一组数字。烟花那一镜再炸，纸条上的 MaxCLL 也不改。\n"
        "播放器只能按「整片最狠」来压——安静暗室也可能被压得发闷。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.4", fc=TEAL_SOFT, ec="none"),
    )
    ax.set_title("静态元数据 = 整部片贴一张「有多亮」纸条", color=INK, fontsize=13, pad=8)
    save_fig(fig, "ch05_sticky_note.png")


def fig_maxcll_maxfall():
    """图 5-2：MaxCLL vs MaxFALL 白话。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))

    # 左：假帧，一个亮点 = MaxCLL 直觉
    ax = axes[0]
    h, w = 80, 120
    yy, xx = np.mgrid[0:h, 0:w]
    frame = 40 + 25 * np.sin(xx / 18.0) * np.cos(yy / 22.0)
    frame = np.clip(frame, 10, 90)
    # 一盏灯：局部极亮
    lamp = 1100 * np.exp(-(((xx - 88) / 7.0) ** 2 + ((yy - 28) / 7.0) ** 2))
    frame = frame + lamp
    im = ax.imshow(frame, cmap="magma", origin="upper", vmin=0, vmax=1200)
    ax.plot(88, 28, "o", ms=10, mfc="none", mec=WAVE, mew=2)
    ax.annotate(
        "最亮像素\n≈ MaxCLL",
        xy=(88, 28),
        xytext=(35, 55),
        fontsize=10,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", fc=SOFT, ec="none"),
    )
    ax.set_title("MaxCLL：整片里「最亮那一颗像素」", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(WAVE)
        spine.set_linewidth(1.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("nit（示意）", fontsize=9)

    # 右：帧平均 = FALL
    ax = axes[1]
    peaks, falls = scene_timeline()
    frames = np.arange(1, len(peaks) + 1)
    ax.bar(frames - 0.18, peaks, width=0.36, color=WAVE, alpha=0.85, label="该帧峰值")
    ax.bar(frames + 0.18, falls, width=0.36, color=TEAL, alpha=0.85, label="该帧平均")
    ax.axhline(falls.max(), color=GOLD, ls="--", lw=1.6)
    ax.text(
        0.55,
        falls.max() + 40,
        f"MaxFALL ≈ {falls.max():.0f} nit\n（各帧平均里的最大值）",
        color=GOLD,
        fontsize=10,
        va="bottom",
    )
    ax.set_xlabel("镜头 / 帧序号（假片）")
    ax.set_ylabel("亮度（nit）")
    ax.set_title("MaxFALL：最「晃眼」那一帧的整帧平均", fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.set_ylim(0, peaks.max() * 1.25)

    fig.suptitle("两张纸条数字：一个管「尖峰」，一个管「整帧有多晃」", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch05_maxcll_maxfall.png")


def fig_static_vs_dynamic():
    """图 5-3：时间轴上静态一条线 vs 动态跟镜头走。"""
    peaks, _falls = scene_timeline()
    frames = np.arange(1, len(peaks) + 1)
    static_cll = float(peaks.max())

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True)

    ax = axes[0]
    ax.plot(frames, peaks, "o-", color=WAVE, lw=2.0, ms=7, label="每镜真实峰值")
    ax.axhline(static_cll, color=GOLD, ls="--", lw=2.0, label=f"HDR10 静态 MaxCLL = {static_cll:.0f}")
    ax.fill_between(frames, peaks, static_cll, where=peaks < static_cll, color=SOFT, alpha=0.7, interpolate=True)
    ax.set_ylabel("nit")
    ax.set_title("静态：整片钉在「全片最亮」——暗室镜也被这根天花板吓到")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.text(
        0.98,
        0.08,
        "阴影区 = 纸条写得比这一镜实际高\n播放器可能压过了",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )

    ax = axes[1]
    ax.plot(frames, peaks, "o-", color=WAVE, lw=2.0, ms=7, label="每镜真实峰值")
    ax.plot(frames, peaks, "s--", color=TEAL, lw=1.8, ms=6, label="HDR10+ / 杜比：动态纸条跟镜头走")
    for f, p in zip(frames, peaks):
        ax.annotate(
            f"{p:.0f}",
            (f, p),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=TEAL,
        )
    ax.set_xlabel("镜头序号")
    ax.set_ylabel("nit")
    ax.set_title("动态：每镜（或每帧）换一张纸条——暗室轻压，烟花才狠压")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    fig.suptitle("静态 vs 动态元数据（同一条假片时间轴）", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch05_static_vs_dynamic.png")


def fig_player_pipeline():
    """图 5-4：元数据 + 屏峰 → 色调映射。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.3, 3.0, 2.8, 2.2, WAVE, "片源元数据\nMaxCLL / MaxFALL\n（静或动）"),
        (4.0, 3.0, 2.8, 2.2, TEAL, "本机屏峰\n「我能亮到哪」"),
        (7.7, 3.0, 3.5, 2.2, GOLD, "色调映射\n决定压多重\n高光肩怎么弯"),
    ]
    for x, y, w, h, color, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    ax.annotate("", xy=(3.9, 4.1), xytext=(3.2, 4.1), arrowprops=dict(arrowstyle="->", color=INK, lw=1.7))
    ax.annotate("", xy=(7.6, 4.1), xytext=(6.9, 4.1), arrowprops=dict(arrowstyle="->", color=INK, lw=1.7))

    ax.text(
        6.0,
        1.4,
        "MaxCLL 远高于屏峰 → 播放器知道必须狠压，否则糊白。\n"
        "MaxCLL 接近或低于屏峰 → 可以少压，高光更接近「直通」。\n"
        "动态元数据让「这一镜」的判断更准，不必永远按全片最狠那一帧来。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.45", fc=TEAL_SOFT, ec="none"),
    )
    ax.set_title("播放器怎么用这些数字", color=INK, fontsize=13, pad=8)
    save_fig(fig, "ch05_player_pipeline.png")


def fig_family_compare():
    """图 5-5：HDR10 / HDR10+ / 杜比视界 对照（只到动态元数据白话）。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    headers = ["", "HDR10", "HDR10+", "杜比视界*"]
    rows = [
        ("传递曲线", "PQ", "PQ", "PQ（常见）"),
        ("元数据", "静态", "动态", "动态"),
        ("纸条怎么贴", "整片一张", "按镜/按帧", "按镜/按帧"),
        ("本篇边界", "开源友好", "开放动态", "不讲私有码流"),
    ]
    col_x = [0.3, 2.5, 5.0, 7.5]
    col_w = [2.0, 2.3, 2.3, 2.3]

    for i, h in enumerate(headers):
        if not h:
            continue
        color = [WAVE, TEAL, GOLD][i - 1]
        ax.add_patch(
            FancyBboxPatch(
                (col_x[i], 5.5),
                col_w[i],
                0.9,
                boxstyle="round,pad=0.04,rounding_size=0.1",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        ax.text(col_x[i] + col_w[i] / 2, 5.95, h, ha="center", va="center", fontsize=12, color=color, fontweight="600")

    for r, row in enumerate(rows):
        y = 4.4 - r * 1.0
        ax.text(col_x[0] + 0.9, y + 0.35, row[0], ha="center", va="center", fontsize=11, color=MUTED)
        for c in range(1, 4):
            bg = TEAL_SOFT if c == 2 else (SOFT if c == 1 else GOLD_SOFT)
            ax.add_patch(
                FancyBboxPatch(
                    (col_x[c], y),
                    col_w[c],
                    0.7,
                    boxstyle="round,pad=0.03,rounding_size=0.08",
                    facecolor=bg,
                    edgecolor="#e6dccb",
                    linewidth=1.0,
                )
            )
            ax.text(col_x[c] + col_w[c] / 2, y + 0.35, row[c], ha="center", va="center", fontsize=11, color=INK)

    ax.text(
        5.0,
        0.35,
        "* 杜比视界还有增强层等私有细节，本篇只记「也是动态元数据一路」——不展开码流。\n"
        "亮度轴讲到这；色域三角（Rec.2020 / Rec.2100）请到「色域」专题接力。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    ax.set_title("同一家族，差在「纸条会不会跟着镜头换」", color=INK, fontsize=13, pad=6)
    save_fig(fig, "ch05_family_compare.png")


def fig_map_effect():
    """图 5-6：同一剖面，用静态 MaxCLL vs 本镜峰值去映射。"""
    x = np.linspace(0, 1, 400)
    # 暗室镜：峰值其实不高
    scene = 25 + 45 * np.sin(2 * np.pi * 2 * x) ** 2 + 80 * np.exp(-((x - 0.7) ** 2) / (2 * 0.04**2))
    display = 400.0
    static_cll = 1600.0
    scene_cll = float(scene.max())

    y_static = soft_map(scene, display, static_cll)
    y_dyn = soft_map(scene, display, scene_cll)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})

    ax = axes[0]
    ax.plot(x, scene, color=MUTED, lw=1.6, label=f"场景（峰≈{scene.max():.0f}）")
    ax.plot(x, y_static, color=WAVE, lw=2.2, label=f"按静态 MaxCLL={static_cll:.0f} 映射")
    ax.plot(x, y_dyn, color=TEAL, lw=2.2, label=f"按本镜峰值≈{scene_cll:.0f} 映射")
    ax.axhline(display, color=GOLD, ls="--", lw=1.3, label=f"屏峰 {display:.0f}")
    ax.set_ylabel("nit")
    ax.set_title("暗室镜头：静态纸条太「吓人」时，画面更容易被压闷")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    s_strip = np.tile(y_static / display, (30, 1))
    d_strip = np.tile(y_dyn / display, (30, 1))
    ax.imshow(s_strip, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, 1, 0.55, 1.0])
    ax.imshow(d_strip, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, 1, 0.05, 0.50])
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1)
    ax.set_yticks([0.275, 0.775])
    ax.set_yticklabels(["动态纸条", "静态纸条"])
    ax.set_xlabel("画面从左到右")
    ax.set_title("映射后外观条带（同一屏峰，纸条不同 → 观感不同）")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "ch05_map_effect.png")


def fig_mine():
    """用户「改这里」输出。"""
    x = np.linspace(0, 1, 360)
    # 用 MY_SCENE_PEAK 缩放一条带高光的剖面
    base = 30 + 50 * np.sin(2 * np.pi * 2.5 * x) ** 2
    highlight = np.exp(-((x - 0.72) ** 2) / (2 * 0.035**2))
    scene = base + (MY_SCENE_PEAK - base.max()) * highlight
    scene = np.clip(scene, 1.0, None)

    y_static = soft_map(scene, MY_DISPLAY_PEAK, MY_MAX_CLL)
    y_scene = soft_map(scene, MY_DISPLAY_PEAK, MY_SCENE_PEAK)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})

    ax = axes[0]
    ax.plot(x, scene, color=MUTED, lw=1.6, label=f"场景（峰≈{scene.max():.0f}）")
    ax.plot(
        x,
        y_static,
        color=WAVE,
        lw=2.2,
        label=f"静态 MaxCLL={MY_MAX_CLL:.0f} → 屏 {MY_DISPLAY_PEAK:.0f}",
    )
    ax.plot(
        x,
        y_scene,
        color=TEAL,
        lw=2.0,
        label=f"本镜峰值={MY_SCENE_PEAK:.0f}（动态示意）",
    )
    ax.axhline(MY_DISPLAY_PEAK, color=GOLD, ls="--", lw=1.3)
    ax.axhline(MY_MAX_FALL, color=GOLD, ls=":", lw=1.2, label=f"MaxFALL={MY_MAX_FALL:.0f}（参考）")
    ax.set_ylabel("nit")
    ax.set_title("你的配方：静态纸条 vs 本镜纸条")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    ax.bar([0, 1, 2], [MY_MAX_CLL, MY_SCENE_PEAK, MY_DISPLAY_PEAK], color=[WAVE, TEAL, GOLD], width=0.55)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["静态 MaxCLL", "本镜峰值", "屏峰值"])
    ax.set_ylabel("nit")
    ax.set_title("三把尺子并排：谁最高，映射就更「胆小」")
    # MaxFALL 注记
    ax.axhline(MY_MAX_FALL, color=MUTED, ls="--", lw=1.2)
    ax.text(2.35, MY_MAX_FALL, "MaxFALL", color=MUTED, fontsize=9, va="bottom")
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch05_my_meta.png")


def self_check():
    """固定抽检：映射封顶、静态更狠压、时间轴统计。"""
    L = np.array([0.0, 50.0, 100.0, 400.0, 1000.0, 4000.0])
    y = soft_map(L, 400.0, 1200.0)
    assert np.all(np.diff(y) >= -1e-9), "映射应大致单调不减"
    assert y[-1] <= 400.0 + 1e-6, "不得超过屏峰"

    y_hi = soft_map(L, 400.0, 2000.0)  # 纸条吓人
    y_lo = soft_map(L, 400.0, 500.0)  # 纸条温和
    # 高光处：吓人纸条应压得更低（或相等）
    assert y_hi[4] <= y_lo[4] + 1e-6, "更高 MaxCLL 应让高光肩更早弯、输出不更高"

    peaks, falls = scene_timeline()
    max_cll = float(peaks.max())
    max_fall = float(falls.max())
    assert max_cll >= max_fall, "MaxCLL 应 ≥ MaxFALL（尖峰 ≥ 整帧平均的最大）"
    assert max_fall > 0 and max_cll > 0

    # 「改这里」参数合理性（警告但不强制）
    assert MY_MAX_CLL >= MY_MAX_FALL, "教学约定：MaxCLL 不应小于 MaxFALL"
    y_my = soft_map(np.array([MY_SCENE_PEAK]), MY_DISPLAY_PEAK, MY_MAX_CLL)[0]
    assert y_my <= MY_DISPLAY_PEAK + 1e-6

    print("自检通过")


def main():
    use_style()
    fig_sticky_note()
    fig_maxcll_maxfall()
    fig_static_vs_dynamic()
    fig_player_pipeline()
    fig_family_compare()
    fig_map_effect()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
