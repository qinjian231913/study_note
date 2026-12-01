"""第 0 篇：窗户和外景——同一张图为什么有的糊白。

在「HDR」文件夹里运行：

    set MPLCONFIGDIR=%TEMP%\\mpl-cache
    python code/ch00_window.py

课文对照图每次按固定示意重画。顶部「改这里」只影响 ch00_my_clip.png。
本篇少公式；图是亮度轴示意，不是实测光强。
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
# 只影响 ch00_my_clip.png。课文三张图不受这里控制。
# 场景最暗到最亮的「相对亮度」（教学用任意单位，1 = 室内暗处）
MY_SCENE_DARK = 1.0
MY_SCENE_BRIGHT = 1000.0
# SDR 显示器能装下的相对范围（教学圆整：暗端 1、亮端约 100）
MY_SDR_DARK = 1.0
MY_SDR_BRIGHT = 100.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

PAPER_FACE = "#fffdf8"
PEACH = "#fde8df"
TEAL_SOFT = "#e5f3f1"
SKY = "#9ec9c6"
ROOM = "#d9d0c2"
CLIP_WHITE = "#f5f0e6"
CLIP_BLACK = "#1c1915"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def scene_ratio(dark, bright):
    dark = float(dark)
    bright = float(bright)
    if dark <= 0 or bright <= 0:
        raise SystemExit("相对亮度必须为正数。")
    if bright < dark:
        raise SystemExit("最亮应大于等于最暗。")
    return bright / dark


def draw_window_scene():
    """图 0-1：室内看窗外，亮暗差巨大的示意。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("室内看窗外：同一眼，亮暗差极大", pad=10)

    # 房间墙
    ax.add_patch(Rectangle((0.3, 0.4), 4.2, 4.2, facecolor=ROOM, edgecolor=INK, lw=1.2))
    # 窗外天空（极亮）
    ax.add_patch(Rectangle((5.0, 0.4), 4.7, 4.2, facecolor=SKY, edgecolor=INK, lw=1.2))
    # 窗框
    ax.add_patch(Rectangle((4.55, 0.35), 0.55, 4.3, facecolor="#8a7f6f", edgecolor=INK, lw=1.0))
    ax.plot([4.82, 4.82], [0.4, 4.6], color=INK, lw=1.2)
    ax.plot([4.55, 5.1], [2.5, 2.5], color=INK, lw=1.2)

    # 窗外「太阳」亮斑
    sun = plt.Circle((7.6, 3.7), 0.55, facecolor="#f4d35e", edgecolor=WAVE, lw=1.4)
    ax.add_patch(sun)
    ax.text(7.6, 3.7, "外景\n很亮", ha="center", va="center", fontsize=10, color=INK, fontweight="600")

    # 室内暗处人物剪影块
    ax.add_patch(
        FancyBboxPatch(
            (1.1, 0.9),
            1.6,
            2.4,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#4a4338",
            edgecolor=INK,
            lw=1.1,
        )
    )
    ax.text(1.9, 2.1, "室内\n偏暗", ha="center", va="center", color="#fffdf8", fontsize=10, fontweight="600")

    # 箭头标注亮度差
    ax.annotate(
        "",
        xy=(8.8, 1.0),
        xytext=(1.9, 0.7),
        arrowprops=dict(arrowstyle="<->", color=WAVE, lw=1.6),
    )
    ax.text(
        5.2,
        0.55,
        "同一场景：暗处到亮处可以差几百～上千倍",
        ha="center",
        va="center",
        color=WAVE,
        fontsize=11,
        fontweight="600",
    )

    ax.text(2.4, 4.85, "房间（暗侧）", ha="center", color=MUTED, fontsize=10)
    ax.text(7.3, 4.85, "窗外（亮侧）", ha="center", color=MUTED, fontsize=10)

    save_fig(fig, "ch00_window_scene.png")


def _range_bar(ax, y, left, width, color, label, sub):
    ax.add_patch(
        FancyBboxPatch(
            (left, y),
            width,
            0.55,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=color,
            edgecolor=INK,
            lw=1.1,
        )
    )
    ax.text(left + width / 2, y + 0.28, label, ha="center", va="center", fontsize=11, fontweight="600", color=INK)
    ax.text(left + width / 2, y - 0.22, sub, ha="center", va="top", fontsize=9, color=MUTED)


def draw_three_ranges():
    """图 0-2：场景 / 捕获 / 显示 三段动态范围对比。"""
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("三种「能装下的亮暗跨度」", pad=10)

    # 共用刻度轴（对数感示意）
    ax.plot([1.0, 11.0], [0.7, 0.7], color=MUTED, lw=1.2)
    for x, lab in ((1.0, "更暗"), (6.0, "中间"), (11.0, "更亮")):
        ax.plot([x, x], [0.55, 0.85], color=MUTED, lw=1.0)
        ax.text(x, 0.35, lab, ha="center", fontsize=9, color=MUTED)

    # 场景：很长
    _range_bar(ax, 4.1, 1.0, 10.0, PEACH, "场景动态范围", "眼睛对着真实世界：窗外到墙角，跨度最大")
    # 捕获：中等
    _range_bar(ax, 2.7, 1.8, 7.2, TEAL_SOFT, "相机 / 传感器能记下的范围", "一次曝光常装不下整段；过亮糊白、过暗死黑")
    # 显示 SDR：更短
    _range_bar(ax, 1.3, 3.2, 4.0, "#f0e6d8", "SDR 显示器能忠实重放的范围", "教学示意：白大约顶到「纸白」附近，跨度更短")

    ax.text(
        6.0,
        5.0,
        "同一段真实亮暗，经过「拍下来」再「显示出来」，能保住的跨度一层比一层短",
        ha="center",
        fontsize=10,
        color=WAVE,
        fontweight="600",
    )

    save_fig(fig, "ch00_three_ranges.png")


def soft_scene_profile(n=400):
    """从左暗到右亮的示意亮度曲线（相对单位）。"""
    x = np.linspace(0, 1, n)
    # 室内偏暗 + 窗外猛亮：用平滑阶跃
    indoor = 8 + 12 * x
    outdoor = 80 + 900 * (0.5 + 0.5 * np.tanh((x - 0.55) * 18))
    y = np.where(x < 0.48, indoor, outdoor)
    # 窗边过渡
    blend = 1 / (1 + np.exp(-(x - 0.48) * 40))
    y = indoor * (1 - blend) + outdoor * blend
    return x, y


def apply_sdr_clip(y, dark=1.0, bright=100.0):
    """把超出 SDR 窗口的部分切掉（白切 / 黑切）。"""
    return np.clip(y, dark, bright)


def draw_sdr_clip():
    """图 0-3：原场景亮度 vs SDR 白切 / 黑切。"""
    x, y = soft_scene_profile()
    sdr_lo, sdr_hi = 1.0, 100.0
    clipped = apply_sdr_clip(y, sdr_lo, sdr_hi)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)

    for ax, curve, title, color in (
        (axes[0], y, "场景相对亮度（示意）", WAVE),
        (axes[1], clipped, "塞进 SDR 窗口之后", TEAL),
    ):
        ax.fill_between(x, sdr_lo, sdr_hi, color=TEAL_SOFT, alpha=0.55, label="SDR 能装的窗口")
        ax.plot(x, curve, color=color, lw=2.2, zorder=3)
        ax.axhline(sdr_hi, color=WAVE, ls="--", lw=1.1, alpha=0.85)
        ax.axhline(sdr_lo, color=MUTED, ls="--", lw=1.1, alpha=0.85)
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(0.5, 2000)
        ax.set_title(title)
        ax.set_xlabel("从室内 → 窗外（位置）")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, which="both", color="#e6dccb", lw=0.7)
        ax.set_xticks([0.15, 0.5, 0.85])
        ax.set_xticklabels(["室内暗", "窗边", "外景亮"])

    axes[0].set_ylabel("相对亮度（对数轴）")
    axes[0].text(0.72, 700, "窗外远高于\nSDR 天花板", ha="center", fontsize=9, color=WAVE)
    axes[1].text(0.72, 130, "白切：糊成一片白", ha="center", fontsize=9, color=WAVE, fontweight="600")
    axes[1].text(0.18, 1.4, "黑切风险区", ha="center", fontsize=9, color=MUTED)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)

    fig.suptitle("SDR 白切 / 黑切：装不下的亮和暗被「切平」", y=1.02, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch00_sdr_clip.png")


def draw_my_clip():
    """练习图：用「改这里」的场景与 SDR 窗口画裁切示意。"""
    dark = float(MY_SCENE_DARK)
    bright = float(MY_SCENE_BRIGHT)
    sdr_lo = float(MY_SDR_DARK)
    sdr_hi = float(MY_SDR_BRIGHT)
    ratio = scene_ratio(dark, bright)
    sdr_ratio = scene_ratio(sdr_lo, sdr_hi)

    x = np.linspace(0, 1, 400)
    # 对数插值：左端 dark，右端 bright
    log_y = np.log(dark) + (np.log(bright) - np.log(dark)) * x
    y = np.exp(log_y)
    clipped = apply_sdr_clip(y, sdr_lo, sdr_hi)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.fill_between(x, sdr_lo, sdr_hi, color=TEAL_SOFT, alpha=0.55, label="你的 SDR 窗口")
    ax.plot(x, y, color=WAVE, lw=2.2, label="场景（改这里）")
    ax.plot(x, clipped, color=TEAL, lw=2.0, ls="--", label="裁切后")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ymin = min(dark, sdr_lo) * 0.5
    ymax = max(bright, sdr_hi) * 2.0
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("位置：暗 → 亮")
    ax.set_ylabel("相对亮度（对数）")
    ax.set_title(
        f"我的练习：场景约 {ratio:.0f}:1，SDR 约 {sdr_ratio:.0f}:1",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="both", color="#e6dccb", lw=0.7)
    ax.legend(loc="upper left", frameon=False)

    white_clip = float(np.mean(y > sdr_hi) * 100)
    black_clip = float(np.mean(y < sdr_lo) * 100)
    ax.text(
        0.98,
        0.04,
        f"高于 SDR 白：约 {white_clip:.0f}% 位置　低于 SDR 黑：约 {black_clip:.0f}% 位置",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    fig.tight_layout()
    save_fig(fig, "ch00_my_clip.png")


def self_check():
    needed = [
        "ch00_window_scene.png",
        "ch00_three_ranges.png",
        "ch00_sdr_clip.png",
        "ch00_my_clip.png",
    ]
    for name in needed:
        path = FIG / name
        assert path.is_file(), f"缺少图：{path}"
        assert path.stat().st_size > 1000, f"图太小，可能没画好：{path}"

    # 教学约定：示例场景跨度应远大于 SDR 约 100:1
    demo_ratio = scene_ratio(1.0, 1000.0)
    sdr_ratio = scene_ratio(1.0, 100.0)
    assert demo_ratio > sdr_ratio, "示例场景跨度应大于 SDR 窗口"
    assert sdr_ratio == 100.0, "教学用 SDR 示意应为 100:1"

    x, y = soft_scene_profile()
    clipped = apply_sdr_clip(y, 1.0, 100.0)
    assert np.all(clipped <= 100.0 + 1e-9)
    assert np.all(clipped >= 1.0 - 1e-9)
    assert np.any(y > 100.0), "示意曲线应有一段超过 SDR 白，才能演示白切"

    my_ratio = scene_ratio(MY_SCENE_DARK, MY_SCENE_BRIGHT)
    assert my_ratio >= 1.0
    print("自检通过")


def main():
    use_style()
    draw_window_scene()
    draw_three_ranges()
    draw_sdr_clip()
    draw_my_clip()
    self_check()


if __name__ == "__main__":
    main()
