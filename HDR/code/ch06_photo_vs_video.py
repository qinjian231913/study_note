"""第 6 篇：照片 HDR ≠ 视频 HDR10。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch06_photo_vs_video.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch06_photo_vs_video.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch06_my_photo_vs_video.png；课文对照图按固定参数重画。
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
# 只影响 ch06_my_photo_vs_video.png。
# 场景亮暗比（倍）：越大 → 「多曝」越有必要。
MY_SCENE_RATIO = 4000.0
# 增益图强度 0~1：越大 → 高光被抬得越狠（示意）。
MY_GAIN_STRENGTH = 0.75
# 是否模拟「老软件只看底图」（True = 看不到增益）。
MY_LEGACY_VIEWER = False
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


def rounded(ax, xy, w, h, fc, ec=None, lw=1.2, radius=0.12, z=2):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec or INK,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(box)
    return box


def arrow(ax, start, end, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            color=color,
            lw=1.4,
            zorder=3,
        )
    )


def fig_name_confusion():
    """图 6-1：同一个「HDR」标签，三种完全不同的东西。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    rounded(ax, (3.6, 5.0), 4.8, 0.9, SOFT, WAVE, 1.6, 0.15)
    ax.text(6.0, 5.45, "手机 / 电视上都写着「HDR」", ha="center", va="center",
            fontsize=12, color=INK, fontweight="bold")

    items = [
        (0.4, 2.6, WAVE, "路 A\n多曝合成", "拍照时连拍几张\n再融成一张好看的\n（多数手机默认）"),
        (4.2, 2.6, TEAL, "路 B\n显示端 HDR", "片源是 PQ/HLG\n+ 元数据\n电视按 HDR10 播"),
        (8.0, 2.6, GOLD, "路 C\n文件增益图", "JPEG 里多一张图\n告诉软件哪里更亮\n= Ultra HDR 思路"),
    ]
    for x, y, color, title, body in items:
        rounded(ax, (x, y), 3.4, 2.0, PAPER, color, 1.8, 0.12)
        ax.text(x + 1.7, y + 1.55, title, ha="center", va="center",
                fontsize=11, color=color, fontweight="bold")
        ax.text(x + 1.7, y + 0.7, body, ha="center", va="center",
                fontsize=9, color=MUTED, linespacing=1.35)

    arrow(ax, (5.2, 5.0), (2.1, 4.65), WAVE)
    arrow(ax, (6.0, 5.0), (5.9, 4.65), TEAL)
    arrow(ax, (6.8, 5.0), (9.7, 4.65), GOLD)

    ax.text(
        6.0,
        0.55,
        "本篇目标：把三条路拆开。Ultra HDR 走路 C，不是 HDR10（路 B）。",
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
    )
    ax.set_title("图 6-1　一个词，三条路", loc="left", fontsize=12, color=INK, pad=8)
    save_fig(fig, "ch06_name_confusion.png")


def fig_three_roads():
    """图 6-2：三条路在「何时发生」时间轴上的位置。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    stages = [
        (0.5, "拍摄\n多曝"),
        (3.0, "编码\n写文件"),
        (5.5, "传输\n/分享"),
        (8.0, "显示\n播放"),
    ]
    for x, label in stages:
        rounded(ax, (x, 4.3), 1.6, 0.85, TEAL_SOFT, TEAL, 1.2, 0.1)
        ax.text(x + 0.8, 4.72, label, ha="center", va="center", fontsize=9, color=TEAL)

    # Road A
    rounded(ax, (0.35, 2.85), 2.1, 0.95, SOFT, WAVE, 1.4, 0.1)
    ax.text(1.4, 3.32, "路 A 主战场", ha="center", va="center", fontsize=9, color=WAVE, fontweight="bold")
    ax.text(1.4, 2.2, "多曝 → 融成一张\nSDR 好看图", ha="center", fontsize=8.5, color=MUTED)

    # Road C
    rounded(ax, (2.7, 2.85), 2.3, 0.95, GOLD_SOFT, GOLD, 1.4, 0.1)
    ax.text(3.85, 3.32, "路 C 写进文件", ha="center", va="center", fontsize=9, color=GOLD, fontweight="bold")
    ax.text(3.85, 2.2, "底图 + 增益图\n= Ultra HDR", ha="center", fontsize=8.5, color=MUTED)

    # Road B
    rounded(ax, (7.55, 2.85), 2.1, 0.95, TEAL_SOFT, TEAL, 1.4, 0.1)
    ax.text(8.6, 3.32, "路 B 显示端", ha="center", va="center", fontsize=9, color=TEAL, fontweight="bold")
    ax.text(8.6, 2.2, "HDR10 / PQ\n屏峰 + 元数据", ha="center", fontsize=8.5, color=MUTED)

    # connectors
    ax.annotate(
        "",
        xy=(8.4, 2.85),
        xytext=(4.0, 2.85),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )
    ax.text(6.1, 1.55, "视频 HDR 片源一路带着亮度编码走", ha="center", fontsize=8.5, color=MUTED)

    ax.text(
        5.0,
        0.55,
        "别混：手机相册里的「HDR」常常只是路 A；电视菜单里的 HDR10 是路 B。",
        ha="center",
        fontsize=9.5,
        color=INK,
    )
    ax.set_title("图 6-2　三条路发生在管线的不同位置", loc="left", fontsize=12, color=INK, pad=6)
    save_fig(fig, "ch06_three_roads.png")


def fig_bracket():
    """图 6-3：多曝合成示意。"""
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})

    x = np.linspace(0, 1, 200)
    # fake window scene luminance profile
    scene = 20 + 4800 * np.exp(-((x - 0.55) ** 2) / (2 * 0.08**2)) + 40 * np.sin(6 * np.pi * x) ** 2

    exposures = [
        ("欠曝保高光", 0.25, WAVE),
        ("正常脸", 1.0, TEAL),
        ("过曝保阴影", 4.0, GOLD),
    ]
    for ax, (title, gain, color) in zip(axes[:3], exposures):
        captured = np.clip(scene * gain / 100.0, 0, 1)  # to 0-1 SDR box
        strip = np.tile(captured, (40, 1))
        ax.imshow(strip, aspect="auto", cmap="gray", vmin=0, vmax=1, extent=[0, 1, 0, 1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10, color=color)
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.6)

    # merge result: midtones from normal, highlights from under, shadows from over
    under = np.clip(scene * 0.25 / 100.0, 0, 1)
    mid = np.clip(scene * 1.0 / 100.0, 0, 1)
    over = np.clip(scene * 4.0 / 100.0, 0, 1)
    # soft blend by scene brightness
    w_hi = np.clip((scene - 200) / 2000, 0, 1)
    w_lo = np.clip((80 - scene) / 80, 0, 1)
    merged = (1 - w_hi - w_lo) * mid + w_hi * under + w_lo * over
    merged = np.clip(merged, 0, 1)

    ax = axes[3]
    strip = np.tile(merged, (40, 1))
    ax.imshow(strip, aspect="auto", cmap="magma", vmin=0, vmax=1, extent=[0, 1, 0, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("融成一张「好看」", fontsize=10, color=INK, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.6)

    fig.suptitle("多曝：把装不下的场景，先压进一张 SDR 图里", fontsize=12, color=INK, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch06_bracket.png")


def fig_display_hdr():
    """图 6-4：显示端 HDR（视频 HDR10）管线一笔。"""
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    boxes = [
        (0.3, 2.0, 2.4, 1.6, WAVE, "片源\nPQ / HLG\n像素 + 元数据"),
        (3.5, 2.0, 2.4, 1.6, TEAL, "播放器\n读纸条\n色调映射"),
        (6.7, 2.0, 2.4, 1.6, GOLD, "HDR 屏\n几百~上千 nit\n高光能跳出来"),
        (9.6, 2.0, 2.1, 1.6, MUTED, "SDR 屏\n约 100 nit 白\n只能看映射后"),
    ]
    for x, y, w, h, color, text in boxes:
        rounded(ax, (x, y), w, h, PAPER, color, 1.6, 0.12)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=9.5, color=color, linespacing=1.35)

    arrow(ax, (2.7, 2.8), (3.5, 2.8), MUTED)
    arrow(ax, (5.9, 2.8), (6.7, 2.8), MUTED)
    arrow(ax, (9.1, 2.55), (9.6, 2.55), MUTED)

    ax.text(
        6.0,
        0.7,
        "这是第 3–5 篇的世界：HDR10 / HDR10+ / 杜比。和手机「HDR 拍照」不是一条管线。",
        ha="center",
        fontsize=10,
        color=INK,
    )
    ax.set_title("图 6-4　路 B：显示端 HDR（视频）", loc="left", fontsize=12, color=INK, pad=6)
    save_fig(fig, "ch06_display_hdr.png")


def fig_gainmap_intro():
    """图 6-5：增益图两层叠合示意。"""
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.6))

    h, w = 80, 160
    yy, xx = np.mgrid[0:h, 0:w]
    # base SDR: face darkish, window blown
    base = 0.35 + 0.15 * np.sin(xx / 18) * np.cos(yy / 22)
    window = np.exp(-(((xx - 110) / 28) ** 2 + ((yy - 40) / 22) ** 2))
    base = np.clip(base + 0.55 * window, 0, 1)

    # gain map: high where window is
    gain = 0.15 + 0.85 * window
    # recovered: base * (1 + strength * gain) then clip for display strip
    strength = 1.2
    recovered = np.clip(base * (1.0 + strength * gain), 0, 1.8)
    recovered_show = recovered / recovered.max()

    panels = [
        (axes[0], base, "底图（SDR JPEG）\n老软件只看见这一层", "gray", WAVE),
        (axes[1], gain, "增益图\n「哪里该更亮」", "YlOrRd", GOLD),
        (axes[2], recovered_show, "新软件合成\n高光恢复（示意）", "magma", TEAL),
    ]
    for ax, data, title, cmap, edge in panels:
        ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10, color=edge, linespacing=1.25)
        for spine in ax.spines.values():
            spine.set_edgecolor(edge)
            spine.set_linewidth(1.8)

    fig.suptitle("路 C：Ultra HDR / UHDR = 底图 + 增益图", fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    save_fig(fig, "ch06_gainmap_intro.png")


def fig_not_hdr10():
    """图 6-6：Ultra HDR ≠ HDR10 对照。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # headers
    rounded(ax, (0.4, 6.1), 4.4, 0.85, SOFT, WAVE, 1.6, 0.12)
    ax.text(2.6, 6.52, "Ultra HDR（照片）", ha="center", va="center",
            fontsize=12, color=WAVE, fontweight="bold")
    rounded(ax, (5.2, 6.1), 4.4, 0.85, TEAL_SOFT, TEAL, 1.6, 0.12)
    ax.text(7.4, 6.52, "HDR10（视频）", ha="center", va="center",
            fontsize=12, color=TEAL, fontweight="bold")

    rows = [
        ("载体", "静图 JPEG/HEIC + 增益图", "视频码流 + 静态元数据"),
        ("亮度尺子", "相对：增益倍数抬高光", "绝对：PQ 钉到 nit"),
        ("老设备", "仍能看底图（兼容）", "无 HDR 管线则需映射/降级"),
        ("典型场景", "手机相册、社交分享", "电视、流媒体、蓝光"),
        ("本专题位置", "第 6–8 篇", "第 3–5 篇"),
    ]
    y = 5.2
    for label, left, right in rows:
        ax.text(0.15, y + 0.25, label, ha="left", va="center", fontsize=9, color=MUTED, fontweight="bold")
        rounded(ax, (1.3, y), 3.5, 0.7, PAPER, WAVE, 1.0, 0.08)
        ax.text(3.05, y + 0.35, left, ha="center", va="center", fontsize=9, color=INK)
        rounded(ax, (5.2, y), 4.4, 0.7, PAPER, TEAL, 1.0, 0.08)
        ax.text(7.4, y + 0.35, right, ha="center", va="center", fontsize=9, color=INK)
        y -= 0.95

    ax.text(
        5.0,
        0.35,
        "口诀：照片 Ultra HDR ≠ 视频 HDR10。名字都带 HDR，管线完全分开。",
        ha="center",
        fontsize=10.5,
        color=INK,
        fontweight="bold",
    )
    ax.set_title("图 6-6　对照表：别把两条产品线焊在一起", loc="left", fontsize=12, color=INK, pad=4)
    save_fig(fig, "ch06_not_hdr10.png")


def soft_gain(base, gain_map, strength):
    """教学公式：HDR ≈ SDR × (1 + k · G)。"""
    return base * (1.0 + float(strength) * gain_map)


def fig_mine():
    """用户「改这里」输出。"""
    x = np.linspace(0, 1, 320)
    # scene: room + bright window
    room = 40 + 25 * np.sin(2 * np.pi * 1.5 * x) ** 2
    window = MY_SCENE_RATIO * 0.25 * np.exp(-((x - 0.68) ** 2) / (2 * 0.04**2))
    scene = room + window

    # SDR base: clip to ~100 nit paper white box then normalize for plot
    sdr = np.clip(scene, 0, 100.0)
    # gain map proportional to how much was clipped
    clipped = np.maximum(scene - 100.0, 0.0)
    gain = clipped / (clipped.max() + 1e-9)

    strength = 0.0 if MY_LEGACY_VIEWER else MY_GAIN_STRENGTH
    # recovered as relative brightness (teaching units)
    recovered = soft_gain(sdr / 100.0, gain, strength * 3.0) * 100.0
    if MY_LEGACY_VIEWER:
        recovered = sdr.copy()

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})

    ax = axes[0]
    ax.plot(x, scene, color=MUTED, lw=1.5, label=f"场景（亮暗比≈{MY_SCENE_RATIO:.0f}×）")
    ax.plot(x, sdr, color=WAVE, lw=2.0, label="底图 SDR（高光被切）")
    ax.plot(x, recovered, color=TEAL, lw=2.2, label=("老软件：只见底图" if MY_LEGACY_VIEWER else f"增益合成 k={MY_GAIN_STRENGTH:.2f}"))
    ax.axhline(100, color=GOLD, ls="--", lw=1.2, label="教学纸白 ≈100 nit")
    ax.set_ylabel("相对亮度（示意）")
    ax.set_title("你的配方：场景 → SDR 底图 →（可选）增益恢复")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    ax.fill_between(x, 0, gain, color=GOLD, alpha=0.35, label="增益图 G(x)")
    ax.plot(x, gain, color=GOLD, lw=2.0)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("画面从左到右（室内 → 窗外）")
    ax.set_ylabel("增益 0~1")
    ax.set_title("增益图：越接近 1，合成时高光抬得越多")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch06_my_photo_vs_video.png")


def self_check():
    """固定抽检：增益公式、对照关系、改这里范围。"""
    base = np.array([0.2, 0.5, 0.8, 1.0])
    g = np.array([0.0, 0.5, 1.0, 1.0])
    out = soft_gain(base, g, 1.0)
    expected = base * (1.0 + g)
    assert np.allclose(out, expected), "增益公式 HDR = SDR × (1 + kG) 应对齐"
    assert out[0] == base[0], "增益为 0 处应保持底图"
    assert out[-1] > base[-1], "增益为 1 处应抬高"

    # 老软件：强度 0 → 等于底图
    legacy = soft_gain(base, g, 0.0)
    assert np.allclose(legacy, base)

    assert 1.0 < MY_SCENE_RATIO < 1e6, "场景亮暗比应在合理示意范围"
    assert 0.0 <= MY_GAIN_STRENGTH <= 1.0, "增益强度应在 0~1"
    assert isinstance(MY_LEGACY_VIEWER, bool)

    print("自检通过")


def main():
    use_style()
    fig_name_confusion()
    fig_three_roads()
    fig_bracket()
    fig_display_hdr()
    fig_gainmap_intro()
    fig_not_hdr10()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
