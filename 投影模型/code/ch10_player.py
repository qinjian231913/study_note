"""第 10 篇：播放器旋钮对照表。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch10_player.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch10_my_stereo.png；课文对照图按固定参数重画。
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
# 只影响 ch10_my_stereo.png。课文里的三根柱、五个旋钮不看这个值。
# 可选：单目 / 左右 / 上下
MY_STEREO = "左右"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

SRC_W = 7680
SRC_H = 3840
COVER_H = 360.0
COVER_V = 180.0
SCREEN_W = 1920
HALF_W = SCREEN_W / 2.0  # 960
EYE_CAP = int(SCREEN_W * 1.3)  # 2496；不要建议 2560
SCREEN_CENTER_PPD = HALF_W * np.pi / 180.0  # 960×π/180


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def judge_ratio(ratio):
    """横向像素/度 ÷ 屏幕中心像素/度。

    小于 1：放大。1 到 1.3（含两端）：对齐。大于 1.3：缩小浪费。
    """
    if ratio < 1.0:
        return "放大"
    if ratio <= 1.3 + 1e-9:
        return "对齐"
    return "缩小浪费"


def suggest_eye_buffer(_ratio):
    """建议眼缓冲宽度。始终 1920，上限 2496，绝不推荐 2560。"""
    return SCREEN_W


def verdict_color(kind):
    if kind == "对齐":
        return TEAL
    return WAVE


def stereo_pack(mode):
    """文件 7680×3840、等距柱状、360°×180°。mode: 单目 / 左右 / 上下。"""
    if mode == "左右":
        eye_w, eye_h = SRC_W / 2.0, SRC_H
        split = "宽度拆成两半"
    elif mode == "上下":
        eye_w, eye_h = SRC_W, SRC_H / 2.0
        split = "高度拆成两半"
    elif mode == "单目":
        eye_w, eye_h = SRC_W, SRC_H
        split = "整张给一只眼"
    else:
        raise SystemExit("改这里的立体方式只能是：单目、左右、上下")

    h_ppd = eye_w / COVER_H
    v_ppd = eye_h / COVER_V
    ratio = h_ppd / SCREEN_CENTER_PPD
    kind = judge_ratio(ratio)
    window_w = SCREEN_W * ratio
    return {
        "mode": mode,
        "eye_w": eye_w,
        "eye_h": eye_h,
        "h_ppd": h_ppd,
        "v_ppd": v_ppd,
        "ratio": ratio,
        "kind": kind,
        "window_w": window_w,
        "split": split,
        "eye": suggest_eye_buffer(ratio),
    }


def self_check():
    """锁住本篇要用的数，和三种立体的横向比值。"""
    assert 7680 / 360 == 21.333333333333332
    assert 3840 / 360 == 10.666666666666666
    assert 1920 / 180 == 10.666666666666666

    center = 960.0 * np.pi / 180.0
    assert abs(center - 16.755160819145562) < 1e-12
    assert abs(SCREEN_CENTER_PPD - center) < 1e-12

    sbs_h = 3840 / 360.0
    assert abs(sbs_h / center - 2.0 / np.pi) < 1e-12
    assert (3840 / 360) / (960 * np.pi / 180) == 2 / np.pi

    win = 1920 * 2.0 / np.pi
    assert abs(win - 1222.30996) < 1e-5

    mono = stereo_pack("单目")
    sbs = stereo_pack("左右")
    tb = stereo_pack("上下")

    assert abs(mono["h_ppd"] - 21.333333333333332) < 1e-12
    assert abs(mono["v_ppd"] - 21.333333333333332) < 1e-12
    assert abs(mono["ratio"] - 1.27324) < 5e-6
    assert abs(mono["ratio"] - 4.0 / np.pi) < 1e-12
    assert judge_ratio(mono["ratio"]) == "对齐"

    assert abs(sbs["h_ppd"] - 10.666666666666666) < 1e-12
    assert abs(sbs["v_ppd"] - 21.333333333333332) < 1e-12
    assert abs(sbs["ratio"] - 0.63662) < 5e-6
    assert abs(sbs["ratio"] - 2.0 / np.pi) < 1e-12
    assert judge_ratio(sbs["ratio"]) == "放大"
    assert abs(sbs["window_w"] - win) < 1e-9

    assert abs(tb["h_ppd"] - mono["h_ppd"]) < 1e-12
    assert abs(tb["ratio"] - mono["ratio"]) < 1e-12
    assert abs(tb["v_ppd"] - 10.666666666666666) < 1e-12
    assert judge_ratio(tb["ratio"]) == "对齐"

    for pack in (mono, sbs, tb):
        eye = suggest_eye_buffer(pack["ratio"])
        assert eye == 1920
        assert eye <= EYE_CAP
        assert eye != 2560
        assert EYE_CAP == 2496

    print(f"单目横向 {mono['h_ppd']:.12f}，比值 {mono['ratio']:.12f}，{mono['kind']}")
    print(f"左右横向 {sbs['h_ppd']:.12f}，比值 {sbs['ratio']:.12f}，{sbs['kind']}")
    print(f"左右窗口折算宽 {sbs['window_w']:.8f}")
    print(f"上下横向仍 {tb['h_ppd']:.12f}，纵向 {tb['v_ppd']:.12f}")
    print(f"屏幕中心 {center:.15f}")
    print("自检通过")


def plot_knobs():
    """图 10-1：五个旋钮，各写一句「动它，谁变」。"""
    cards = [
        (
            "投影类型",
            "几何会变",
            "选错了，直线弯、圆变椭。\nEAC 比普通立方体的\n脸中心更密。\n视场不该这个旋钮改。",
            WAVE,
        ),
        (
            "视场 FOV",
            "必须对齐镜片",
            "改得比镜片窄，不是变清晰，\n是把画面放大去填镜片。\n比例会错，而且更糊。",
            WAVE,
        ),
        (
            "画面分辨率",
            "停在 1.0～1.3 倍",
            "1920 的 1.3 倍是 2496。\n再大就亏。片源比屏幕稀时，\n加大也变不出细节。\n不要开到 2560。",
            TEAL,
        ),
        (
            "左右立体",
            "横向砍半",
            "文件宽度拆成两只眼。\n7680÷2=3840。\n横向像素/度变成 10.667。\n第 4 篇的 21.3 要重算。",
            WAVE,
        ),
        (
            "上下立体",
            "纵向砍半",
            "文件高度拆成两只眼。\n3840÷2=1920。\n纵向变成 10.667。横向仍是 21.3，\n不要说成横向也砍半。",
            TEAL,
        ),
    ]

    fig = plt.figure(figsize=(11.4, 8.6), layout="constrained")
    fig.suptitle("播放器上五个旋钮：动它，谁变", fontsize=15, color=INK)
    fig.patch.set_facecolor(PAPER)
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
    slots = [
        gs[0, 0:2],
        gs[0, 2:4],
        gs[0, 4:6],
        gs[1, 1:3],
        gs[1, 3:5],
    ]

    for (title, who, body, color), spec in zip(cards, slots):
        ax = fig.add_subplot(spec)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor(PAPER)
        ax.add_patch(
            FancyBboxPatch(
                (0.25, 0.25),
                9.5,
                11.5,
                boxstyle="round,pad=0.08,rounding_size=0.4",
                facecolor="#fffdf8",
                edgecolor=color,
                linewidth=1.8,
            )
        )
        knob = plt.Circle((5, 9.15), 1.35, facecolor=color, edgecolor="none", alpha=0.92)
        ax.add_patch(knob)
        ax.plot([5, 5.85], [9.15, 9.75], color=PAPER, lw=3.2, solid_capstyle="round")
        ax.plot(5, 9.15, "o", color=PAPER, ms=5)
        ax.text(5, 7.15, title, ha="center", va="top", fontsize=13, color=INK, fontweight="bold")
        ax.text(5, 6.25, "动它 → " + who, ha="center", va="top", fontsize=11, color=color)
        ax.text(
            5,
            5.15,
            body,
            ha="center",
            va="top",
            fontsize=10,
            color=INK,
            linespacing=1.45,
        )

    save_fig(fig, "ch10_knobs.png")


def plot_stereo():
    """图 10-2：单目 21.3、左右横向 10.7、上下纵向 10.7，加一条 16.8 的屏幕中心线。"""
    mono = stereo_pack("单目")
    sbs = stereo_pack("左右")
    tb = stereo_pack("上下")
    vals = [mono["h_ppd"], sbs["h_ppd"], tb["v_ppd"]]
    labels = (
        "单目\n横向 21.3",
        "左右\n横向 10.7",
        "上下\n纵向 10.7",
    )
    colors = [TEAL, WAVE, WAVE]
    notes = [
        f"{mono['h_ppd']:.2f}\n比值 {mono['ratio']:.2f}\n{mono['kind']}",
        f"{sbs['h_ppd']:.2f}\n比值 {sbs['ratio']:.2f}\n{sbs['kind']}",
        f"{tb['v_ppd']:.2f}\n纵向更稀\n横向仍 {tb['ratio']:.2f}",
    ]

    fig, ax = plt.subplots(figsize=(10.6, 5.8), layout="constrained")
    fig.suptitle(
        "立体把第 4 篇的 21.3 砍半：左右砍横向，上下砍纵向",
        fontsize=14,
        color=INK,
    )

    xs = np.arange(len(labels))
    bars = ax.bar(xs, vals, width=0.58, color=colors, zorder=3)
    ax.axhline(SCREEN_CENTER_PPD, color=TEAL, lw=1.8, linestyle="--", zorder=2)
    ax.text(
        2.42,
        SCREEN_CENTER_PPD + 0.45,
        f"屏幕中心约 {SCREEN_CENTER_PPD:.1f} 像素/度",
        color=TEAL,
        fontsize=11,
        ha="right",
    )

    ax.set_xticks(xs, labels)
    ax.set_ylabel("像素/度")
    ax.set_ylim(0, 28)
    ax.set_xlabel("文件 7680×3840，等距柱状，盖住 360°×180°")

    for rect, note in zip(bars, notes):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.45,
            note,
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
            linespacing=1.25,
        )

    finish(ax)
    ax.text(
        0.5,
        -0.24,
        "判语比的是横向像素/度 ÷ 屏幕中心 16.755。"
        "左右立体横向掉到 10.667，比值 2/π≈0.64，放大。"
        "上下立体横向仍是 21.3，比值仍约 1.27；变稀的是抬头那一边。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    save_fig(fig, "ch10_stereo.png")


def _draw_file_split(ax, pack):
    """左边：7680×3840 的文件怎么切成一只眼。"""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("文件怎么切", fontsize=12)

    # 2:1 长方形
    x0, y0, w, h = 1.1, 2.55, 7.8, 3.9
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#f7f1e8", edgecolor=INK, lw=1.4))

    mode = pack["mode"]
    if mode == "左右":
        ax.add_patch(Rectangle((x0, y0), w / 2, h, facecolor=WAVE, alpha=0.55, edgecolor="none"))
        ax.add_patch(Rectangle((x0 + w / 2, y0), w / 2, h, facecolor=TEAL, alpha=0.35, edgecolor="none"))
        ax.plot([x0 + w / 2, x0 + w / 2], [y0, y0 + h], color=INK, lw=1.6)
        ax.text(x0 + w / 4, y0 + h / 2, "左眼\n3840×3840", ha="center", va="center", fontsize=11, color=INK)
        ax.text(x0 + 3 * w / 4, y0 + h / 2, "右眼\n3840×3840", ha="center", va="center", fontsize=11, color=INK)
    elif mode == "上下":
        ax.add_patch(Rectangle((x0, y0 + h / 2), w, h / 2, facecolor=WAVE, alpha=0.55, edgecolor="none"))
        ax.add_patch(Rectangle((x0, y0), w, h / 2, facecolor=TEAL, alpha=0.35, edgecolor="none"))
        ax.plot([x0, x0 + w], [y0 + h / 2, y0 + h / 2], color=INK, lw=1.6)
        ax.text(x0 + w / 2, y0 + 3 * h / 4, "上眼  7680×1920", ha="center", va="center", fontsize=11, color=INK)
        ax.text(x0 + w / 2, y0 + h / 4, "下眼  7680×1920", ha="center", va="center", fontsize=11, color=INK)
    else:
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=TEAL, alpha=0.38, edgecolor="none"))
        ax.text(x0 + w / 2, y0 + h / 2, "单目整张\n7680×3840", ha="center", va="center", fontsize=12, color=INK)

    ax.text(x0 + w / 2, y0 + h + 0.35, "7680 × 3840", ha="center", va="bottom", fontsize=12, color=INK)
    ax.text(x0 + w / 2, y0 - 0.45, pack["split"], ha="center", va="top", fontsize=11, color=MUTED)
    ax.text(
        5,
        0.55,
        f"每只眼 {pack['eye_w']:.0f}×{pack['eye_h']:.0f}",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )


def plot_mine():
    """改这里：只这一张跟着 MY_STEREO 走。默认左右。"""
    pack = stereo_pack(MY_STEREO)
    color = verdict_color(pack["kind"])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    fig.suptitle(
        f"改这里：{pack['mode']}　　横向比值 {pack['ratio']:.3f}　　{pack['kind']}　　建议眼缓冲 {pack['eye']}",
        fontsize=13,
        color=color,
    )

    _draw_file_split(axes[0], pack)

    ax = axes[1]
    vals = [pack["h_ppd"], pack["v_ppd"], SCREEN_CENTER_PPD]
    bars = ax.bar(
        [0, 1, 2],
        vals,
        width=0.58,
        color=[WAVE, MUTED, TEAL],
        zorder=3,
    )
    ax.set_xticks([0, 1, 2], ["横向\n像素/度", "纵向\n像素/度", "屏幕中心\n16.755"])
    ax.set_ylabel("像素/度")
    ax.set_ylim(0, max(vals) * 1.35 + 2)
    ax.set_title("比的是横向 ÷ 屏幕中心", fontsize=12)
    for rect, val in zip(bars, vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.35,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK,
        )
    finish(ax)

    ax.text(
        0.5,
        -0.28,
        f"比值 {pack['h_ppd']:.3f} ÷ {SCREEN_CENTER_PPD:.3f} = {pack['ratio']:.3f}。"
        f"窗口折算宽约 {pack['window_w']:.1f}。"
        f"眼缓冲仍是 {pack['eye']}，上限 {EYE_CAP}，不要开到 2560。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )

    save_fig(fig, "ch10_my_stereo.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_knobs()
    plot_stereo()
    plot_mine()
    print("第 10 篇配图已生成。")


if __name__ == "__main__":
    main()
