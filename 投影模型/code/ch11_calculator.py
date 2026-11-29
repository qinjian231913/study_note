"""第 11 篇：自己算。把前面锁定的公式收进一台计算器。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch11_calculator.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch11_my_calc.png；课文对照图按固定参数重画。
页面里的 JavaScript 用同一套数学，不要另写一套取整。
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
# 只影响 ch11_my_calc.png。课文里的三组预设不看这些数。
MY_SRC_W = 7680  # 片源宽（像素）
MY_SRC_H = 3840  # 片源高（像素）
MY_COVER_H = 360.0  # 横向覆盖角（度）。等距柱状默认 360
MY_COVER_V = 180.0  # 纵向覆盖角（度）。等距柱状默认 180
MY_SCREEN_W = 1920  # 屏幕宽（像素）
MY_SCREEN_H = 1920  # 屏幕高（像素）。本篇横向比较不看它，只一起显示
MY_FOV_DEG = 90.0  # 光学视场（度）
MY_STEREO = "mono"  # 立体：mono 单目 / lr 左右 / tb 上下
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
RATIO_ALIGN_HI = 1.3

STEREO_LABEL = {
    "mono": "单目",
    "lr": "左右",
    "tb": "上下",
}


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def effective_size(src_w, src_h, stereo):
    """立体包装会把一张图拆给两只眼。

    左右立体：横着对半，参与横向比较的宽度 = 片源宽 / 2。
    上下立体：竖着对半，参与纵向比较的高度 = 片源高 / 2。
    单目：全宽全高都给这一只眼。
    """
    if stereo == "lr":
        horiz_w = src_w / 2.0
    else:
        horiz_w = float(src_w)
    if stereo == "tb":
        vert_h = src_h / 2.0
    else:
        vert_h = float(src_h)
    return horiz_w, vert_h


def source_ppd(pixels, cover_deg):
    """沿角度铺匀：像素/度 = 像素数 / 覆盖角。"""
    return pixels / cover_deg


def focal_length_px(screen_w, fov_deg):
    """透视焦距（像素）。f = (屏幕宽 / 2) / tan(视场 / 2)。角度先换弧度。"""
    half_width = screen_w / 2.0
    half_fov = np.deg2rad(fov_deg / 2.0)
    return half_width / np.tan(half_fov)


def center_ppd(focal_px):
    """只看透视画面中心。1° = π/180 弧度，中心附近长度约 f × 弧度。"""
    return focal_px * np.pi / 180.0


def judge_ratio(ratio):
    """片源横向像素/度 ÷ 屏幕中心像素/度。

    小于 1：放大。片源更稀，贴到屏幕上要被拉大。
    1 到 1.3（含两端）：对齐。多出来的一点留给滤波和镜片再采样。
    大于 1.3：缩小浪费。
    1.3 留 1e-9 的缝，避免刚好压线时翻到线外。
    """
    if ratio < 1.0:
        return "放大"
    if ratio <= RATIO_ALIGN_HI + 1e-9:
        return "对齐"
    return "缩小浪费"


def suggest_eye_buffer(screen_w):
    """建议眼缓冲宽度 = 屏幕宽。上限是 1.3 倍屏幕，不要建议超过这个上限。"""
    cap = screen_w * RATIO_ALIGN_HI
    value = float(screen_w)
    if value > cap:
        value = cap
    return value


def eye_advice(ratio):
    """建议旁边那句白话。比值落在哪一档，话就不一样。"""
    if ratio < 1.0:
        return "再加大也变不出细节"
    if ratio <= RATIO_ALIGN_HI + 1e-9:
        return "停在屏幕分辨率附近"
    return "片源有富余，眼缓冲不要超过 1.3 倍屏幕"


FOV_REMINDER = "软件视场不要为了清晰改得比镜片窄。"


def center_1to1_fov(src_h_ppd, screen_w):
    """中心 1:1 的视场（度）。

    片源横向密度先换成匹配焦距：f = 像素/度 × 180/π。
    半宽对这个焦距求半角，再乘 2：
    视场 = 2 × arctan( (屏幕宽/2) / (片源横向像素/度 × 180/π) )。
    """
    match_f = src_h_ppd * 180.0 / np.pi
    return 2.0 * np.degrees(np.arctan((screen_w / 2.0) / match_f))


def compute(
    src_w,
    src_h,
    cover_h,
    cover_v,
    screen_w,
    fov_deg,
    stereo,
    screen_h=None,
):
    """一整台计算器。页面 JavaScript 逐步照抄这里，不要另写取整。"""
    horiz_w, vert_h = effective_size(src_w, src_h, stereo)
    src_h_ppd = source_ppd(horiz_w, cover_h)
    src_v_ppd = source_ppd(vert_h, cover_v)
    focal = focal_length_px(screen_w, fov_deg)
    screen_c = center_ppd(focal)
    ratio = src_h_ppd / screen_c
    kind = judge_ratio(ratio)
    real_w = screen_w * ratio
    fov_match = center_1to1_fov(src_h_ppd, screen_w)
    eye = suggest_eye_buffer(screen_w)
    cap = screen_w * RATIO_ALIGN_HI
    return {
        "src_w": src_w,
        "src_h": src_h,
        "cover_h": cover_h,
        "cover_v": cover_v,
        "screen_w": screen_w,
        "screen_h": screen_w if screen_h is None else screen_h,
        "fov_deg": fov_deg,
        "stereo": stereo,
        "horiz_w": horiz_w,
        "vert_h": vert_h,
        "src_h_ppd": src_h_ppd,
        "src_v_ppd": src_v_ppd,
        "focal": focal,
        "screen_ppd": screen_c,
        "ratio": ratio,
        "kind": kind,
        "real_w": real_w,
        "fov_1to1": fov_match,
        "eye": eye,
        "cap": cap,
        "advice": eye_advice(ratio),
        "fov_reminder": FOV_REMINDER,
    }


def verdict_color(kind):
    if kind == "对齐":
        return TEAL
    return WAVE


def preset_default():
    """第 4 篇：7680 单目、360×180、1920、90°。"""
    return compute(7680, 3840, 360.0, 180.0, 1920, 90.0, "mono", 1920)


def preset_5k():
    """第 5 篇：5248 单目。"""
    return compute(5248, 2624, 360.0, 180.0, 1920, 90.0, "mono", 1920)


def preset_sbs():
    """同一张 7680，左右立体。横向对半。"""
    return compute(7680, 3840, 360.0, 180.0, 1920, 90.0, "lr", 1920)


def self_check():
    """锁住前面各篇的数。页面打开时默认就是这一组。"""
    d = preset_default()
    assert d["src_h_ppd"] == 7680 / 360
    assert abs(d["src_h_ppd"] - 21.333333333333332) < 1e-12

    center_90 = 960.0 * np.pi / 180.0
    assert abs(d["screen_ppd"] - center_90) < 1e-12
    assert abs(d["screen_ppd"] - 16.755160819145566) < 1e-9

    assert abs(d["ratio"] - 1.2732395447351625) < 1e-12
    assert d["kind"] == "对齐"
    assert abs(d["real_w"] - 2444.61992589) < 1e-8
    assert abs(d["fov_1to1"] - 76.29205197) < 1e-8
    assert d["eye"] == 1920

    k = preset_5k()
    assert abs(k["ratio"] - 0.87004) < 1e-5
    assert k["kind"] == "放大"
    assert abs(k["real_w"] - 1670.49028) < 1e-5
    assert abs(k["fov_1to1"] - 97.95040) < 1e-5

    s = preset_sbs()
    assert s["src_h_ppd"] == 3840 / 360
    assert abs(s["ratio"] - (2.0 / np.pi)) < 1e-12
    assert s["kind"] == "放大"
    assert abs(s["real_w"] - (1920 * 2.0 / np.pi)) < 1e-12

    cap = 1.3 * 1920
    assert cap == 2496
    assert d["eye"] <= 2496
    assert k["eye"] <= 2496
    assert s["eye"] <= 2496
    assert d["cap"] == 2496
    assert suggest_eye_buffer(1920) == 1920
    assert suggest_eye_buffer(1920) <= cap

    print(f"默认 7680 单目：横向 {d['src_h_ppd']:.6f}，屏幕中心 {d['screen_ppd']:.6f}")
    print(f"比值 {d['ratio']:.16f}，{d['kind']}，真实宽 {d['real_w']:.11f}")
    print(f"中心 1:1 视场 {d['fov_1to1']:.8f}°，建议眼缓冲 {d['eye']:.0f}")
    print(f"5248 单目：比值 {k['ratio']:.8f}，{k['kind']}，真实宽 {k['real_w']:.8f}，1:1 {k['fov_1to1']:.8f}°")
    print(f"7680 左右：横向 {s['src_h_ppd']:.6f}，比值 {s['ratio']:.8f} = 2/π，真实宽 {s['real_w']:.8f}")
    print("自检通过")


def _two_bars(ax, r, title):
    vals = [r["src_h_ppd"], r["screen_ppd"]]
    bars = ax.bar([0, 1], vals, width=0.58, color=[WAVE, TEAL], zorder=3)
    ax.set_xticks(
        [0, 1],
        [
            f"片源横向\n{r['horiz_w']:.0f}÷{r['cover_h']:.0f}°",
            f"屏幕中心\nFOV {r['fov_deg']:g}°",
        ],
    )
    ax.set_ylabel("像素/度")
    ax.set_ylim(0, max(vals) * 1.42 + 2)
    ax.set_title(title, fontsize=12)
    for rect, val in zip(bars, vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.28,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            color=INK,
        )
    finish(ax)


def _readout_panel(ax, r):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    color = verdict_color(r["kind"])
    ax.add_patch(
        FancyBboxPatch(
            (0.25, 8.15),
            9.5,
            1.45,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor="#e5f3f1" if r["kind"] == "对齐" else "#fde8df",
            edgecolor=color,
            linewidth=1.4,
        )
    )
    ax.text(
        5.0,
        8.9,
        f"比值 {r['ratio']:.3f}　{r['kind']}",
        ha="center",
        va="center",
        fontsize=14,
        color=color,
        fontweight="bold",
    )
    lines = [
        f"片源横向 {r['src_h_ppd']:.3f} 像素/度　纵向 {r['src_v_ppd']:.3f}",
        f"屏幕中心 {r['screen_ppd']:.3f} 像素/度　f ≈ {r['focal']:.1f}",
        f"窗口真实宽 ≈ {r['real_w']:.0f}（屏幕 {r['screen_w']:.0f} × 比值）",
        f"中心 1:1 视场 ≈ {r['fov_1to1']:.1f}°",
        f"建议眼缓冲 {r['eye']:.0f}（上限 {r['cap']:.0f}）",
        r["advice"],
        r["fov_reminder"],
    ]
    y = 7.5
    for line in lines:
        ax.text(0.4, y, line, ha="left", va="top", fontsize=11, color=INK)
        y -= 0.95


def plot_default():
    """图 11-1：默认的 7680、90°、单目。"""
    r = preset_default()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )
    fig.suptitle(
        "默认：7680×3840 单目、360°×180°、屏 1920、视场 90°",
        fontsize=14,
        color=INK,
    )
    _two_bars(axes[0], r, "两根柱：片源横向 vs 屏幕中心")
    _readout_panel(axes[1], r)
    axes[1].text(
        5.0,
        0.35,
        "比值约 1.27，对齐。眼缓冲 1920。中心 1:1 约 76°。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch11_default.png")


def plot_three():
    """图 11-2：三个预设并排，比值和判语。"""
    rows = [
        ("7680 单目", preset_default()),
        ("5248 单目", preset_5k()),
        ("7680 左右", preset_sbs()),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.4), layout="constrained")
    fig.suptitle("三个预设：同一块 1920 屏、同一 90° 视场", fontsize=14, color=INK)

    for ax, (name, r) in zip(axes, rows):
        color = verdict_color(r["kind"])
        vals = [r["src_h_ppd"], r["screen_ppd"]]
        bars = ax.bar([0, 1], vals, width=0.58, color=[WAVE, TEAL], zorder=3)
        ax.set_xticks([0, 1], ["片源横向", "屏幕中心"])
        ax.set_ylabel("像素/度")
        ax.set_ylim(0, 32)
        ax.set_title(name, fontsize=12, color=color)
        for rect, val in zip(bars, vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.4,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color=INK,
            )
        finish(ax)
        ax.text(
            0.5,
            -0.22,
            f"比值 {r['ratio']:.3f}\n{r['kind']}\n真实宽 ≈ {r['real_w']:.0f}\n1:1 ≈ {r['fov_1to1']:.1f}°",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11,
            color=color,
            linespacing=1.35,
        )

    save_fig(fig, "ch11_three.png")


def plot_mine():
    """改这里：只这一张跟着顶部那组数走。"""
    if MY_COVER_H <= 0 or MY_COVER_V <= 0:
        raise SystemExit("覆盖角必须大于 0")
    if MY_FOV_DEG <= 0 or MY_FOV_DEG >= 179:
        raise SystemExit("光学视场要在 0° 到 179° 之间")
    if MY_STEREO not in STEREO_LABEL:
        raise SystemExit("立体只能填 mono、lr 或 tb")

    r = compute(
        MY_SRC_W,
        MY_SRC_H,
        MY_COVER_H,
        MY_COVER_V,
        MY_SCREEN_W,
        MY_FOV_DEG,
        MY_STEREO,
        MY_SCREEN_H,
    )
    color = verdict_color(r["kind"])
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )
    fig.suptitle(
        f"改这里：{MY_SRC_W}×{MY_SRC_H} {STEREO_LABEL[MY_STEREO]}　"
        f"视场 {MY_FOV_DEG:g}°　比值 {r['ratio']:.3f}　{r['kind']}",
        fontsize=13,
        color=color,
    )
    _two_bars(axes[0], r, "两根柱跟着「改这里」走")
    _readout_panel(axes[1], r)
    save_fig(fig, "ch11_my_calc.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_default()
    plot_three()
    plot_mine()
    print("第 11 篇配图已生成。")


if __name__ == "__main__":
    main()
