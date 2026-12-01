"""第 10 篇：和 360 / VR 立体怎么接力。

在「3D视频」文件夹里运行：

    MPLCONFIGDIR=.mpl-cache .venv/Scripts/python code/ch10_vr_stereo.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch10_my_relay.png。

口径与「投影模型」第 10、11 篇一致：不另算一套像素/度。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch10_my_relay.png。课文图始终用固定参数。
MY_SRC_W = 7680  # 全景片源宽（整帧）
MY_SRC_H = 3840  # 全景片源高
MY_STEREO = "lr"  # "mono" | "lr" | "tb"
MY_SCREEN_W = 1920  # 单眼屏幕宽
MY_FOV_DEG = 90.0  # 光学 FOV（度）
MY_EYE_BUF = 1920  # 你设的眼缓冲宽（对照「建议」）
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 锁定：与投影模型同一组数
PANO_W, PANO_H = 7680, 3840
COVER_H, COVER_V = 360.0, 180.0
SCREEN_W = 1920
FOV_DEG = 90.0


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def participate(src_w, src_h, stereo):
    """参与比较的单眼宽高。与投影模型同一口径。"""
    if stereo == "mono":
        return float(src_w), float(src_h)
    if stereo == "lr":
        return src_w / 2.0, float(src_h)
    if stereo == "tb":
        return float(src_w), src_h / 2.0
    raise ValueError(f"未知立体：{stereo}")


def stereo_label(stereo):
    return {"mono": "单目", "lr": "左右 SBS", "tb": "上下 TB"}.get(stereo, stereo)


def ppd(n_px, cover_deg):
    return n_px / cover_deg


def screen_center_ppd(screen_w, fov_deg):
    """透视中心像素/度 = (screen_w/2) / tan(fov/2) * π/180 … 等价格式：
    半角 θ = fov/2，f = (screen_w/2) / tan(θ)，中心 ppd = f * π/180。
    90° 时 tan45=1，f=screen_w/2，ppd = (screen_w/2) * π/180。
    """
    half = np.deg2rad(fov_deg / 2.0)
    f = (screen_w / 2.0) / np.tan(half)
    return f * np.pi / 180.0


def ratio_and_verdict(src_h_ppd, scr_ppd):
    r = src_h_ppd / scr_ppd
    if r < 1.0:
        verdict = "放大（会糊）"
    elif r <= 1.3:
        verdict = "对齐"
    else:
        verdict = "缩小浪费"
    return r, verdict


def suggest_eye_buf(screen_w, ratio):
    """建议眼缓冲：停在屏幕附近；片源再稀也不开到 1.3× 以上去「救」。"""
    cap = int(round(screen_w * 1.3))
    # 三种情况都建议先用屏幕宽；上限提醒 cap
    return int(screen_w), cap, "停在屏幕分辨率附近；再大变不出片源没有的细节"


def plot_relay():
    """图 10-1：接力流水线——片源立体砍半 → 眼缓冲 → 光学 FOV。"""
    use_style()
    fig, ax = plt.subplots(figsize=(11.0, 3.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.3, 0.9, 2.4, 1.6, WAVE, "全景片源\n7680×3840\n左右/上下立体"),
        (3.4, 0.9, 2.4, 1.6, WAVE, "单眼密度\n左右→横砍半\n上下→纵砍半"),
        (6.5, 0.9, 2.2, 1.6, TEAL, "每眼缓冲\n约 1920×1920\n1.0～1.3×屏"),
        (9.2, 0.9, 1.6, 1.6, MUTED, "光学 FOV\n对齐镜片"),
    ]
    for x, y, w, h, color, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#fffdf8",
                edgecolor=color,
                lw=2.0,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color=INK,
            fontsize=10,
            fontweight="600",
            zorder=3,
            linespacing=1.35,
        )

    for x0, x1 in ((2.7, 3.4), (5.8, 6.5), (8.7, 9.2)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 1.7),
                (x1, 1.7),
                arrowstyle="-|>",
                mutation_scale=14,
                color=INK,
                lw=1.4,
                zorder=4,
            )
        )

    ax.text(
        5.5,
        0.35,
        "本专题管「怎么砍半」；投影模型管「像素/度、眼缓冲、FOV」——同一把尺子接力",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=10,
    )
    ax.set_title("360 / VR 立体接力：片源 → 单眼密度 → 眼缓冲 → 光学 FOV", color=INK, fontsize=13, pad=8)
    save_fig(fig, "ch10_relay.png")


def plot_ppd_compare():
    """图 10-2：单目 / 左右 / 上下 横向像素/度，对照屏幕中心。"""
    use_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.6))

    modes = ["mono", "lr", "tb"]
    labels = ["单目\n横向", "左右 SBS\n横向", "上下 TB\n横向"]
    h_vals = []
    for m in modes:
        ew, _ = participate(PANO_W, PANO_H, m)
        h_vals.append(ppd(ew, COVER_H))

    scr = screen_center_ppd(SCREEN_W, FOV_DEG)
    xs = np.arange(len(labels))
    colors = [TEAL, WAVE, TEAL]
    bars = ax.bar(xs, h_vals, color=colors, width=0.55, zorder=3, alpha=0.9)
    ax.axhline(scr, color=TEAL, ls="--", lw=1.6, zorder=4)
    ax.text(
        2.35,
        scr + 0.55,
        f"屏幕中心 ≈ {scr:.3f} 像素/度\n（1920 宽 · 90°）",
        color=TEAL,
        fontsize=9,
        ha="right",
        va="bottom",
    )

    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("横向像素/度")
    ax.set_ylim(0, 26)
    ax.set_title("7680×3840 · 360°×180°：立体怎么改横向密度", color=INK, fontsize=13)

    for x, v, m in zip(xs, h_vals, modes):
        r, verd = ratio_and_verdict(v, scr)
        ax.text(x, v + 0.6, f"{v:.3f}", ha="center", color=INK, fontsize=10, fontweight="600")
        ax.text(x, 1.2, f"比值 {r:.3f}\n{verd}", ha="center", color=MUTED, fontsize=8.5)

    # 旁注：上下纵向
    ew, eh = participate(PANO_W, PANO_H, "tb")
    v_ppd = ppd(eh, COVER_V)
    ax.annotate(
        f"上下砍的是纵向：{v_ppd:.3f} 像素/度\n（横向仍 {h_vals[2]:.3f}，判语跟单目一样）",
        xy=(2, h_vals[2]),
        xytext=(1.15, 18.5),
        arrowprops=dict(arrowstyle="->", color=MUTED),
        color=MUTED,
        fontsize=9,
        ha="center",
    )

    save_fig(fig, "ch10_ppd_compare.png")


def plot_when_help():
    """图 10-3：提高片源能救；加大眼缓冲救不了。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))

    scr = screen_center_ppd(SCREEN_W, FOV_DEG)

    # 左：提高片源（左右立体下不同宽度）
    ax = axes[0]
    widths = [7680, 11520, 15360]
    labels = ["7680\n左右", "11520\n左右", "15360\n左右"]
    vals = [ppd(w / 2, COVER_H) for w in widths]
    colors = [WAVE if v < scr else TEAL for v in vals]
    xs = np.arange(len(labels))
    ax.bar(xs, vals, color=colors, width=0.55, zorder=3)
    ax.axhline(scr, color=TEAL, ls="--", lw=1.4, zorder=4)
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("横向像素/度")
    ax.set_ylim(0, 26)
    ax.set_title("提高片源：左右立体也能爬过屏幕线", fontsize=12)
    for x, v in zip(xs, vals):
        r, verd = ratio_and_verdict(v, scr)
        ax.text(x, v + 0.5, f"{v:.2f}\n{verd}", ha="center", fontsize=8.5, color=INK)

    # 右：加大眼缓冲（片源仍是 7680 左右）
    ax = axes[1]
    bufs = [1920, 2496, 2560]
    # 「真实可用」仍由片源决定：窗口折算宽 = screen_w * ratio，与眼缓冲无关
    eye_w, _ = participate(7680, 3840, "lr")
    src_ppd = ppd(eye_w, COVER_H)
    r, _ = ratio_and_verdict(src_ppd, scr)
    true_w = SCREEN_W * r  # ≈1222
    # 画三根：眼缓冲宽 vs 真实宽（真实宽不变）
    xs = np.arange(len(bufs))
    ax.bar(xs - 0.18, bufs, width=0.36, color=MUTED, alpha=0.55, label="眼缓冲宽", zorder=3)
    ax.bar(
        xs + 0.18,
        [true_w] * 3,
        width=0.36,
        color=WAVE,
        alpha=0.85,
        label="窗口真实宽（片源决定）",
        zorder=3,
    )
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in bufs])
    ax.set_xlabel("眼缓冲宽度")
    ax.set_ylabel("像素")
    ax.set_ylim(0, 3000)
    ax.set_title("加大眼缓冲：真实宽卡住 ≈1222", fontsize=12)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.text(
        1.0,
        2700,
        "多出来的是插值，不是新细节",
        ha="center",
        color=WAVE,
        fontsize=9,
        fontweight="600",
    )

    fig.suptitle("7680 左右立体 · 屏幕 1920 · 90°：谁能救糊？", color=INK, fontsize=13, y=1.02)
    save_fig(fig, "ch10_when_help.png")


def plot_dual_buffer():
    """图 10-4：头显每只眼各有缓冲；片源砍半是另一层账。"""
    use_style()
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # 片源框
    ax.add_patch(
        FancyBboxPatch(
            (0.3, 1.2),
            3.2,
            2.2,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#fffdf8",
            edgecolor=WAVE,
            lw=1.8,
        )
    )
    ax.text(1.9, 3.15, "片源（左右 SBS）", ha="center", color=INK, fontsize=11, fontweight="600")
    ax.add_patch(Rectangle((0.5, 1.45), 1.35, 1.5, facecolor=WAVE, alpha=0.45, edgecolor=INK, lw=1))
    ax.add_patch(Rectangle((1.95, 1.45), 1.35, 1.5, facecolor=TEAL, alpha=0.28, edgecolor=INK, lw=1))
    ax.text(1.175, 2.2, "左\n3840", ha="center", va="center", color=INK, fontsize=10, fontweight="600")
    ax.text(2.625, 2.2, "右\n3840", ha="center", va="center", color=INK, fontsize=10, fontweight="600")

    ax.add_patch(
        FancyArrowPatch((3.6, 2.3), (4.3, 2.3), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.4)
    )

    # 双眼缓冲
    for i, (x, title, color) in enumerate(
        ((4.5, "左眼缓冲\n1920×1920", WAVE), (7.2, "右眼缓冲\n1920×1920", TEAL))
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.2),
                2.2,
                2.2,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#fffdf8",
                edgecolor=color,
                lw=1.8,
            )
        )
        ax.text(x + 1.1, 2.3, title, ha="center", va="center", color=INK, fontsize=11, fontweight="600")

    ax.text(
        5.0,
        0.55,
        "两层账：① 片源包装砍半（本专题）　② 每眼各画一张缓冲（投影模型）——加大②救不了①不够",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    ax.set_title("头显：每只眼各有缓冲；片源立体砍半是另一层", color=INK, fontsize=13, pad=6)
    save_fig(fig, "ch10_dual_buffer.png")


def plot_mine():
    """改这里：只重画这一张。"""
    use_style()
    ew, eh = participate(MY_SRC_W, MY_SRC_H, MY_STEREO)
    h_ppd = ppd(ew, COVER_H)
    v_ppd = ppd(eh, COVER_V)
    scr = screen_center_ppd(MY_SCREEN_W, MY_FOV_DEG)
    r, verd = ratio_and_verdict(h_ppd, scr)
    sug, cap, tip = suggest_eye_buf(MY_SCREEN_W, r)
    true_w = MY_SCREEN_W * r

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    ax = axes[0]
    labels = ["片源横向", "屏幕中心"]
    vals = [h_ppd, scr]
    colors = [WAVE, TEAL]
    xs = np.arange(2)
    ax.bar(xs, vals, color=colors, width=0.5, zorder=3)
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("像素/度")
    ymax = max(vals) * 1.35
    ax.set_ylim(0, ymax)
    ax.set_title(f"{stereo_label(MY_STEREO)} · 比值 {r:.3f} · {verd}", fontsize=12)
    for x, v in zip(xs, vals):
        ax.text(x, v + ymax * 0.03, f"{v:.3f}", ha="center", color=INK, fontsize=10)

    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    lines = [
        f"片源 {MY_SRC_W}×{MY_SRC_H} · {stereo_label(MY_STEREO)}",
        f"单眼参与 {int(ew)}×{int(eh)}",
        f"横向 {h_ppd:.3f} · 纵向 {v_ppd:.3f} 像素/度",
        f"屏幕 {MY_SCREEN_W} · FOV {MY_FOV_DEG:.0f}° → 中心 {scr:.3f}",
        f"比值 {r:.3f} → {verd}",
        f"窗口真实宽 ≈ {true_w:.0f}",
        f"你的眼缓冲 {MY_EYE_BUF}（建议 {sug}，上限 {cap}）",
        tip if MY_EYE_BUF > sug else "眼缓冲停在建议附近即可",
    ]
    if MY_EYE_BUF > cap:
        lines[-1] = f"眼缓冲 {MY_EYE_BUF} 已超过 1.3×屏（{cap}），多出来的是插值"
    elif r < 1.0 and MY_EYE_BUF > sug:
        lines[-1] = "片源已稀：加大眼缓冲也救不了，应提高片源"

    y = 0.92
    for line in lines:
        ax.text(0.05, y, line, ha="left", va="top", color=INK, fontsize=10.5, fontfamily="sans-serif")
        y -= 0.11
    ax.set_title("读数卡", fontsize=12)

    save_fig(fig, "ch10_my_relay.png")
    print(
        f"你的图：{stereo_label(MY_STEREO)}，横向 {h_ppd:.3f}，比值 {r:.3f}，{verd}，"
        f"建议眼缓冲 {sug}"
    )


def self_check():
    # 参与宽度 / 高度
    assert participate(7680, 3840, "lr") == (3840.0, 3840.0)
    assert participate(7680, 3840, "tb") == (7680.0, 1920.0)
    assert participate(7680, 3840, "mono") == (7680.0, 3840.0)

    # 像素/度锁定
    if not np.isclose(ppd(7680, 360), 21.333333333333332):
        raise SystemExit("单目横向应为 21.333…")
    if not np.isclose(ppd(3840, 360), 10.666666666666666):
        raise SystemExit("左右横向应为 10.666…")
    if not np.isclose(ppd(1920, 180), 10.666666666666666):
        raise SystemExit("上下纵向应为 10.666…")

    # 屏幕中心 90°
    scr = screen_center_ppd(1920, 90)
    if not np.isclose(scr, 960 * np.pi / 180):
        raise SystemExit("90° 时屏幕中心像素/度应为 960·π/180")

    # 左右比值 = 2/π
    r, verd = ratio_and_verdict(10.666666666666666, scr)
    if not np.isclose(r, 2 / np.pi):
        raise SystemExit("左右比值应等于 2/π")
    if verd != "放大（会糊）":
        raise SystemExit("左右立体应判放大")

    # 单目对齐
    r_m, verd_m = ratio_and_verdict(21.333333333333332, scr)
    if not (1.0 <= r_m <= 1.3) or verd_m != "对齐":
        raise SystemExit("单目 7680@90° 应判对齐")

    # 眼缓冲建议
    sug, cap, _ = suggest_eye_buf(1920, r)
    if sug != 1920 or cap != 2496:
        raise SystemExit("建议眼缓冲应为 1920，上限 2496")

    # 窗口真实宽
    if not np.isclose(1920 * 2 / np.pi, 1920 * r):
        raise SystemExit("窗口真实宽应对齐 1920×2/π")

    print("自检通过")


def main():
    use_style()
    plot_relay()
    plot_ppd_compare()
    plot_when_help()
    plot_dual_buffer()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
