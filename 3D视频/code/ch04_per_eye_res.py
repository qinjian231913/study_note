"""第 4 篇：一只眼分到多少像素。

在「3D视频」文件夹里运行：

    MPLCONFIGDIR=.mpl-cache .venv/Scripts/python code/ch04_per_eye_res.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch04_my_pack.png。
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
# 只影响 ch04_my_pack.png。课文图始终用固定参数。
MY_SRC_W = 3840  # 片源标称宽（整帧像素）
MY_SRC_H = 2160  # 片源标称高
MY_PACK = "sbs_half"  # "sbs_half" | "tb_half" | "full_dual"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定：平面 4K 半宽/半高；全景与投影模型对齐
PLANE_W, PLANE_H = 3840, 2160
PANO_W, PANO_H = 7680, 3840
COVER_H_DEG, COVER_V_DEG = 360.0, 180.0


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def eye_size(src_w, src_h, pack):
    """按包装算出单眼宽高。

    sbs_half：半宽左右 → 参与横向宽度 = 片源宽 / 2
    tb_half：半高上下 → 参与纵向高度 = 片源高 / 2
    full_dual：全宽双目 → 空间不砍
    """
    if pack == "sbs_half":
        return src_w / 2, src_h
    if pack == "tb_half":
        return src_w, src_h / 2
    if pack == "full_dual":
        return float(src_w), float(src_h)
    raise ValueError(f"未知包装：{pack}")


def pack_label(pack):
    return {
        "sbs_half": "半宽 SBS（左右）",
        "tb_half": "半高 TB（上下）",
        "full_dual": "全宽双目",
    }.get(pack, pack)


def ppd(width_or_height, cover_deg):
    return width_or_height / cover_deg


def draw_frame(ax, x, y, w, h, title, left_label=None, right_label=None, top_label=None, bottom_label=None, mode="whole"):
    """画一帧包装示意。mode: whole | sbs | tb | dual_pair"""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            facecolor="#fffdf8",
            edgecolor=INK,
            lw=1.6,
            zorder=2,
        )
    )
    ax.text(x + w / 2, y + h + 0.06, title, ha="center", va="bottom", color=INK, fontsize=11, fontweight="600")

    if mode == "sbs":
        ax.add_patch(Rectangle((x, y), w / 2, h, facecolor=WAVE, alpha=0.45, zorder=3))
        ax.add_patch(Rectangle((x + w / 2, y), w / 2, h, facecolor=TEAL, alpha=0.28, zorder=3))
        ax.axvline(x + w / 2, color=INK, lw=1.2, zorder=4)
        ax.text(x + w / 4, y + h / 2, left_label or "左", ha="center", va="center", color=INK, fontsize=11, fontweight="600", zorder=5)
        ax.text(x + 3 * w / 4, y + h / 2, right_label or "右", ha="center", va="center", color=INK, fontsize=11, fontweight="600", zorder=5)
    elif mode == "tb":
        ax.add_patch(Rectangle((x, y + h / 2), w, h / 2, facecolor=WAVE, alpha=0.45, zorder=3))
        ax.add_patch(Rectangle((x, y), w, h / 2, facecolor=TEAL, alpha=0.28, zorder=3))
        ax.axhline(y + h / 2, color=INK, lw=1.2, zorder=4)
        ax.text(x + w / 2, y + 3 * h / 4, top_label or "上（一眼）", ha="center", va="center", color=INK, fontsize=10, fontweight="600", zorder=5)
        ax.text(x + w / 2, y + h / 4, bottom_label or "下（另一眼）", ha="center", va="center", color=INK, fontsize=10, fontweight="600", zorder=5)
    elif mode == "dual_pair":
        gap = 0.08
        half = (w - gap) / 2
        ax.add_patch(Rectangle((x, y), half, h, facecolor=WAVE, alpha=0.45, edgecolor=WAVE, lw=1.2, zorder=3))
        ax.add_patch(Rectangle((x + half + gap, y), half, h, facecolor=TEAL, alpha=0.28, edgecolor=TEAL, lw=1.2, zorder=3))
        ax.text(x + half / 2, y + h / 2, left_label or "左眼满分辨率", ha="center", va="center", color=INK, fontsize=9, fontweight="600", zorder=5)
        ax.text(x + half + gap + half / 2, y + h / 2, right_label or "右眼满分辨率", ha="center", va="center", color=INK, fontsize=9, fontweight="600", zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, left_label or "整帧", ha="center", va="center", color=MUTED, fontsize=11, zorder=5)


def plot_half_cut():
    """图 4-1：半宽 SBS / 半高 TB 怎么把一帧切开。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))

    # 左：SBS
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_frame(
        ax,
        0.08,
        0.18,
        0.84,
        0.72,
        "半宽 SBS · 标称 3840×2160",
        left_label="左\n1920×2160",
        right_label="右\n1920×2160",
        mode="sbs",
    )
    ax.text(0.5, 0.06, "参与横向宽度 = 3840 / 2 = 1920", ha="center", color=WAVE, fontsize=10)

    # 右：TB
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_frame(
        ax,
        0.12,
        0.12,
        0.76,
        0.84,
        "半高 TB · 标称 3840×2160",
        top_label="上 · 3840×1080",
        bottom_label="下 · 3840×1080",
        mode="tb",
    )
    ax.text(0.5, 0.02, "参与纵向高度 = 2160 / 2 = 1080", ha="center", color=TEAL, fontsize=10)

    fig.suptitle("半宽左右砍横向；半高上下砍纵向", color=INK, fontsize=13, y=1.02)
    save_fig(fig, "ch04_half_cut.png")


def plot_nominal_table():
    """图 4-2：标称分辨率 ≠ 单眼有效分辨率。"""
    use_style()
    rows = [
        ("3840×2160 · 半宽 SBS", "1920×2160", "横向腰斩"),
        ("3840×2160 · 半高 TB", "3840×1080", "纵向腰斩"),
        ("3840×2160 · 全宽双目", "3840×2160", "空间不砍"),
        ("7680×3840 · 半宽 SBS", "3840×3840", "横向腰斩"),
        ("7680×3840 · 半高 TB", "7680×1920", "纵向腰斩"),
        ("1920×1080 · 半宽 SBS", "960×1080", "横向腰斩"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(rows) + 1.6)
    ax.axis("off")

    headers = ["片源标称（整帧）", "单眼有效分辨率", "被砍的方向"]
    col_x = [0.3, 4.2, 7.4]
    for x, h in zip(col_x, headers):
        ax.text(x, len(rows) + 0.85, h, ha="left", va="center", color=MUTED, fontsize=11, fontweight="600")
    ax.plot([0.2, 9.8], [len(rows) + 0.45, len(rows) + 0.45], color="#e6dccb", lw=1.2)

    for i, (nominal, eye, cut) in enumerate(reversed(rows)):
        y = i + 0.55
        bg = "#fff4ea" if "腰斩" in cut else "#e8f4f2"
        ax.add_patch(FancyBboxPatch((0.15, y - 0.35), 9.7, 0.7, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=bg, edgecolor="#e6dccb", lw=0.8, zorder=1))
        ax.text(col_x[0], y, nominal, ha="left", va="center", color=INK, fontsize=10.5, zorder=2)
        ax.text(col_x[1], y, eye, ha="left", va="center", color=WAVE if "腰斩" in cut else TEAL, fontsize=11, fontweight="600", zorder=2)
        ax.text(col_x[2], y, cut, ha="left", va="center", color=INK, fontsize=10.5, zorder=2)

    ax.set_title("片源标称分辨率 ≠ 单眼有效分辨率", color=INK, fontsize=13, pad=8)
    ax.text(5, -0.15, "文件上印的宽高是整帧；播放时一只眼只吃其中一半（或两路各满幅）。", ha="center", color=MUTED, fontsize=10)
    save_fig(fig, "ch04_nominal_vs_eye.png")


def plot_full_vs_half():
    """图 4-3：全宽双目不砍空间，砍的是带宽或帧率。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))

    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.2)
    ax.axis("off")
    draw_frame(
        ax,
        0.06,
        0.28,
        0.88,
        0.55,
        "半宽 SBS：空间砍半",
        left_label="左\n半宽",
        right_label="右\n半宽",
        mode="sbs",
    )
    ax.text(0.5, 0.12, "一条码流装两只眼\n单眼横向像素腰斩", ha="center", color=WAVE, fontsize=10)

    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.2)
    ax.axis("off")
    draw_frame(
        ax,
        0.06,
        0.28,
        0.88,
        0.55,
        "全宽双目：空间不砍",
        left_label="左眼\n满 4K",
        right_label="右眼\n满 4K",
        mode="dual_pair",
    )
    ax.text(0.5, 0.12, "两路各满分辨率\n常砍带宽或帧率", ha="center", color=TEAL, fontsize=10)

    # 底部小条：代价对照
    for ax, labels, colors in (
        (axes[0], ["空间 ↓", "带宽 ≈ 单路"], [WAVE, MUTED]),
        (axes[1], ["空间 →", "带宽 ≈ 两倍\n或帧率 ↓"], [TEAL, WAVE]),
    ):
        for i, (lab, c) in enumerate(zip(labels, colors)):
            ax.add_patch(
                FancyBboxPatch(
                    (0.08 + i * 0.46, 0.88),
                    0.40,
                    0.18,
                    boxstyle="round,pad=0.02,rounding_size=0.04",
                    facecolor="#fffdf8",
                    edgecolor=c,
                    lw=1.4,
                    zorder=2,
                )
            )
            ax.text(0.28 + i * 0.46, 0.97, lab, ha="center", va="center", color=c, fontsize=10, fontweight="600", zorder=3)

    fig.suptitle("要么砍空间，要么砍带宽/帧率——两只眼总得付账", color=INK, fontsize=13, y=1.02)
    save_fig(fig, "ch04_full_vs_half.png")


def plot_ppd_align():
    """图 4-4：与投影模型同一口径——7680 全景左右/上下怎么砍像素/度。"""
    use_style()
    modes = [
        ("单目", PANO_W, PANO_H, WAVE),
        ("左右 SBS", PANO_W / 2, PANO_H, WAVE),
        ("上下 TB", PANO_W, PANO_H / 2, TEAL),
    ]
    h_ppd = [ppd(w, COVER_H_DEG) for _, w, _, _ in modes]
    v_ppd = [ppd(h, COVER_V_DEG) for _, _, h, _ in modes]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), sharey=True)
    x = np.arange(len(modes))
    width = 0.55

    ax = axes[0]
    bars = ax.bar(x, h_ppd, width=width, color=[WAVE, WAVE, MUTED], zorder=3)
    bars[2].set_alpha(0.55)
    finish(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in modes])
    ax.set_ylabel("像素/度")
    ax.set_title("横向像素/度")
    ax.set_ylim(0, 26)
    for i, v in enumerate(h_ppd):
        ax.text(i, v + 0.7, f"{v:.3f}", ha="center", color=INK, fontsize=10)
    ax.annotate("左右砍这里", xy=(1, h_ppd[1]), xytext=(1.35, 16),
                arrowprops=dict(arrowstyle="->", color=WAVE), color=WAVE, fontsize=10)

    ax = axes[1]
    bars = ax.bar(x, v_ppd, width=width, color=[TEAL, MUTED, TEAL], zorder=3)
    bars[1].set_alpha(0.55)
    finish(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in modes])
    ax.set_title("纵向像素/度")
    for i, v in enumerate(v_ppd):
        ax.text(i, v + 0.7, f"{v:.3f}", ha="center", color=INK, fontsize=10)
    ax.annotate("上下砍这里", xy=(2, v_ppd[2]), xytext=(1.1, 16),
                arrowprops=dict(arrowstyle="->", color=TEAL), color=TEAL, fontsize=10)

    fig.suptitle("7680×3840 · 360°×180°：左右砍横向，上下砍纵向", color=INK, fontsize=13, y=1.02)
    save_fig(fig, "ch04_ppd_align.png")


def plot_mine():
    """改这里：只重画这一张。"""
    use_style()
    eye_w, eye_h = eye_size(MY_SRC_W, MY_SRC_H, MY_PACK)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))

    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.axis("off")
    mode = {"sbs_half": "sbs", "tb_half": "tb", "full_dual": "dual_pair"}[MY_PACK]
    draw_frame(
        ax,
        0.08,
        0.18,
        0.84,
        0.72,
        f"{pack_label(MY_PACK)} · 标称 {MY_SRC_W}×{MY_SRC_H}",
        left_label=f"左\n{int(eye_w)}×{int(eye_h)}" if MY_PACK != "tb_half" else None,
        right_label=f"右\n{int(eye_w)}×{int(eye_h)}" if MY_PACK != "tb_half" else None,
        top_label=f"上 · {int(eye_w)}×{int(eye_h)}" if MY_PACK == "tb_half" else None,
        bottom_label=f"下 · {int(eye_w)}×{int(eye_h)}" if MY_PACK == "tb_half" else None,
        mode=mode,
    )
    ax.text(
        0.5,
        0.05,
        f"单眼有效 {int(eye_w)}×{int(eye_h)}",
        ha="center",
        color=WAVE if MY_PACK != "full_dual" else TEAL,
        fontsize=11,
        fontweight="600",
    )

    ax = axes[1]
    labels = ["标称宽", "单眼宽", "标称高", "单眼高"]
    vals = [MY_SRC_W, eye_w, MY_SRC_H, eye_h]
    colors = [MUTED, WAVE, MUTED, TEAL]
    xs = np.arange(len(labels))
    ax.bar(xs, vals, color=colors, width=0.6, zorder=3)
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("像素")
    ax.set_title("标称 vs 单眼")
    ymax = max(vals) * 1.2
    ax.set_ylim(0, ymax)
    for x, v in zip(xs, vals):
        ax.text(x, v + ymax * 0.03, f"{int(v)}", ha="center", color=INK, fontsize=10)

    save_fig(fig, "ch04_my_pack.png")
    print(
        f"你的图：{pack_label(MY_PACK)}，标称 {MY_SRC_W}×{MY_SRC_H} → 单眼 {int(eye_w)}×{int(eye_h)}"
    )


def self_check():
    # 半宽 SBS：宽砍半，高不动
    w, h = eye_size(PLANE_W, PLANE_H, "sbs_half")
    if not np.isclose(w, PLANE_W / 2) or not np.isclose(h, PLANE_H):
        raise SystemExit("半宽 SBS 单眼应为 1920×2160")

    # 半高 TB：高砍半，宽不动
    w, h = eye_size(PLANE_W, PLANE_H, "tb_half")
    if not np.isclose(w, PLANE_W) or not np.isclose(h, PLANE_H / 2):
        raise SystemExit("半高 TB 单眼应为 3840×1080")

    # 全宽双目：不砍空间
    w, h = eye_size(PLANE_W, PLANE_H, "full_dual")
    if not np.isclose(w, PLANE_W) or not np.isclose(h, PLANE_H):
        raise SystemExit("全宽双目单眼应保持 3840×2160")

    # 与投影模型同一口径：7680 左右 / 上下
    eye_w, eye_h = eye_size(PANO_W, PANO_H, "sbs_half")
    h_ppd = ppd(eye_w, COVER_H_DEG)
    v_ppd = ppd(eye_h, COVER_V_DEG)
    if not np.isclose(h_ppd, 10.666666666666666):
        raise SystemExit("左右 SBS 横向像素/度应为 3840/360 ≈ 10.666…")
    if not np.isclose(v_ppd, 21.333333333333332):
        raise SystemExit("左右 SBS 纵向像素/度应保持 3840/180 ≈ 21.333…")

    eye_w, eye_h = eye_size(PANO_W, PANO_H, "tb_half")
    h_ppd = ppd(eye_w, COVER_H_DEG)
    v_ppd = ppd(eye_h, COVER_V_DEG)
    if not np.isclose(h_ppd, 21.333333333333332):
        raise SystemExit("上下 TB 横向像素/度应保持 7680/360 ≈ 21.333…")
    if not np.isclose(v_ppd, 10.666666666666666):
        raise SystemExit("上下 TB 纵向像素/度应为 1920/180 ≈ 10.666…")

    # 公式口径：参与宽度 / 参与高度
    assert eye_size(7680, 3840, "sbs_half")[0] == 7680 / 2
    assert eye_size(7680, 3840, "tb_half")[1] == 3840 / 2

    print("自检通过")


def main():
    use_style()
    plot_half_cut()
    plot_nominal_table()
    plot_full_vs_half()
    plot_ppd_align()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
