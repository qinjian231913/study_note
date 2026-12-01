"""第 3 篇：片源包装——左右、上下、交错、双轨。

在「3D视频」文件夹里运行：

    MPLCONFIGDIR=.mpl-cache .venv/Scripts/python code/ch03_packing.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch03_my_pack.png。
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
# 只影响 ch03_my_pack.png。课文图始终用固定参数。
MY_PACK = "sbs_half"  # "sbs_half" | "sbs_full" | "tb" | "row" | "col" | "dual"
MY_SWAP_LR = False  # True = 故意左右对调（模拟播放器拆反）
MY_HALF_SCALE = True  # 半宽/半高时是否画出「压扁再拉伸」的糊感示意
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定：假想单眼画布
EYE_W = 160
EYE_H = 120
PACK_MODES = ("sbs_half", "sbs_full", "tb", "row", "col", "dual")


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_eye(side="L", w=EYE_W, h=EYE_H):
    """画一只假眼睛画面：渐变底 + 前景圆 + 远景小方块 + L/R 字母。

    左右眼故意水平错开前景圆，模拟视差，方便看出「拆对了还是拆反了」。
    """
    yy, xx = np.mgrid[0:h, 0:w]
    # 纸色偏暖的底
    img = np.ones((h, w, 3), dtype=float)
    img[:, :, 0] = 0.98 - 0.08 * (yy / max(h - 1, 1))
    img[:, :, 1] = 0.96 - 0.06 * (yy / max(h - 1, 1))
    img[:, :, 2] = 0.92 - 0.04 * (yy / max(h - 1, 1))

    # 远景小方块（视差小）
    far_shift = 4 if side == "L" else 0
    fx0, fy0 = 28 + far_shift, 22
    img[fy0 : fy0 + 18, fx0 : fx0 + 22] = np.array([0.55, 0.52, 0.46])

    # 近景圆（视差大）
    near_shift = 18 if side == "L" else 0
    cx, cy, r = 78 + near_shift, 68, 22
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    color = np.array([0.76, 0.30, 0.16]) if side == "L" else np.array([0.05, 0.42, 0.40])
    img[mask] = color

    # 中心十字（便于对齐）
    img[cy - 1 : cy + 2, cx - 10 : cx + 11] = 0.12
    img[cy - 10 : cy + 11, cx - 1 : cx + 2] = 0.12
    return img


def pack_frame(mode, left, right):
    """按包装模式把左右眼合成一帧（或返回两路）。

    返回 (packed_or_list, label, note)
    """
    h, w = left.shape[:2]
    if mode == "sbs_half":
        # 半宽 SBS：每眼横向压成一半再并排
        l2 = left[:, ::2, :]
        r2 = right[:, ::2, :]
        packed = np.concatenate([l2, r2], axis=1)
        return packed, "半宽 Side-by-Side", "总宽 = 单眼宽；每眼只剩一半横向像素"
    if mode == "sbs_full":
        packed = np.concatenate([left, right], axis=1)
        return packed, "全宽 Side-by-Side", "总宽 = 2 × 单眼宽；单眼分辨率不砍"
    if mode == "tb":
        # 半高 Top-Bottom：每眼纵向抽一半再上下叠
        l2 = left[::2, :, :]
        r2 = right[::2, :, :]
        packed = np.concatenate([l2, r2], axis=0)
        return packed, "Top-Bottom（半高）", "总高 = 单眼高；每眼只剩一半纵向像素"
    if mode == "row":
        packed = np.zeros_like(left)
        packed[0::2] = left[0::2]
        packed[1::2] = right[1::2]
        return packed, "行交错", "偶数行左眼、奇数行右眼（示意）"
    if mode == "col":
        packed = np.zeros_like(left)
        packed[:, 0::2] = left[:, 0::2]
        packed[:, 1::2] = right[:, 1::2]
        return packed, "列交错", "偶数列左眼、奇数列右眼（示意）"
    if mode == "dual":
        return (left, right), "双轨 / 独立文件", "两路各满分辨率，靠元数据声明谁是左谁是右"
    raise ValueError(f"未知包装模式: {mode}")


def unpack_eyes(mode, packed, swap=False):
    """从包装帧拆回左右眼（示意级，对应半宽/半高会先拉伸回原尺寸）。"""
    if mode == "dual":
        left, right = packed
    elif mode == "sbs_half":
        mid = packed.shape[1] // 2
        left = np.repeat(packed[:, :mid, :], 2, axis=1)
        right = np.repeat(packed[:, mid:, :], 2, axis=1)
    elif mode == "sbs_full":
        mid = packed.shape[1] // 2
        left, right = packed[:, :mid, :], packed[:, mid:, :]
    elif mode == "tb":
        mid = packed.shape[0] // 2
        left = np.repeat(packed[:mid, :, :], 2, axis=0)
        right = np.repeat(packed[mid:, :, :], 2, axis=0)
    elif mode == "row":
        left = packed.copy()
        right = packed.copy()
        left[1::2] = left[0::2]
        right[0::2] = right[1::2]
    elif mode == "col":
        left = packed.copy()
        right = packed.copy()
        left[:, 1::2] = left[:, 0::2]
        right[:, 0::2] = right[:, 1::2]
    else:
        raise ValueError(mode)
    if swap:
        left, right = right, left
    return left, right


def eye_size_after_pack(mode, eye_w=EYE_W, eye_h=EYE_H):
    """返回 (packed_w, packed_h, per_eye_w, per_eye_h, spatial_cut)。"""
    if mode == "sbs_half":
        return eye_w, eye_h, eye_w // 2, eye_h, "砍横向"
    if mode == "sbs_full":
        return eye_w * 2, eye_h, eye_w, eye_h, "不砍空间（占带宽）"
    if mode == "tb":
        return eye_w, eye_h, eye_w, eye_h // 2, "砍纵向"
    if mode == "row":
        return eye_w, eye_h, eye_w, eye_h // 2, "砍纵向（隔行）"
    if mode == "col":
        return eye_w, eye_h, eye_w // 2, eye_h, "砍横向（隔列）"
    if mode == "dual":
        return eye_w, eye_h, eye_w, eye_h, "不砍（两路独立）"
    raise ValueError(mode)


def _label_panel(ax, title, color=INK):
    ax.set_title(title, color=color, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#2a241c")
        spine.set_linewidth(0.8)


def plot_formats_overview():
    """四种常见包装：SBS、TB、行交错、双轨。"""
    use_style()
    left = make_eye("L")
    right = make_eye("R")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), layout="constrained")

    modes = [
        ("sbs_half", axes[0, 0]),
        ("tb", axes[0, 1]),
        ("row", axes[1, 0]),
        ("dual", axes[1, 1]),
    ]
    for mode, ax in modes:
        packed, title, note = pack_frame(mode, left, right)
        if mode == "dual":
            # 并排画两路
            gap = np.ones((EYE_H, 8, 3))
            show = np.concatenate([packed[0], gap, packed[1]], axis=1)
            ax.imshow(show, interpolation="nearest")
            ax.text(
                EYE_W / 2,
                -6,
                "左轨",
                ha="center",
                va="top",
                color=WAVE,
                fontsize=10,
                fontweight="bold",
                clip_on=False,
            )
            ax.text(
                EYE_W + 8 + EYE_W / 2,
                -6,
                "右轨",
                ha="center",
                va="top",
                color=TEAL,
                fontsize=10,
                fontweight="bold",
                clip_on=False,
            )
        else:
            ax.imshow(packed, interpolation="nearest")
            if mode == "sbs_half":
                ax.axvline(EYE_W / 2 - 0.5, color=INK, lw=1.2, ls=(0, (3, 2)))
                ax.text(EYE_W / 4, 8, "L", ha="center", color=WAVE, fontsize=14, fontweight="bold")
                ax.text(3 * EYE_W / 4, 8, "R", ha="center", color=TEAL, fontsize=14, fontweight="bold")
            elif mode == "tb":
                ax.axhline(EYE_H / 2 - 0.5, color=INK, lw=1.2, ls=(0, (3, 2)))
                ax.text(8, EYE_H / 4, "L", ha="left", va="center", color=WAVE, fontsize=14, fontweight="bold")
                ax.text(8, 3 * EYE_H / 4, "R", ha="left", va="center", color=TEAL, fontsize=14, fontweight="bold")
            elif mode == "row":
                ax.text(8, 14, "偶行 L / 奇行 R", ha="left", color=INK, fontsize=10)
        _label_panel(ax, f"{title}\n{note}")

    fig.suptitle("同一对左右眼，四种常见装法", color=INK, fontsize=13)
    save_fig(fig, "ch03_formats.png")


def plot_sbs_half_full():
    """半宽 SBS vs 全宽 SBS：单眼像素怎么砍。"""
    use_style()
    left = make_eye("L")
    right = make_eye("R")
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.6), layout="constrained")

    # 第一行：半宽
    half, _, _ = pack_frame("sbs_half", left, right)
    ul, ur = unpack_eyes("sbs_half", half, swap=False)
    axes[0, 0].imshow(half, interpolation="nearest")
    axes[0, 0].axvline(EYE_W / 2 - 0.5, color=INK, lw=1.2, ls=(0, (3, 2)))
    _label_panel(axes[0, 0], "半宽 SBS 包装帧\n宽=单眼宽，左右各一半")
    axes[0, 1].imshow(ul, interpolation="nearest")
    _label_panel(axes[0, 1], "拆出左眼（拉伸回原宽）\n横向细节变糊", WAVE)
    axes[0, 2].imshow(ur, interpolation="nearest")
    _label_panel(axes[0, 2], "拆出右眼（拉伸回原宽）\n横向细节变糊", TEAL)

    # 第二行：全宽
    full, _, _ = pack_frame("sbs_full", left, right)
    fl, fr = unpack_eyes("sbs_full", full, swap=False)
    axes[1, 0].imshow(full, interpolation="nearest")
    axes[1, 0].axvline(EYE_W - 0.5, color=INK, lw=1.2, ls=(0, (3, 2)))
    _label_panel(axes[1, 0], "全宽 SBS 包装帧\n宽=2×单眼宽")
    axes[1, 1].imshow(fl, interpolation="nearest")
    _label_panel(axes[1, 1], "拆出左眼\n横向像素不丢", WAVE)
    axes[1, 2].imshow(fr, interpolation="nearest")
    _label_panel(axes[1, 2], "拆出右眼\n横向像素不丢", TEAL)

    # 对照数字
    pw_h, ph_h, ew_h, eh_h, cut_h = eye_size_after_pack("sbs_half")
    pw_f, ph_f, ew_f, eh_f, cut_f = eye_size_after_pack("sbs_full")
    fig.suptitle(
        f"半宽：单眼 {ew_h}×{eh_h}（{cut_h}）｜全宽：单眼 {ew_f}×{eh_f}（{cut_f}）",
        color=INK,
        fontsize=13,
    )
    save_fig(fig, "ch03_sbs_half_full.png")


def plot_interlace_and_framepack():
    """行/列交错 + frame packing 示意。"""
    use_style()
    left = make_eye("L")
    right = make_eye("R")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), layout="constrained")

    row, _, _ = pack_frame("row", left, right)
    col, _, _ = pack_frame("col", left, right)

    axes[0].imshow(row, interpolation="nearest")
    # 放大左上角示意条纹
    axes[0].add_patch(Rectangle((4, 4), 40, 28, fill=False, edgecolor=WAVE, lw=1.5))
    _label_panel(axes[0], "行交错\n偶行左 / 奇行右")

    axes[1].imshow(col, interpolation="nearest")
    axes[1].add_patch(Rectangle((4, 4), 40, 28, fill=False, edgecolor=TEAL, lw=1.5))
    _label_panel(axes[1], "列交错\n偶列左 / 奇列右")

    # Frame packing：示意「一帧里上下或左右塞满，外加空白/填充」
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # 外框 = 传输帧
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 9.2, 6.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor="#fffdf8", edgecolor=INK, lw=1.6))
    ax.add_patch(Rectangle((0.8, 3.5), 8.4, 2.7, facecolor="#f3d6cc", edgecolor=WAVE, lw=1.4))
    ax.add_patch(Rectangle((0.8, 0.8), 8.4, 2.4, facecolor="#cfe4e2", edgecolor=TEAL, lw=1.4))
    ax.text(5, 4.85, "左眼有效区", ha="center", va="center", color=WAVE, fontsize=12, fontweight="bold")
    ax.text(5, 2.0, "右眼有效区", ha="center", va="center", color=TEAL, fontsize=12, fontweight="bold")
    ax.text(5, 3.35, "（中间可有填充行）", ha="center", va="center", color=MUTED, fontsize=9)
    ax.set_title("Frame packing 示意\n一帧里塞两眼 + 元数据定位", color=INK, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.suptitle("交错把两眼织进同一幅图；frame packing 用「整帧布局」描述两眼位置", color=INK, fontsize=12)
    save_fig(fig, "ch03_interlace.png")


def plot_wrong_unpack():
    """播放器拆错的三种典型花屏。"""
    use_style()
    left = make_eye("L")
    right = make_eye("R")
    packed, _, _ = pack_frame("sbs_half", left, right)

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.8), layout="constrained")

    # 正确
    ok_l, ok_r = unpack_eyes("sbs_half", packed, swap=False)
    axes[0, 0].imshow(ok_l, interpolation="nearest")
    _label_panel(axes[0, 0], "正确 · 左眼", WAVE)
    axes[0, 1].imshow(ok_r, interpolation="nearest")
    _label_panel(axes[0, 1], "正确 · 右眼", TEAL)
    axes[0, 2].axis("off")
    axes[0, 2].text(
        0.5,
        0.55,
        "对照口令\n\n近景圆：左偏右、右偏左\n字母色：左橙右青\n\n拆对了，立体才对；\n拆反了，深度会翻面。",
        ha="center",
        va="center",
        transform=axes[0, 2].transAxes,
        color=INK,
        fontsize=12,
    )

    # 左右反
    sw_l, sw_r = unpack_eyes("sbs_half", packed, swap=True)
    axes[1, 0].imshow(sw_l, interpolation="nearest")
    _label_panel(axes[1, 0], "错① 左右反\n送给左眼的其实是右图", WAVE)
    axes[1, 0].text(
        EYE_W / 2,
        EYE_H - 8,
        "深度会翻面",
        ha="center",
        color=WAVE,
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffdf8", edgecolor=WAVE),
    )

    # 半边糊：把 SBS 当普通 2D 全幅拉伸 → 一只眼里同时看见左右
    axes[1, 1].imshow(packed, interpolation="nearest", aspect="auto")
    _label_panel(axes[1, 1], "错② 当 2D 播 / 半边糊\n一只眼里同时看见左右", MUTED)

    # 半帧错位：拆 SBS 时切点偏了几个像素
    mid = packed.shape[1] // 2
    shift = 12
    bad_l = np.repeat(packed[:, shift : mid + shift, :], 2, axis=1)[:, :EYE_W]
    bad_r = np.repeat(
        np.concatenate([packed[:, mid + shift :, :], packed[:, :shift, :]], axis=1),
        2,
        axis=1,
    )[:, :EYE_W]
    # 左右混进同一只眼的边缘
    mix = bad_l.copy()
    mix[:, -20:] = bad_r[:, :20]
    axes[1, 2].imshow(mix, interpolation="nearest")
    _label_panel(axes[1, 2], "错③ 半帧错位\n中缝切偏，左右边缘串味", MUTED)

    fig.suptitle("播放器拆错时的三种典型花屏", color=INK, fontsize=13)
    save_fig(fig, "ch03_wrong_unpack.png")


def plot_my_pack():
    """改这里：按用户选择的包装画「包装帧 + 拆出的左右」。"""
    use_style()
    mode = MY_PACK if MY_PACK in PACK_MODES else "sbs_half"
    left = make_eye("L")
    right = make_eye("R")
    packed, title, note = pack_frame(mode, left, right)

    if mode == "dual":
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), layout="constrained")
        show_l, show_r = packed
        if MY_SWAP_LR:
            show_l, show_r = show_r, show_l
        axes[0].imshow(np.concatenate([packed[0], np.ones((EYE_H, 6, 3)), packed[1]], axis=1), interpolation="nearest")
        _label_panel(axes[0], f"包装：{title}")
        axes[1].imshow(show_l, interpolation="nearest")
        _label_panel(axes[1], "拆出 → 左眼显示", WAVE)
        axes[2].imshow(show_r, interpolation="nearest")
        _label_panel(axes[2], "拆出 → 右眼显示", TEAL)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), layout="constrained")
        axes[0].imshow(packed, interpolation="nearest")
        _label_panel(axes[0], f"包装：{title}")
        ul, ur = unpack_eyes(mode, packed, swap=MY_SWAP_LR)
        if mode in ("sbs_half", "tb") and not MY_HALF_SCALE:
            # 不拉伸，直接显示半分辨率块
            if mode == "sbs_half":
                mid = packed.shape[1] // 2
                ul = packed[:, :mid, :]
                ur = packed[:, mid:, :]
                if MY_SWAP_LR:
                    ul, ur = ur, ul
            else:
                mid = packed.shape[0] // 2
                ul = packed[:mid, :, :]
                ur = packed[mid:, :, :]
                if MY_SWAP_LR:
                    ul, ur = ur, ul
        axes[1].imshow(ul, interpolation="nearest")
        _label_panel(axes[1], "拆出 → 左眼显示", WAVE)
        axes[2].imshow(ur, interpolation="nearest")
        _label_panel(axes[2], "拆出 → 右眼显示", TEAL)

    pw, ph, ew, eh, cut = eye_size_after_pack(mode)
    swap_cn = "｜已左右对调" if MY_SWAP_LR else ""
    fig.suptitle(
        f"我的包装　{title}　包装约 {pw}×{ph}　单眼有效约 {ew}×{eh}（{cut}）{swap_cn}\n{note}",
        color=WAVE if MY_SWAP_LR else INK,
        fontsize=12,
    )
    save_fig(fig, "ch03_my_pack.png")


def self_check():
    """断言关键尺寸与拆包关系，打印「自检通过」。"""
    left = make_eye("L")
    right = make_eye("R")
    assert left.shape == (EYE_H, EYE_W, 3)
    assert right.shape == (EYE_H, EYE_W, 3)

    # 半宽 SBS：包装宽 = 单眼宽，高不变；拆回后宽高回到单眼
    half, _, _ = pack_frame("sbs_half", left, right)
    assert half.shape == (EYE_H, EYE_W, 3), "半宽 SBS 包装尺寸应为单眼宽高"
    ul, ur = unpack_eyes("sbs_half", half)
    assert ul.shape[1] == EYE_W and ur.shape[1] == EYE_W

    # 全宽 SBS：包装宽翻倍
    full, _, _ = pack_frame("sbs_full", left, right)
    assert full.shape == (EYE_H, EYE_W * 2, 3)
    fl, fr = unpack_eyes("sbs_full", full)
    assert fl.shape == left.shape and fr.shape == right.shape

    # TB：包装高 = 单眼高（半高叠），宽不变
    tb, _, _ = pack_frame("tb", left, right)
    assert tb.shape == (EYE_H, EYE_W, 3)

    # 尺寸表自洽
    pw, ph, ew, eh, cut = eye_size_after_pack("sbs_half")
    assert ew == EYE_W // 2 and eh == EYE_H and cut == "砍横向"
    pw, ph, ew, eh, cut = eye_size_after_pack("sbs_full")
    assert ew == EYE_W and eh == EYE_H and pw == EYE_W * 2
    pw, ph, ew, eh, cut = eye_size_after_pack("tb")
    assert eh == EYE_H // 2 and cut == "砍纵向"

    # 左右对调：swap 后左右互换
    a, b = unpack_eyes("sbs_full", full, swap=False)
    c, d = unpack_eyes("sbs_full", full, swap=True)
    assert np.allclose(a, d) and np.allclose(b, c)

    # 改这里的模式合法
    assert MY_PACK in PACK_MODES, f"MY_PACK 必须是 {PACK_MODES} 之一"

    print("自检通过")


def main():
    use_style()
    plot_formats_overview()
    plot_sbs_half_full()
    plot_interlace_and_framepack()
    plot_wrong_unpack()
    plot_my_pack()
    self_check()


if __name__ == "__main__":
    main()
