"""第 6 篇：白点与传递曲线 · 六个数字定一个空间。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch06_white_transfer.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch06_white_transfer.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch06_my_transfer.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch06_my_transfer.png。课文对照图不看这些开关。
# 编码值（0～1）：在三条曲线上读相对线性光
MY_CODE_VALUE = 0.50
# 解码时假设的曲线："linear" | "gamma22" | "srgb"
# 文件按 sRGB 编码、你却用别的曲线解 → 看灰阶怎么歪
MY_DECODE_AS = "gamma22"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 专题锁定：以 sRGB 原色作「六个数字」示例；白点 D65
SRGB_R = (0.64, 0.33)
SRGB_G = (0.30, 0.60)
SRGB_B = (0.15, 0.06)
D65 = (0.3127, 0.3290)

SPECTRAL_LOCUS = np.array(
    [
        [0.1741, 0.0050],
        [0.1726, 0.0101],
        [0.1689, 0.0140],
        [0.1601, 0.0170],
        [0.1461, 0.0246],
        [0.1355, 0.0399],
        [0.1241, 0.0578],
        [0.1096, 0.0868],
        [0.0913, 0.1327],
        [0.0687, 0.2007],
        [0.0454, 0.2949],
        [0.0235, 0.4127],
        [0.0082, 0.5384],
        [0.0039, 0.6548],
        [0.0139, 0.7502],
        [0.0389, 0.8120],
        [0.0743, 0.8338],
        [0.1142, 0.8262],
        [0.1547, 0.8059],
        [0.1929, 0.7816],
        [0.2296, 0.7543],
        [0.2658, 0.7243],
        [0.3016, 0.6923],
        [0.3373, 0.6589],
        [0.3731, 0.6245],
        [0.4087, 0.5896],
        [0.4441, 0.5547],
        [0.4788, 0.5202],
        [0.5125, 0.4866],
        [0.5448, 0.4544],
        [0.5752, 0.4242],
        [0.6029, 0.3965],
        [0.6270, 0.3725],
        [0.6482, 0.3514],
        [0.6658, 0.3340],
        [0.6801, 0.3197],
        [0.6915, 0.3083],
        [0.7006, 0.2993],
        [0.7079, 0.2920],
        [0.7140, 0.2860],
        [0.7190, 0.2809],
        [0.7230, 0.2769],
        [0.7260, 0.2740],
        [0.7300, 0.2700],
        [0.7347, 0.2653],
    ]
)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def linear_eotf(v):
    """线性：编码值直接当相对线性光（文件几乎从不这么存 8 位图）。"""
    return np.clip(np.asarray(v, dtype=float), 0.0, 1.0)


def gamma22_eotf(v):
    """口语里的「差不多 gamma 2.2」：L = v^2.2。"""
    v = np.clip(np.asarray(v, dtype=float), 0.0, 1.0)
    return v**2.2


def srgb_eotf(v):
    """sRGB 显示侧（EOTF）：分段。"""
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    small = v <= 0.04045
    out[small] = v[small] / 12.92
    out[~small] = ((v[~small] + 0.055) / 1.055) ** 2.4
    return out


def srgb_oetf(L):
    """sRGB 编码侧（OETF）：线性光 → 编码值。与 EOTF 互逆。"""
    L = np.asarray(L, dtype=float)
    out = np.empty_like(L)
    small = L <= 0.0031308
    out[small] = 12.92 * L[small]
    out[~small] = 1.055 * np.power(L[~small], 1.0 / 2.4) - 0.055
    return out


def decode(v, kind):
    kind = kind.lower().strip()
    if kind == "linear":
        return linear_eotf(v)
    if kind in ("gamma22", "gamma", "g22", "2.2"):
        return gamma22_eotf(v)
    if kind in ("srgb", "srgb_eotf"):
        return srgb_eotf(v)
    raise ValueError(f"未知曲线标签: {kind}")


def self_check():
    """锁住 D65、原色示例、三条曲线关键点，以及 sRGB 编解码互逆。"""
    assert D65 == (0.3127, 0.3290)
    assert SRGB_R == (0.64, 0.33)
    assert SRGB_G == (0.30, 0.60)
    assert SRGB_B == (0.15, 0.06)

    # 线性：中点就是 0.5
    assert abs(float(linear_eotf(0.5)) - 0.5) < 1e-12

    # gamma 2.2：0.5^2.2 ≈ 0.217（比线性暗）
    g = float(gamma22_eotf(0.5))
    assert 0.20 < g < 0.23, f"意外的 γ2.2(0.5)={g}"

    # sRGB：暗部线性段
    assert abs(float(srgb_eotf(0.02)) - 0.02 / 12.92) < 1e-12
    # 中灰附近：sRGB 与 γ2.2 同量级，但不是同一个数
    mid_s = float(srgb_eotf(0.5))
    mid_g = float(gamma22_eotf(0.5))
    assert 0.20 < mid_s < 0.23
    assert abs(mid_s - mid_g) > 1e-4  # 「≈2.2」≠ 精确 sRGB

    # 编解码互逆（几个抽样点）
    for L in (0.0, 0.001, 0.01, 0.18, 0.5, 0.8, 1.0):
        v = float(srgb_oetf(L))
        back = float(srgb_eotf(v))
        assert abs(back - L) < 1e-10, f"互逆失败 L={L} → {v} → {back}"

    # 「标错曲线」：sRGB 编码的中灰，用线性解会明显偏亮
    v_mid = float(srgb_oetf(0.18))  # 常见参考中灰附近的线性光 0.18
    wrong_linear = float(linear_eotf(v_mid))
    right = float(srgb_eotf(v_mid))
    assert wrong_linear > right * 1.5  # 用线性硬解会抬得太亮

    print(f"D65 = {D65}")
    print(f"示例原色 R/G/B = {SRGB_R} / {SRGB_G} / {SRGB_B}")
    print(f"linear(0.5) = {float(linear_eotf(0.5)):.4f}")
    print(f"γ2.2(0.5)   = {mid_g:.4f}")
    print(f"sRGB(0.5)   = {mid_s:.4f}")
    print(f"sRGB OETF(0.18) ≈ {v_mid:.4f} → EOTF ≈ {right:.4f}")
    print("自检通过")


def plot_six_numbers():
    """图 6-1：六个数字 + 白点 + 曲线 = 一个色彩空间。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.4), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("六个数字定边界，再加白点与曲线才成「空间」", color=INK, pad=10)

    # 左：三原色六个数
    boxes = [
        (0.4, 3.6, "红 R", "x=0.64\ny=0.33", WAVE),
        (2.5, 3.6, "绿 G", "x=0.30\ny=0.60", TEAL),
        (4.6, 3.6, "蓝 B", "x=0.15\ny=0.06", "#3d5a80"),
    ]
    for x, y, title, body, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                1.8,
                2.0,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor="#fffdf8",
                edgecolor=color,
                lw=1.8,
                zorder=2,
            )
        )
        ax.text(x + 0.9, y + 1.55, title, ha="center", va="center", fontsize=13, color=color, fontweight="600")
        ax.text(x + 0.9, y + 0.75, body, ha="center", va="center", fontsize=12, color=INK, linespacing=1.45)

    ax.text(3.4, 3.15, "六个数字（三原色 × 各一对 xy）→ 色域三角", ha="center", fontsize=11, color=MUTED)

    # 中：白点
    ax.add_patch(
        FancyBboxPatch(
            (7.0, 3.6),
            2.2,
            2.0,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor="#fffdf8",
            edgecolor=INK,
            lw=1.8,
            zorder=2,
        )
    )
    ax.text(8.1, 5.15, "白点", ha="center", fontsize=13, color=INK, fontweight="600")
    ax.text(8.1, 4.35, "D65", ha="center", fontsize=14, color=WAVE, fontweight="600")
    ax.text(8.1, 3.85, "(0.3127, 0.3290)", ha="center", fontsize=11, color=MUTED)

    # 右：曲线
    ax.add_patch(
        FancyBboxPatch(
            (9.5, 3.6),
            2.2,
            2.0,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor="#fffdf8",
            edgecolor=TEAL,
            lw=1.8,
            zorder=2,
        )
    )
    ax.text(10.6, 5.15, "传递曲线", ha="center", fontsize=13, color=TEAL, fontweight="600")
    ax.text(10.6, 4.25, "数字与光\n怎么弯", ha="center", fontsize=12, color=INK, linespacing=1.4)

    # 箭头与总结
    ax.annotate(
        "",
        xy=(6.85, 4.6),
        xytext=(6.5, 4.6),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
    )
    ax.annotate(
        "",
        xy=(9.35, 4.6),
        xytext=(9.2, 4.6),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
    )

    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.45),
            11.3,
            2.2,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor="#f3eee4",
            edgecolor="#e3d9c8",
            lw=1.2,
            zorder=1,
        )
    )
    ax.text(
        6.05,
        1.95,
        "色彩空间 ≈ 原色（六个 xy） + 白点 + 传递曲线",
        ha="center",
        va="center",
        fontsize=14,
        color=INK,
        fontweight="600",
    )
    ax.text(
        6.05,
        1.05,
        "只有三角 → 知道「能装哪些色度」。\n"
        "加上白点与曲线 → 才知道「数字 0～1 对应哪一盏白、哪一档亮」。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.5,
    )
    save_fig(fig, "ch06_six_numbers.png")


def plot_curves():
    """图 6-2：线性 / γ≈2.2 / sRGB 分段三条曲线。"""
    v = np.linspace(0.0, 1.0, 500)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), layout="constrained")

    ax = axes[0]
    ax.plot(v, linear_eotf(v), color=MUTED, lw=1.6, ls=":", label="线性 L = v")
    ax.plot(v, gamma22_eotf(v), color=TEAL, lw=2.2, ls="--", label="γ ≈ 2.2　L = v²·²")
    ax.plot(v, srgb_eotf(v), color=WAVE, lw=2.4, label="sRGB 分段 EOTF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("编码值 v（文件 / 信号里的 0～1）")
    ax.set_ylabel("相对线性光 L")
    ax.set_title("全范围：三条「数字→光」弯法")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    ax = axes[1]
    mask = v <= 0.25
    ax.plot(v[mask], linear_eotf(v[mask]), color=MUTED, lw=1.6, ls=":", label="线性")
    ax.plot(v[mask], gamma22_eotf(v[mask]), color=TEAL, lw=2.2, ls="--", label="γ ≈ 2.2")
    ax.plot(v[mask], srgb_eotf(v[mask]), color=WAVE, lw=2.4, label="sRGB")
    ax.axvline(0.04045, color=MUTED, lw=0.9, ls=":")
    ax.text(0.045, 0.018, "sRGB 线性段\n分界 ≈ 0.04045", fontsize=8, color=MUTED)
    ax.set_xlim(0, 0.25)
    ax.set_ylim(0, 0.05)
    ax.set_xlabel("编码值（暗部放大）")
    ax.set_ylabel("相对线性光")
    ax.set_title("暗部：线性抬得太猛；sRGB 有直线段")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.text(
        0.5,
        -0.22,
        "「γ≈2.2」是口语近似；sRGB 实际是分段（暗部直线 + 带偏移的 2.4 次幂）。\n"
        "线性光适合算矩阵；存 8 位图几乎总要弯一下，否则暗部台阶太糙。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch06_curves.png")


def _ramp_rgb(L):
    """把相对线性光排成一条灰阶条（0～1），返回 HxWx3。"""
    L = np.clip(np.asarray(L, dtype=float), 0.0, 1.0)
    # 显示到网页/PNG 仍要编码成近似 sRGB，否则预览软件再解一次会双重弯曲。
    # 这里：L 已是「我们要给人看的相对亮度」→ 用 sRGB OETF 写成像素。
    v = srgb_oetf(L)
    h = 56
    strip = np.tile(v[np.newaxis, :], (h, 1))
    return np.stack([strip, strip, strip], axis=-1)


def plot_wrong_curve():
    """图 6-3：同一段 sRGB 编码灰阶，用三种方式解 → 发灰 / 发黑 / 高光糊。"""
    # 造一段「按 sRGB 正确编码」的均匀线性光采样，再编码
    L_true = np.linspace(0.0, 1.0, 256)
    v_file = srgb_oetf(L_true)

    # 三种解码
    L_ok = srgb_eotf(v_file)  # 正确 → 应还原 L_true
    L_as_g22 = gamma22_eotf(v_file)  # 当 γ2.2 解
    L_as_lin = linear_eotf(v_file)  # 当线性解（最离谱）

    fig = plt.figure(figsize=(10.8, 6.6), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.0, 1.0, 1.35])

    rows = [
        (gs[0], L_ok, "正确：按 sRGB 解", "台阶均匀，暗部层次在", WAVE),
        (gs[1], L_as_g22, "标错：当成 γ≈2.2 解", "整体略偏；中段发闷或发灰感", TEAL),
        (gs[2], L_as_lin, "标错：当成线性解", "暗部抬亮发灰；高光挤糊", "#8b3a2a"),
    ]
    for slot, L, title, note, color in rows:
        ax = fig.add_subplot(slot)
        ax.imshow(_ramp_rgb(L), aspect="auto", extent=[0, 1, 0, 1])
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=11, color=color, labelpad=18)
        ax.text(1.01, 0.5, note, transform=ax.transAxes, ha="left", va="center", fontsize=10, color=MUTED)
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.4)

    ax = fig.add_subplot(gs[3])
    ax.plot(L_true, L_ok, color=WAVE, lw=2.4, label="正确 sRGB 解（应贴近 y=x）")
    ax.plot(L_true, L_as_g22, color=TEAL, lw=2.0, ls="--", label="误用 γ2.2 解")
    ax.plot(L_true, L_as_lin, color="#8b3a2a", lw=2.0, ls=":", label="误用线性解")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls="-", alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("本来该有的相对线性光（场景）")
    ax.set_ylabel("你解出来的相对线性光")
    ax.set_title("同一文件，三种标签 → 三条还原曲线")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.text(
        0.5,
        -0.28,
        "文件里的数字不变；只改「按哪条曲线理解」。\n"
        "线性硬解：中间灰被抬亮 → 发灰；亮部又挤在一起 → 高光糊。\n"
        "γ2.2 与 sRGB 接近但仍有偏差 → 画面发闷或轻微发灰。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    fig.suptitle("标错传递曲线：发灰 · 发黑 · 高光糊", color=INK, fontsize=14, y=1.02)
    save_fig(fig, "ch06_wrong_curve.png")


def plot_d65():
    """图 6-4：D65 白点钉在马蹄与 sRGB 三角内。"""
    fig, ax = plt.subplots(figsize=(7.2, 7.3), layout="constrained")
    ax.set_xlim(-0.02, 0.82)
    ax.set_ylim(-0.02, 0.92)
    ax.set_aspect("equal")
    ax.set_xlabel("x（CIE 1931）")
    ax.set_ylabel("y（CIE 1931）")
    ax.set_title("白点锁定：D65 = (0.3127, 0.3290)")
    ax.plot([0, 1], [1, 0], color="#e3d9c8", lw=0.9, ls="--", zorder=0)

    locus = SPECTRAL_LOCUS
    ax.add_patch(
        Polygon(
            np.vstack([locus, locus[0]]),
            closed=True,
            facecolor="#f3eee4",
            edgecolor="none",
            alpha=0.95,
            zorder=1,
        )
    )
    ax.plot(locus[:, 0], locus[:, 1], color=INK, lw=1.8, zorder=3)
    ax.plot(
        [locus[-1, 0], locus[0, 0]],
        [locus[-1, 1], locus[0, 1]],
        color="#6b4c9a",
        lw=2.0,
        zorder=3,
    )

    tri = np.array([SRGB_R, SRGB_G, SRGB_B, SRGB_R], dtype=float)
    ax.plot(tri[:, 0], tri[:, 1], color=WAVE, lw=2.0, zorder=4, label="sRGB / Rec.709 三角")
    ax.fill(tri[:, 0], tri[:, 1], color=WAVE, alpha=0.16, zorder=2)

    ax.plot(D65[0], D65[1], "o", color=INK, ms=10, zorder=6)
    ax.annotate(
        "D65\n(0.3127, 0.3290)",
        xy=D65,
        xytext=(D65[0] + 0.12, D65[1] - 0.12),
        fontsize=11,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
        linespacing=1.3,
    )
    ax.text(
        0.02,
        -0.08,
        "本专题默认：sRGB、Display P3、Rec.709、Rec.2020 都锁这盏白。\n"
        "「白」定了，R=G=B 拉满才知道往哪边靠。DCI-P3 另有白点，勿混称。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    ax.legend(loc="upper right", frameon=False)
    finish(ax)
    save_fig(fig, "ch06_d65.png")


def plot_mine():
    """改这里：选定编码值 + 解码曲线，对照三条曲线与灰条。"""
    code = float(np.clip(MY_CODE_VALUE, 0.0, 1.0))
    kind = MY_DECODE_AS

    L_lin = float(linear_eotf(code))
    L_g = float(gamma22_eotf(code))
    L_s = float(srgb_eotf(code))
    L_mine = float(decode(code, kind))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.0),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )

    ax = axes[0]
    v = np.linspace(0.0, 1.0, 400)
    ax.plot(v, linear_eotf(v), color=MUTED, lw=1.5, ls=":", label="线性")
    ax.plot(v, gamma22_eotf(v), color=TEAL, lw=2.0, ls="--", label="γ ≈ 2.2")
    ax.plot(v, srgb_eotf(v), color=WAVE, lw=2.3, label="sRGB")
    ax.axvline(code, color=MUTED, lw=1.0, ls=":")
    ax.plot([code], [L_lin], "o", color=MUTED, ms=7)
    ax.plot([code], [L_g], "o", color=TEAL, ms=7)
    ax.plot([code], [L_s], "o", color=WAVE, ms=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("编码值 v")
    ax.set_ylabel("相对线性光 L")
    ax.set_title(f"改这里：v = {code:.2f}")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"你选的解码：{kind}")

    # 三条小灰条：同一 v，三种理解
    labels = [
        (0.72, "线性解", L_lin, MUTED),
        (0.48, "γ2.2 解", L_g, TEAL),
        (0.24, "sRGB 解", L_s, WAVE),
    ]
    for y0, name, L, color in labels:
        strip = _ramp_rgb(np.full(180, L))
        ax.imshow(strip, extent=[0.08, 0.92, y0, y0 + 0.14], aspect="auto", zorder=2)
        ax.text(0.5, y0 + 0.155, f"{name} → L={L:.4f}", ha="center", va="bottom", fontsize=11, color=color)

    ax.text(
        0.5,
        0.08,
        f"当前 MY_DECODE_AS = 「{kind}」→ L = {L_mine:.4f}\n"
        "若文件本是 sRGB，却用线性 / γ2.2 解，灰条亮度就会偏。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch06_my_transfer.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_six_numbers()
    plot_curves()
    plot_wrong_curve()
    plot_d65()
    plot_mine()
    print("第 6 篇配图已生成。")


if __name__ == "__main__":
    main()
