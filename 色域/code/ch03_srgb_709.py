"""第 3 篇：sRGB 与 Rec.709 · 默认的小盒子。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch03_srgb_709.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch03_srgb_709.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch03_my_srgb.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch03_my_srgb.png。课文对照图不看这些开关。
# 试探点：改坐标，看它落在 sRGB 三角内还是外。
MY_MARK_X = 0.45
MY_MARK_Y = 0.40
# 是否在「我的图」上叠 Display P3，方便对照下一篇会学的更大盒子
MY_SHOW_P3 = False
# 传递曲线对比图用的示意输入（0～1），只影响 ch03_my_srgb.png 上的竖线标注
MY_CODE_VALUE = 0.18
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 专题锁定：sRGB / Rec.709 共用同一套原色与 D65 白点
SRGB_R = (0.64, 0.33)
SRGB_G = (0.30, 0.60)
SRGB_B = (0.15, 0.06)
D65 = (0.3127, 0.3290)

SRGB = {
    "name": "sRGB / Rec.709",
    "R": SRGB_R,
    "G": SRGB_G,
    "B": SRGB_B,
    "color": WAVE,
}
P3 = {
    "name": "Display P3",
    "R": (0.680, 0.320),
    "G": (0.265, 0.690),
    "B": (0.150, 0.060),
    "color": TEAL,
}

# 与第 2 篇同一套近似光谱轨迹，形状可认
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


def primaries_xy(space):
    r, g, b = space["R"], space["G"], space["B"]
    return np.array([r, g, b, r], dtype=float)


def triangle_area(space):
    r, g, b = space["R"], space["G"], space["B"]
    return 0.5 * abs(
        (r[0] * (g[1] - b[1]) + g[0] * (b[1] - r[1]) + b[0] * (r[1] - g[1]))
    )


def horseshoe_polygon():
    return np.vstack([SPECTRAL_LOCUS, SPECTRAL_LOCUS[0]])


def locus_area():
    poly = SPECTRAL_LOCUS
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def point_in_triangle(px, py, space):
    ax, ay = space["R"]
    bx, by = space["G"]
    cx, cy = space["B"]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(denom) < 1e-15:
        return False
    w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
    w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
    w3 = 1.0 - w1 - w2
    return w1 >= -1e-9 and w2 >= -1e-9 and w3 >= -1e-9


def srgb_eotf(v):
    """sRGB 电光转换（显示侧）：编码值 v ∈ [0,1] → 相对线性光。"""
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    small = v <= 0.04045
    out[small] = v[small] / 12.92
    out[~small] = ((v[~small] + 0.055) / 1.055) ** 2.4
    return out


def rec709_eotf(v):
    """Rec.709 常用显示侧近似：纯 gamma 2.4（BT.1886 简化，忽略黑电平）。

    编码侧 OETF 与 sRGB 分段不同；本篇用显示侧曲线对照「亮暗台阶怎么弯」。
    """
    v = np.asarray(v, dtype=float)
    return np.clip(v, 0.0, 1.0) ** 2.4


def self_check():
    """锁住原色、白点、覆盖占比量级，以及两条传递曲线的关键差异。"""
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert D65 == (0.3127, 0.3290)

    # 白点与三个原色顶点都在三角内（顶点在边界上）
    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(*SRGB_R, SRGB)
    assert point_in_triangle(*SRGB_G, SRGB)
    assert point_in_triangle(*SRGB_B, SRGB)

    # 很饱和的绿应出界
    assert not point_in_triangle(0.05, 0.80, SRGB)

    a_s = triangle_area(SRGB)
    a_h = locus_area()
    pct = 100.0 * a_s / a_h
    # 本篇近似马蹄上，sRGB 大约占三成多；锁一个宽松区间防误改原色
    assert 30.0 < pct < 40.0, f"意外的覆盖占比 {pct:.1f}%"

    # 中灰：同量级（差小于约 0.04）；暗部差值相对中灰更「显眼」于读数
    mid = float(srgb_eotf(0.5))
    mid709 = float(rec709_eotf(0.5))
    assert 0.15 < mid < 0.25 and 0.15 < mid709 < 0.25
    assert abs(mid - mid709) < 0.04
    dark_s = float(srgb_eotf(0.05))
    dark_7 = float(rec709_eotf(0.05))
    assert abs(dark_s - dark_7) > 1e-4
    # 相对差值：暗部相对误差应大于中灰相对误差（说明「暗部更敏感」）
    assert abs(dark_s - dark_7) / max(dark_s, dark_7) > abs(mid - mid709) / max(mid, mid709)

    # 线性段：很小的编码值，sRGB 用 /12.92
    assert abs(float(srgb_eotf(0.02)) - 0.02 / 12.92) < 1e-12

    print(f"sRGB 三角面积 ≈ {a_s:.5f}")
    print(f"马蹄近似面积 ≈ {a_h:.5f}")
    print(f"平面覆盖占比（示意）≈ {pct:.1f}%")
    print(f"sRGB EOTF(0.18) ≈ {float(srgb_eotf(0.18)):.4f}")
    print(f"Rec.709≈γ2.4(0.18) ≈ {float(rec709_eotf(0.18)):.4f}")
    print("自检通过")


def _setup_xy_axes(ax, title):
    ax.set_xlim(-0.02, 0.82)
    ax.set_ylim(-0.02, 0.92)
    ax.set_aspect("equal")
    ax.set_xlabel("x（CIE 1931）")
    ax.set_ylabel("y（CIE 1931）")
    ax.set_title(title, color=INK)
    ax.plot([0, 1], [1, 0], color="#e3d9c8", lw=0.9, ls="--", zorder=0)
    finish(ax)


def _draw_horseshoe(ax, fill=True):
    locus = SPECTRAL_LOCUS
    if fill:
        ax.add_patch(
            Polygon(
                horseshoe_polygon(),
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
    ax.plot(D65[0], D65[1], "o", color=INK, ms=7, zorder=5)
    ax.text(D65[0] + 0.02, D65[1] - 0.04, "D65", fontsize=10, color=INK)


def _draw_srgb_triangle(ax, fill_alpha=0.18, lw=2.0):
    pts = primaries_xy(SRGB)
    ax.plot(pts[:, 0], pts[:, 1], color=WAVE, lw=lw, zorder=4, label="sRGB / Rec.709")
    ax.fill(pts[:, 0], pts[:, 1], color=WAVE, alpha=fill_alpha, zorder=2)
    labels = {
        "R": (0.02, 0.02, "R (0.64, 0.33)"),
        "G": (-0.02, 0.03, "G (0.30, 0.60)"),
        "B": (0.02, -0.05, "B (0.15, 0.06)"),
    }
    for key in ("R", "G", "B"):
        x, y = SRGB[key]
        dx, dy, text = labels[key]
        ax.plot(x, y, "o", color=WAVE, ms=7, zorder=5)
        ax.text(x + dx, y + dy, text, fontsize=9, color=WAVE)


def plot_srgb_box():
    """图 3-1：马蹄里的 sRGB/709 小三角，标死原色与 D65。"""
    fig, ax = plt.subplots(figsize=(7.4, 7.5), layout="constrained")
    _setup_xy_axes(ax, "默认的小盒子：sRGB / Rec.709 原色三角")
    _draw_horseshoe(ax, fill=True)
    _draw_srgb_triangle(ax)
    ax.text(
        0.02,
        -0.08,
        "三角 = 网页与多数消费级屏承诺的色度范围。白点 D65 (0.3127, 0.3290) 落在三角内部。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    ax.legend(loc="upper right", frameon=False)
    save_fig(fig, "ch03_srgb_box.png")


def plot_coverage():
    """图 3-2：小盒子相对马蹄的平面覆盖占比（示意）。"""
    a_s = triangle_area(SRGB)
    a_h = locus_area()
    pct = 100.0 * a_s / a_h

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.2, 1]},
    )

    ax = axes[0]
    _setup_xy_axes(ax, "小三角嵌在马蹄里")
    _draw_horseshoe(ax, fill=True)
    _draw_srgb_triangle(ax, fill_alpha=0.22, lw=2.0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    ax = axes[1]
    names = ["马蹄\n（可见色度）", "sRGB\n三角"]
    values = [100.0, pct]
    colors = ["#d9d0c2", WAVE]
    bars = ax.bar(names, values, color=colors, width=0.55, zorder=3)
    ax.set_ylabel("相对本篇马蹄近似面积（%）")
    ax.set_ylim(0, 115)
    ax.set_title("平面覆盖占比（示意）")
    for rect, val in zip(bars, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=13,
            color=INK,
        )
    finish(ax)
    ax.text(
        0.5,
        -0.22,
        f"本篇近似马蹄上，sRGB ≈ {pct:.0f}%。\n"
        "行业常说「大约三分之一可见色」——\n"
        "指的是平面面积量级，不是「看起来鲜了三成」。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch03_coverage.png")


def plot_transfer():
    """图 3-3：sRGB 与 Rec.709（显示侧近似）传递曲线对照。"""
    v = np.linspace(0.0, 1.0, 400)
    ys = srgb_eotf(v)
    y7 = rec709_eotf(v)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), layout="constrained")

    ax = axes[0]
    ax.plot(v, ys, color=WAVE, lw=2.4, label="sRGB EOTF（分段）")
    ax.plot(v, y7, color=TEAL, lw=2.2, ls="--", label="Rec.709 显示 ≈ γ2.4")
    ax.plot(v, v, color=MUTED, lw=1.0, ls=":", label="线性（参考）")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("编码值（文件/信号里的 0～1）")
    ax.set_ylabel("相对线性光")
    ax.set_title("全范围：原色相同，曲线略异")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    ax = axes[1]
    mask = v <= 0.2
    ax.plot(v[mask], ys[mask], color=WAVE, lw=2.4, label="sRGB")
    ax.plot(v[mask], y7[mask], color=TEAL, lw=2.2, ls="--", label="Rec.709 ≈ γ2.4")
    # 标出 sRGB 线性段分界 0.04045
    ax.axvline(0.04045, color=MUTED, lw=0.9, ls=":")
    ax.text(0.045, 0.002, "sRGB 线性段\n分界 ≈ 0.04045", fontsize=8, color=MUTED)
    ax.set_xlim(0, 0.2)
    ax.set_ylim(0, 0.03)
    ax.set_xlabel("编码值（暗部放大）")
    ax.set_ylabel("相对线性光")
    ax.set_title("暗部：差别更明显")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.text(
        0.5,
        -0.22,
        "Rec.709 与 sRGB 共用同一套原色，却不是「曲线也完全一样」。\n"
        "网页默认按 sRGB；高清电视链路常按 709。混标会让暗部发灰或发闷。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch03_transfer.png")


def plot_where_used():
    """图 3-4：小盒子出现在哪些日常场景（示意卡片）。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("谁在用这个默认小盒子？", color=INK, pad=8)

    cards = [
        (0.4, 2.2, "网页 / CSS", "未写色彩空间时，\n浏览器常当 sRGB"),
        (3.5, 2.2, "消费级显示器", "多数笔记本、办公屏\n接近 sRGB 三角"),
        (6.6, 2.2, "高清视频", "Rec.709：广播与\n多数 HD 成片约定"),
    ]
    for x, y, title, body in cards:
        ax.add_patch(
            Polygon(
                [[x, y], [x + 2.8, y], [x + 2.8, y + 1.7], [x, y + 1.7]],
                closed=True,
                facecolor="#fffdf8",
                edgecolor=WAVE,
                lw=1.6,
                zorder=2,
            )
        )
        ax.text(x + 1.4, y + 1.35, title, ha="center", va="center", fontsize=13, color=WAVE, fontweight="600")
        ax.text(x + 1.4, y + 0.65, body, ha="center", va="center", fontsize=10, color=INK, linespacing=1.4)

    ax.text(
        5.0,
        0.7,
        "原色三角同一套 → 色域边界一样大。\n"
        "传递曲线略不同 → 同数字在暗部可以略有亮暗差。\n"
        "口语说「709」或「sRGB」时，先确认对方谈的是盒子还是整条菜谱。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.5,
    )
    save_fig(fig, "ch03_where_used.png")


def plot_mine():
    """改这里：试探点 + 可选 P3 + 编码值在两条曲线上的读数。"""
    code = float(np.clip(MY_CODE_VALUE, 0.0, 1.0))
    inside = point_in_triangle(MY_MARK_X, MY_MARK_Y, SRGB)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )

    ax = axes[0]
    _setup_xy_axes(ax, f"改这里：试探 ({MY_MARK_X:.3f}, {MY_MARK_Y:.3f})")
    _draw_horseshoe(ax, fill=True)
    _draw_srgb_triangle(ax, fill_alpha=0.16, lw=1.8)
    if MY_SHOW_P3:
        pts = primaries_xy(P3)
        ax.plot(pts[:, 0], pts[:, 1], color=TEAL, lw=1.6, zorder=4, label="Display P3")
        ax.fill(pts[:, 0], pts[:, 1], color=TEAL, alpha=0.08, zorder=2)
    ax.plot(MY_MARK_X, MY_MARK_Y, "*", color=WAVE, ms=16, zorder=6)
    ax.text(MY_MARK_X + 0.02, MY_MARK_Y + 0.02, "试探点", color=WAVE, fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    verdict = "sRGB：在内" if inside else "sRGB：在外"
    if MY_SHOW_P3:
        pin = point_in_triangle(MY_MARK_X, MY_MARK_Y, P3)
        verdict += "　P3：" + ("在内" if pin else "在外")
    ax.text(0.02, -0.08, verdict, transform=ax.transAxes, ha="left", va="top", fontsize=11, color=INK)

    ax = axes[1]
    v = np.linspace(0.0, 1.0, 300)
    ax.plot(v, srgb_eotf(v), color=WAVE, lw=2.2, label="sRGB")
    ax.plot(v, rec709_eotf(v), color=TEAL, lw=2.0, ls="--", label="Rec.709 ≈ γ2.4")
    ys = float(srgb_eotf(code))
    y7 = float(rec709_eotf(code))
    ax.axvline(code, color=MUTED, lw=1.0, ls=":")
    ax.plot([code], [ys], "o", color=WAVE, ms=8)
    ax.plot([code], [y7], "o", color=TEAL, ms=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("编码值")
    ax.set_ylabel("相对线性光")
    ax.set_title(f"改这里：编码值 = {code:.2f}")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)
    ax.text(
        0.02,
        -0.14,
        f"sRGB → {ys:.4f}　　Rec.709≈γ2.4 → {y7:.4f}　　差 = {ys - y7:+.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color=INK,
    )
    save_fig(fig, "ch03_my_srgb.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_srgb_box()
    plot_coverage()
    plot_transfer()
    plot_where_used()
    plot_mine()
    print("第 3 篇配图已生成。")


if __name__ == "__main__":
    main()
