"""第 2 篇：马蹄形与三角形 · CIE 1931 xy 色度图入门。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch02_cie_diagram.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch02_cie_diagram.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch02_my_gamut.png；课文对照图按固定参数重画。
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
# 只影响 ch02_my_gamut.png。课文里的 sRGB / P3 / 2020 对照图不看这三个开关。
MY_SHOW_SRGB = True
MY_SHOW_P3 = True
MY_SHOW_2020 = False
MY_MARK_X = 0.45  # 试探点的 x（CIE 1931）
MY_MARK_Y = 0.40  # 试探点的 y
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 专题锁定的原色与白点（CIE 1931 xy）。正文、脚本、自检共用这一套。
SRGB = {
    "name": "sRGB",
    "R": (0.64, 0.33),
    "G": (0.30, 0.60),
    "B": (0.15, 0.06),
    "color": WAVE,
}
P3 = {
    "name": "Display P3",
    "R": (0.680, 0.320),
    "G": (0.265, 0.690),
    "B": (0.150, 0.060),
    "color": TEAL,
}
REC2020 = {
    "name": "Rec.2020",
    "R": (0.708, 0.292),
    "G": (0.170, 0.797),
    "B": (0.131, 0.046),
    "color": "#3d5a80",
}
D65 = (0.3127, 0.3290)

# 近似光谱轨迹折线（CIE 1931 xy）。不必塞完整表格，形状要认得出来。
# 点序：紫端 → 蓝 → 青绿 → 绿 → 黄 → 橙 → 红端。
SPECTRAL_LOCUS = np.array(
    [
        [0.1741, 0.0050],  # ~380 nm 紫
        [0.1726, 0.0101],
        [0.1689, 0.0140],
        [0.1601, 0.0170],
        [0.1461, 0.0246],  # ~430
        [0.1355, 0.0399],
        [0.1241, 0.0578],  # ~450
        [0.1096, 0.0868],
        [0.0913, 0.1327],  # ~470
        [0.0687, 0.2007],
        [0.0454, 0.2949],  # ~490
        [0.0235, 0.4127],
        [0.0082, 0.5384],  # ~500
        [0.0039, 0.6548],
        [0.0139, 0.7502],  # ~510
        [0.0389, 0.8120],
        [0.0743, 0.8338],  # ~520
        [0.1142, 0.8262],
        [0.1547, 0.8059],  # ~530
        [0.1929, 0.7816],
        [0.2296, 0.7543],  # ~540
        [0.2658, 0.7243],
        [0.3016, 0.6923],  # ~550
        [0.3373, 0.6589],
        [0.3731, 0.6245],  # ~560
        [0.4087, 0.5896],
        [0.4441, 0.5547],  # ~570
        [0.4788, 0.5202],
        [0.5125, 0.4866],  # ~580
        [0.5448, 0.4544],
        [0.5752, 0.4242],  # ~590
        [0.6029, 0.3965],
        [0.6270, 0.3725],  # ~600
        [0.6482, 0.3514],
        [0.6658, 0.3340],  # ~610
        [0.6801, 0.3197],
        [0.6915, 0.3083],  # ~620
        [0.7006, 0.2993],
        [0.7079, 0.2920],  # ~630
        [0.7140, 0.2860],
        [0.7190, 0.2809],  # ~640
        [0.7230, 0.2769],
        [0.7260, 0.2740],  # ~650
        [0.7300, 0.2700],
        [0.7347, 0.2653],  # ~700 nm 红
    ]
)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def primaries_xy(space):
    """返回 R→G→B→R 闭合折线。"""
    r, g, b = space["R"], space["G"], space["B"]
    return np.array([r, g, b, r], dtype=float)


def triangle_area(space):
    """平面三角形面积（鞋带公式的一半）。"""
    r, g, b = space["R"], space["G"], space["B"]
    return 0.5 * abs(
        (r[0] * (g[1] - b[1]) + g[0] * (b[1] - r[1]) + b[0] * (r[1] - g[1]))
    )


def point_in_triangle(px, py, space):
    """重心坐标：三点同侧则点在三角内（含边界）。"""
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


def xyz_to_xy(X, Y, Z):
    """XYZ → CIE 1931 xy。总和为 0 时约定落在原点旁。"""
    s = X + Y + Z
    if abs(s) < 1e-15:
        return 0.0, 0.0
    return X / s, Y / s


def horseshoe_polygon():
    """光谱轨迹 + 紫线，闭合成马蹄形多边形。"""
    purple = SPECTRAL_LOCUS[0]
    red = SPECTRAL_LOCUS[-1]
    # 轨迹本身 + 从红端回到紫端的紫线
    return np.vstack([SPECTRAL_LOCUS, [purple]])


def locus_area():
    """马蹄形近似面积（含紫线闭合）。用于示意「面积占比」，不是标准实验室数值。"""
    poly = horseshoe_polygon()[:-1]  # 去掉重复闭合点再算
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def self_check():
    """锁住本篇原色、白点、XYZ→xy，以及点是否在三角内。"""
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert P3["R"] == (0.680, 0.320)
    assert P3["G"] == (0.265, 0.690)
    assert P3["B"] == (0.150, 0.060)
    assert REC2020["R"] == (0.708, 0.292)
    assert REC2020["G"] == (0.170, 0.797)
    assert REC2020["B"] == (0.131, 0.046)
    assert D65 == (0.3127, 0.3290)

    # XYZ → xy：等量 XYZ 落在 (1/3, 1/3)
    assert abs(xyz_to_xy(1, 1, 1)[0] - 1 / 3) < 1e-12
    assert abs(xyz_to_xy(1, 1, 1)[1] - 1 / 3) < 1e-12
    # 只有 Y：纯亮度方向仍要归一，(0,1) 在图上是「绿方向极限」旁的示意
    assert xyz_to_xy(0, 1, 0) == (0.0, 1.0)
    # D65 的一种常见相对 XYZ（Y=1）归一后应回到锁定白点
    Xw, Yw, Zw = 0.95047, 1.0, 1.08883
    wx, wy = xyz_to_xy(Xw, Yw, Zw)
    assert abs(wx - D65[0]) < 5e-4
    assert abs(wy - D65[1]) < 5e-4

    # 白点应在三个三角内部
    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(D65[0], D65[1], P3)
    assert point_in_triangle(D65[0], D65[1], REC2020)

    # sRGB 红原色在 sRGB 边界上，不在更小三角外；应在 P3 / 2020 内
    assert point_in_triangle(0.64, 0.33, SRGB)
    assert point_in_triangle(0.64, 0.33, P3)
    assert point_in_triangle(0.64, 0.33, REC2020)

    # 很饱和的绿（接近光谱轨迹）往往出 sRGB，仍可能在 2020 附近
    assert not point_in_triangle(0.05, 0.80, SRGB)

    # 三角面积：sRGB < P3 < 2020（平面 xy，不是感知比例）
    a_s, a_p, a_2 = triangle_area(SRGB), triangle_area(P3), triangle_area(REC2020)
    assert a_s < a_p < a_2

    # 光谱轨迹首尾应能连成紫线（首点偏紫、末点偏红）
    assert SPECTRAL_LOCUS[0, 0] > 0.15 and SPECTRAL_LOCUS[0, 1] < 0.02
    assert SPECTRAL_LOCUS[-1, 0] > 0.70 and SPECTRAL_LOCUS[-1, 1] < 0.30

    print(f"sRGB 三角面积 ≈ {a_s:.5f}")
    print(f"P3 三角面积 ≈ {a_p:.5f}")
    print(f"2020 三角面积 ≈ {a_2:.5f}")
    print(f"马蹄近似面积 ≈ {locus_area():.5f}")
    print("自检通过")


def _setup_xy_axes(ax, title):
    ax.set_xlim(-0.02, 0.82)
    ax.set_ylim(-0.02, 0.92)
    ax.set_aspect("equal")
    ax.set_xlabel("x（CIE 1931）")
    ax.set_ylabel("y（CIE 1931）")
    ax.set_title(title, color=INK)
    ax.plot([0, 1], [1, 0], color="#e3d9c8", lw=0.9, ls="--", zorder=0)
    ax.text(0.72, 0.22, "x+y=1", color=MUTED, fontsize=9, rotation=-45)
    finish(ax)


def _draw_horseshoe(ax, fill=True):
    locus = SPECTRAL_LOCUS
    if fill:
        poly = np.vstack([locus, locus[0]])
        ax.add_patch(
            Polygon(
                poly,
                closed=True,
                facecolor="#f3eee4",
                edgecolor="none",
                alpha=0.95,
                zorder=1,
            )
        )
    ax.plot(locus[:, 0], locus[:, 1], color=INK, lw=1.8, zorder=3, label="光谱轨迹")
    # 紫线：红端连回紫端
    ax.plot(
        [locus[-1, 0], locus[0, 0]],
        [locus[-1, 1], locus[0, 1]],
        color="#6b4c9a",
        lw=2.0,
        zorder=3,
        label="紫线",
    )
    ax.annotate(
        "紫端\n~380 nm",
        xy=locus[0],
        xytext=(0.02, 0.12),
        fontsize=9,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
    )
    ax.annotate(
        "红端\n~700 nm",
        xy=locus[-1],
        xytext=(0.58, 0.12),
        fontsize=9,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8),
    )
    ax.plot(D65[0], D65[1], "o", color=INK, ms=7, zorder=5)
    ax.text(D65[0] + 0.02, D65[1] - 0.04, "D65", fontsize=10, color=INK)


def _tag(space):
    """顶点旁的短标签前缀，避免 Display/Rec 都缩成一个字母搅在一起。"""
    return {"sRGB": "s", "Display P3": "P3", "Rec.2020": "20"}[space["name"]]


def _draw_triangle(ax, space, fill_alpha=0.12, lw=1.8):
    pts = primaries_xy(space)
    ax.plot(pts[:, 0], pts[:, 1], color=space["color"], lw=lw, zorder=4, label=space["name"])
    ax.fill(pts[:, 0], pts[:, 1], color=space["color"], alpha=fill_alpha, zorder=2)
    prefix = _tag(space)
    for key in ("R", "G", "B"):
        x, y = space[key]
        ax.plot(x, y, "o", color=space["color"], ms=5, zorder=5)
        ax.text(x + 0.012, y + 0.012, f"{prefix}{key}", fontsize=8, color=space["color"])


def plot_horseshoe():
    """图 2-1：马蹄形 = 光谱轨迹 + 紫线，并标 D65。"""
    fig, ax = plt.subplots(figsize=(7.2, 7.4), layout="constrained")
    _setup_xy_axes(ax, "CIE 1931 xy：人眼能见的颜色围成马蹄形")
    _draw_horseshoe(ax, fill=True)
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.02,
        -0.08,
        "边界上的点是「纯光谱色」。底部斜线叫紫线：光谱里没有，是红与紫在眼里混出来的。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch02_horseshoe.png")


def plot_triangles():
    """图 2-2：同一张马蹄上叠 sRGB / Display P3 / Rec.2020 三角。"""
    fig, ax = plt.subplots(figsize=(7.6, 7.6), layout="constrained")
    _setup_xy_axes(ax, "三原色连成三角 = 色域在色度平面上的投影")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.10, lw=1.6)
    _draw_triangle(ax, P3, fill_alpha=0.08, lw=1.6)
    _draw_triangle(ax, REC2020, fill_alpha=0.06, lw=1.8)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        "三角越大，平面上「装得下」的色度越多。下一张图提醒：面积百分比 ≠ 看起来有多鲜。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch02_triangles.png")


def plot_area_note():
    """图 2-3：平面面积占比示意，并写明不是感知比例。"""
    a_s = triangle_area(SRGB)
    a_p = triangle_area(P3)
    a_2 = triangle_area(REC2020)
    a_h = locus_area()
    # 相对马蹄近似面积的占比（示意，非标准报告里的官方数字）
    pct = lambda a: 100.0 * a / a_h

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )

    ax = axes[0]
    _setup_xy_axes(ax, "同一张图上的三个三角")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.14, lw=1.5)
    _draw_triangle(ax, P3, fill_alpha=0.10, lw=1.5)
    _draw_triangle(ax, REC2020, fill_alpha=0.07, lw=1.7)
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    ax = axes[1]
    names = ["sRGB", "Display P3", "Rec.2020"]
    values = [pct(a_s), pct(a_p), pct(a_2)]
    colors = [SRGB["color"], P3["color"], REC2020["color"]]
    bars = ax.bar(names, values, color=colors, width=0.62, zorder=3)
    ax.set_ylabel("相对本篇马蹄近似面积（%）")
    ax.set_ylim(0, 100)
    ax.set_title("平面面积占比（示意）")
    for rect, val in zip(bars, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK,
        )
    finish(ax)
    ax.text(
        0.5,
        -0.22,
        "xy 平面挤扁了亮度，也不均匀。\n"
        "绿区在图上摊得大，蓝区挤在一小角——\n"
        "所以「面积大了 20%」≠「看起来鲜了 20%」。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch02_area_note.png")


def plot_mine():
    """改这里：按开关叠加三角，并标试探点是否在内。"""
    spaces = []
    if MY_SHOW_SRGB:
        spaces.append(SRGB)
    if MY_SHOW_P3:
        spaces.append(P3)
    if MY_SHOW_2020:
        spaces.append(REC2020)
    if not spaces:
        raise SystemExit("改这里至少打开一个三角：MY_SHOW_SRGB / MY_SHOW_P3 / MY_SHOW_2020")

    fig, ax = plt.subplots(figsize=(7.4, 7.4), layout="constrained")
    _setup_xy_axes(ax, f"改这里：试探点 ({MY_MARK_X:.3f}, {MY_MARK_Y:.3f})")
    _draw_horseshoe(ax, fill=True)
    verdicts = []
    for sp in spaces:
        _draw_triangle(ax, sp, fill_alpha=0.10, lw=1.7)
        inside = point_in_triangle(MY_MARK_X, MY_MARK_Y, sp)
        verdicts.append(f"{sp['name']}：{'在内' if inside else '在外'}")
    ax.plot(MY_MARK_X, MY_MARK_Y, "*", color=WAVE, ms=16, zorder=6)
    ax.text(MY_MARK_X + 0.02, MY_MARK_Y + 0.02, "试探点", color=WAVE, fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        "　".join(verdicts),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color=INK,
    )
    save_fig(fig, "ch02_my_gamut.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_horseshoe()
    plot_triangles()
    plot_area_note()
    plot_mine()
    print("第 2 篇配图已生成。")


if __name__ == "__main__":
    main()
