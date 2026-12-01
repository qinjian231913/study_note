"""第 5 篇：Rec.2020 · 超大三角，多数屏装不满。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch05_rec2020.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch05_rec2020.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch05_my_compare.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch05_my_compare.png。课文对照图不看这些开关。
MY_SHOW_SRGB = True
MY_SHOW_P3 = True
MY_SHOW_2020 = True
MY_MARK_X = 0.20  # 试探点 x（很饱和的绿附近：出 sRGB/P3，进 2020）
MY_MARK_Y = 0.70  # 试探点 y
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
REC_COLOR = "#3d5a80"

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
    "color": REC_COLOR,
}
D65 = (0.3127, 0.3290)

# 近似光谱轨迹（与第 2 篇同一套形状约定）。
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


def nearest_locus_distance(px, py):
    """点到光谱轨迹折线的最短距离（平面 xy，示意用）。"""
    pts = SPECTRAL_LOCUS
    best = None
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        ab2 = abx * abx + aby * aby
        t = 0.0 if ab2 < 1e-18 else max(0.0, min(1.0, (apx * abx + apy * aby) / ab2))
        qx, qy = ax + t * abx, ay + t * aby
        d = float(np.hypot(px - qx, py - qy))
        if best is None or d < best:
            best = d
    return best


def self_check():
    """锁住 Rec.2020 原色、D65、三角包含关系、绿原色贴近光谱轨迹。"""
    assert REC2020["R"] == (0.708, 0.292)
    assert REC2020["G"] == (0.170, 0.797)
    assert REC2020["B"] == (0.131, 0.046)
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert P3["R"] == (0.680, 0.320)
    assert P3["G"] == (0.265, 0.690)
    assert P3["B"] == (0.150, 0.060)
    assert D65 == (0.3127, 0.3290)

    # 白点在三个三角内
    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(D65[0], D65[1], P3)
    assert point_in_triangle(D65[0], D65[1], REC2020)

    # 平面面积：sRGB < P3 < Rec.2020
    a_s, a_p, a_2 = triangle_area(SRGB), triangle_area(P3), triangle_area(REC2020)
    assert a_s < a_p < a_2

    # sRGB 三原色都在 Rec.2020 内；P3 的绿/蓝也在内。
    # 注意：Display P3 红 (0.680, 0.320) 会略微出 Rec.2020 三角——大盒子不总是「严格包住」中号红钉子。
    for key in ("R", "G", "B"):
        x, y = SRGB[key]
        assert point_in_triangle(x, y, REC2020), f"sRGB {key} 应在 2020 内"
    assert point_in_triangle(*P3["G"], REC2020)
    assert point_in_triangle(*P3["B"], REC2020)
    assert not point_in_triangle(*P3["R"], REC2020)

    # Rec.2020 绿原色出 sRGB、出 P3（超大绿）
    gx, gy = REC2020["G"]
    assert not point_in_triangle(gx, gy, SRGB)
    assert not point_in_triangle(gx, gy, P3)
    assert point_in_triangle(gx, gy, REC2020)

    # 绿原色几乎贴在光谱轨迹上（比 P3 / sRGB 的绿更近）
    d_2020 = nearest_locus_distance(*REC2020["G"])
    d_p3 = nearest_locus_distance(*P3["G"])
    d_s = nearest_locus_distance(*SRGB["G"])
    assert d_2020 < d_p3 < d_s
    assert d_2020 < 0.02  # 「几乎在光谱上」的示意阈值

    # 很饱和的试探绿：出 sRGB / P3，仍进 2020
    assert not point_in_triangle(0.20, 0.70, SRGB)
    assert not point_in_triangle(0.20, 0.70, P3)
    assert point_in_triangle(0.20, 0.70, REC2020)

    print(f"sRGB 三角面积 ≈ {a_s:.5f}")
    print(f"P3 三角面积 ≈ {a_p:.5f}")
    print(f"Rec.2020 三角面积 ≈ {a_2:.5f}")
    print(f"绿原色距光谱轨迹：sRGB≈{d_s:.4f}  P3≈{d_p3:.4f}  2020≈{d_2020:.4f}")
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
    ax.plot(
        [locus[-1, 0], locus[0, 0]],
        [locus[-1, 1], locus[0, 1]],
        color="#6b4c9a",
        lw=2.0,
        zorder=3,
        label="紫线",
    )
    ax.plot(D65[0], D65[1], "o", color=INK, ms=7, zorder=5)
    ax.text(D65[0] + 0.02, D65[1] - 0.04, "D65", fontsize=10, color=INK)


def _tag(space):
    return {"sRGB": "s", "Display P3": "P3", "Rec.2020": "20"}[space["name"]]


def _draw_triangle(ax, space, fill_alpha=0.12, lw=1.8, label=True):
    pts = primaries_xy(space)
    name = space["name"] if label else None
    ax.plot(pts[:, 0], pts[:, 1], color=space["color"], lw=lw, zorder=4, label=name)
    ax.fill(pts[:, 0], pts[:, 1], color=space["color"], alpha=fill_alpha, zorder=2)
    prefix = _tag(space)
    for key in ("R", "G", "B"):
        x, y = space[key]
        ax.plot(x, y, "o", color=space["color"], ms=5, zorder=5)
        ax.text(x + 0.012, y + 0.012, f"{prefix}{key}", fontsize=8, color=space["color"])


def plot_three_triangles():
    """图 5-1：sRGB / P3 / Rec.2020 三层三角，突出 2020 最大。"""
    fig, ax = plt.subplots(figsize=(7.6, 7.6), layout="constrained")
    _setup_xy_axes(ax, "Rec.2020：三层盒子里最大的那一层")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.10, lw=1.5)
    _draw_triangle(ax, P3, fill_alpha=0.08, lw=1.6)
    _draw_triangle(ax, REC2020, fill_alpha=0.07, lw=2.2)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        "陶土色 sRGB → 青色 Display P3 → 深蓝 Rec.2020。白点 D65 在三个三角内。"
        "多数消费屏只能把前两层装满。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch05_three_triangles.png")


def plot_green_on_locus():
    """图 5-2：放大绿端，看 Rec.2020 绿原色几乎贴在光谱轨迹上。"""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1]},
    )

    ax = axes[0]
    _setup_xy_axes(ax, "全图：绿原色越来越靠外")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.08, lw=1.4)
    _draw_triangle(ax, P3, fill_alpha=0.07, lw=1.5)
    _draw_triangle(ax, REC2020, fill_alpha=0.06, lw=2.0)
    # 标三个绿
    for sp, dy in ((SRGB, -0.05), (P3, 0.02), (REC2020, 0.03)):
        gx, gy = sp["G"]
        ax.annotate(
            f"{sp['name']}\n绿",
            xy=(gx, gy),
            xytext=(gx + 0.08, gy + dy),
            fontsize=8,
            color=sp["color"],
            arrowprops=dict(arrowstyle="->", color=sp["color"], lw=0.9),
        )
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    ax = axes[1]
    ax.set_xlim(0.00, 0.40)
    ax.set_ylim(0.55, 0.88)
    ax.set_aspect("equal")
    ax.set_xlabel("x（CIE 1931）")
    ax.set_ylabel("y（CIE 1931）")
    ax.set_title("放大绿端：2020 绿几乎贴光谱", color=INK)
    finish(ax)

    locus = SPECTRAL_LOCUS
    # 只画绿附近一段光谱
    mask = (locus[:, 1] > 0.50) & (locus[:, 0] < 0.45)
    seg = locus[mask]
    ax.plot(seg[:, 0], seg[:, 1], color=INK, lw=2.4, zorder=3, label="光谱轨迹（绿端）")
    ax.fill_between(
        seg[:, 0],
        seg[:, 1],
        0.55,
        color="#f3eee4",
        alpha=0.7,
        zorder=1,
    )

    for sp, ms in ((SRGB, 8), (P3, 9), (REC2020, 11)):
        gx, gy = sp["G"]
        ax.plot(gx, gy, "o", color=sp["color"], ms=ms, zorder=5, label=f"{sp['name']} 绿")
        ax.text(gx + 0.008, gy + 0.008, _tag(sp) + "G", fontsize=10, color=sp["color"])

    # 标出到轨迹的示意距离
    d = nearest_locus_distance(*REC2020["G"])
    ax.text(
        0.02,
        -0.14,
        f"Rec.2020 绿 (0.170, 0.797) 距光谱轨迹折线 ≈ {d:.3f}（示意距离）。\n"
        "越贴边，原料越「纯」——但真实面板很难做到。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save_fig(fig, "ch05_green_on_locus.png")


def plot_map_pipeline():
    """图 5-3：片源按 2020 编码，再到设备色域的映射示意（不画 PQ）。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.6), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("片源标签写 Rec.2020，多数屏装不满 → 要映射", color=INK, pad=8)

    boxes = [
        (0.4, 1.6, 2.8, 2.2, "#e8eef5", REC_COLOR, "片源\nRec.2020 编码\n（UHDTV / HDR 标签）"),
        (4.6, 1.6, 2.8, 2.2, "#e5f3f1", TEAL, "色域映射\n压进设备盒子\n（第 8 篇细讲）"),
        (8.8, 1.6, 2.8, 2.2, "#fde8df", WAVE, "设备色域\n常见：P3 或 sRGB\n装不满 2020"),
    ]
    for x, y, w, h, face, edge, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            linespacing=1.45,
            zorder=3,
        )

    for x0, x1 in ((3.25, 4.55), (7.45, 8.75)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 2.7),
                (x1, 2.7),
                arrowstyle="-|>",
                mutation_scale=16,
                linewidth=1.8,
                color=MUTED,
                zorder=4,
            )
        )

    ax.text(
        6.0,
        0.55,
        "记住：标签上的「Rec.2020」先描述容器有多大；你的屏能不能装满是另一回事。\n"
        "亮度轴（HDR / PQ）本专题只点名，不在这里展开公式。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch05_map_pipeline.png")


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
    save_fig(fig, "ch05_my_compare.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_three_triangles()
    plot_green_on_locus()
    plot_map_pipeline()
    plot_mine()
    print("第 5 篇配图已生成。")


if __name__ == "__main__":
    main()
