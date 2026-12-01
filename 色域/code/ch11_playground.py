"""第 11 篇（收官）：自己比 · 拖滑块看色域三角与映射。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch11_playground.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch11_playground.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch11_my_playground.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch11_my_playground.png。课文对照图不看这些开关。
# 勾选要叠加对比的空间；改试探点；可选硬裁预览目标。
MY_SHOW_SRGB = True
MY_SHOW_P3 = True
MY_SHOW_2020 = True
MY_MARK_X = 0.28  # 默认：P3 有、sRGB 没有的环带绿
MY_MARK_Y = 0.62
# 硬裁预览目标："sRGB" / "P3" / "Rec.2020" / "none"（不画裁切箭头）
MY_CLIP_TARGET = "sRGB"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
REC_COLOR = "#3d5a80"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
REC_SOFT = "#e8eef5"
GOLD = "#b8860b"
PURPLE = "#6b4c9a"

# 专题锁定（与 AGENT_CHAPTER_GUIDE 一致）
D65 = (0.3127, 0.3290)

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

NAME_TO_SPACE = {
    "sRGB": SRGB,
    "P3": P3,
    "Display P3": P3,
    "Rec.2020": REC2020,
    "2020": REC2020,
}

SPECTRAL_LOCUS = np.array(
    [
        [0.1741, 0.0050],
        [0.1689, 0.0140],
        [0.1461, 0.0246],
        [0.1241, 0.0578],
        [0.0913, 0.1327],
        [0.0454, 0.2949],
        [0.0082, 0.5384],
        [0.0139, 0.7502],
        [0.0743, 0.8338],
        [0.1547, 0.8059],
        [0.2296, 0.7543],
        [0.3016, 0.6923],
        [0.3731, 0.6245],
        [0.4441, 0.5547],
        [0.5125, 0.4866],
        [0.5752, 0.4242],
        [0.6270, 0.3725],
        [0.6658, 0.3340],
        [0.6915, 0.3083],
        [0.7079, 0.2920],
        [0.7190, 0.2809],
        [0.7260, 0.2740],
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


def clip_to_triangle(px, py, space):
    """硬裁：沿「白点 → 该点」射线裁回目标三角边界。"""
    if point_in_triangle(px, py, space):
        return px, py, False
    wx, wy = D65
    lo, hi = 0.0, 1.0
    best = (wx, wy)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        x = wx + mid * (px - wx)
        y = wy + mid * (py - wy)
        if point_in_triangle(x, y, space):
            best = (x, y)
            lo = mid
        else:
            hi = mid
    return best[0], best[1], True


def membership_label(px, py):
    """返回试探点落在哪一层环带的白话标签。"""
    in_s = point_in_triangle(px, py, SRGB)
    in_p = point_in_triangle(px, py, P3)
    in_2 = point_in_triangle(px, py, REC2020)
    if in_s:
        return "三层都装得下（小盒子内）"
    if in_p and not in_s:
        return "出 sRGB，仍在 P3（中号多出来的环带）"
    if in_2 and not in_p:
        return "出 P3，仍在 Rec.2020（大盒子多出来的环带）"
    if not in_2:
        return "连 Rec.2020 标准三角都出界"
    return "边界附近"


def self_check():
    """锁住三套原色、D65、面积次序、环带点、硬裁性质。"""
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

    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(D65[0], D65[1], P3)
    assert point_in_triangle(D65[0], D65[1], REC2020)

    a_s, a_p, a_2 = triangle_area(SRGB), triangle_area(P3), triangle_area(REC2020)
    assert a_s < a_p < a_2

    # 默认环带点：出 sRGB、进 P3
    assert not point_in_triangle(0.28, 0.62, SRGB)
    assert point_in_triangle(0.28, 0.62, P3)
    assert point_in_triangle(0.28, 0.62, REC2020)

    # 更远绿：出 P3、进 2020
    assert not point_in_triangle(0.20, 0.70, SRGB)
    assert not point_in_triangle(0.20, 0.70, P3)
    assert point_in_triangle(0.20, 0.70, REC2020)

    # 硬裁：出界点被钉回目标边界内；界内点不动
    cx, cy, moved = clip_to_triangle(0.28, 0.62, SRGB)
    assert moved
    assert point_in_triangle(cx, cy, SRGB)
    # 裁后应更靠近白点（径向饱和度下降）
    d0 = np.hypot(0.28 - D65[0], 0.62 - D65[1])
    d1 = np.hypot(cx - D65[0], cy - D65[1])
    assert d1 < d0

    ux, uy, umoved = clip_to_triangle(D65[0], D65[1], SRGB)
    assert not umoved
    assert abs(ux - D65[0]) < 1e-12 and abs(uy - D65[1]) < 1e-12

    # P3 红略探出 Rec.2020（与第 5 篇一致）
    assert not point_in_triangle(*P3["R"], REC2020)

    print(f"sRGB 三角面积 ≈ {a_s:.5f}")
    print(f"P3 三角面积 ≈ {a_p:.5f}")
    print(f"Rec.2020 三角面积 ≈ {a_2:.5f}")
    print(f"环带点 (0.28, 0.62) 硬裁→sRGB ≈ ({cx:.4f}, {cy:.4f})")
    print(f"层带标签：{membership_label(0.28, 0.62)}")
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
        color=PURPLE,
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


def plot_three_overlay():
    """图 11-1：三层色域三角叠加（收官对照图）。"""
    fig, ax = plt.subplots(figsize=(7.6, 7.6), layout="constrained")
    _setup_xy_axes(ax, "收官对照：sRGB / Display P3 / Rec.2020")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.12, lw=1.6)
    _draw_triangle(ax, P3, fill_alpha=0.09, lw=1.7)
    _draw_triangle(ax, REC2020, fill_alpha=0.07, lw=2.1)

    # 标两个典型试探点（注解错开，避免叠在一起）
    marks = [
        (0.28, 0.62, "环带\n(P3有·s无)", WAVE, (0.42, 0.52)),
        (0.20, 0.70, "更远绿\n(仅2020)", REC_COLOR, (0.02, 0.78)),
    ]
    for x, y, lab, col, (tx, ty) in marks:
        ax.plot(x, y, "*", color=col, ms=14, zorder=6)
        ax.annotate(
            lab,
            xy=(x, y),
            xytext=(tx, ty),
            fontsize=9,
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
        )

    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        "陶土=sRGB，青=Display P3，深蓝=Rec.2020。白点 D65 在三层内。"
        "星号是本篇交互常用的两个试探点。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_three_overlay.png")


def plot_layer_rings():
    """图 11-2：点落在哪一层——三张卡片式层带说明。"""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.8), layout="constrained")
    cases = [
        (
            0.33,
            0.33,
            "层 1：小盒子内",
            "D65 附近\n三层都在内",
            SOFT,
            WAVE,
        ),
        (
            0.28,
            0.62,
            "层 2：P3 环带",
            "出 sRGB\n仍在 P3",
            TEAL_SOFT,
            TEAL,
        ),
        (
            0.20,
            0.70,
            "层 3：2020 环带",
            "出 P3\n仍在 Rec.2020",
            REC_SOFT,
            REC_COLOR,
        ),
    ]
    for ax, (mx, my, title, blurb, face, edge) in zip(axes, cases):
        _setup_xy_axes(ax, title)
        _draw_horseshoe(ax, fill=True)
        _draw_triangle(ax, SRGB, fill_alpha=0.10, lw=1.3, label=False)
        _draw_triangle(ax, P3, fill_alpha=0.08, lw=1.4, label=False)
        _draw_triangle(ax, REC2020, fill_alpha=0.06, lw=1.6, label=False)
        ax.plot(mx, my, "o", color=edge, ms=10, zorder=6)
        ax.plot(mx, my, "*", color=WAVE, ms=12, zorder=7)
        # 小说明条
        ax.add_patch(
            FancyBboxPatch(
                (0.02, 0.02),
                0.96,
                0.16,
                boxstyle="round,pad=0.02,rounding_size=0.04",
                transform=ax.transAxes,
                facecolor=face,
                edgecolor=edge,
                linewidth=1.5,
                zorder=8,
                clip_on=False,
            )
        )
        ax.text(
            0.5,
            0.10,
            blurb,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color=INK,
            linespacing=1.35,
            zorder=9,
        )
        # 读数
        bits = [
            f"sRGB:{'内' if point_in_triangle(mx, my, SRGB) else '外'}",
            f"P3:{'内' if point_in_triangle(mx, my, P3) else '外'}",
            f"2020:{'内' if point_in_triangle(mx, my, REC2020) else '外'}",
        ]
        ax.text(
            0.02,
            -0.12,
            "　".join(bits),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color=MUTED,
        )
    save_fig(fig, "ch11_layer_rings.png")


def plot_clip_preview():
    """图 11-3：简单硬裁预览——出界点沿白点射线钉回 sRGB。"""
    fig, ax = plt.subplots(figsize=(7.6, 7.6), layout="constrained")
    _setup_xy_axes(ax, "简单硬裁预览：钉回 sRGB 边界")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.14, lw=2.0)
    _draw_triangle(ax, P3, fill_alpha=0.06, lw=1.4)

    probes = [
        (0.28, 0.62, "环带绿"),
        (0.20, 0.70, "更远绿"),
        (0.55, 0.35, "偏红"),
    ]
    for px, py, lab in probes:
        cx, cy, moved = clip_to_triangle(px, py, SRGB)
        ax.plot(px, py, "o", color=WAVE, ms=9, zorder=6)
        ax.text(px + 0.015, py + 0.015, lab, fontsize=9, color=WAVE)
        if moved:
            ax.add_patch(
                FancyArrowPatch(
                    (px, py),
                    (cx, cy),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    linewidth=1.6,
                    color=TEAL,
                    zorder=5,
                )
            )
            ax.plot(cx, cy, "s", color=TEAL, ms=8, zorder=6)
        else:
            ax.plot(px, py, "s", color=TEAL, ms=8, zorder=6)

    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        "圆点=原始色度；方块=硬裁后落点；箭头=沿白点方向往里收。"
        "这是第 8 篇硬裁的收官复习——真实映射更复杂，几何味道相同。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_clip_preview.png")


def plot_roadmap():
    """图 11-4：四条主线短回顾（收官）。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.2), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("本专题四条主线（收官回顾）", color=INK, pad=8)

    rows = [
        (0.4, 4.6, SOFT, WAVE, "① 先认盒子", "第 0–2 篇\n色域≠空间\n马蹄 + 三角"),
        (3.7, 4.6, TEAL_SOFT, TEAL, "② 常见标准", "第 3–5 篇\nsRGB / P3\nRec.2020"),
        (7.0, 4.6, REC_SOFT, REC_COLOR, "③ 数字怎么走", "第 6–8 篇\n白点·曲线\n矩阵·映射"),
        (10.3, 4.6, "#f5efe3", GOLD, "④ 工程落地", "第 9–11 篇\n位深·标签\n自己拖着比"),
    ]
    for x, y, face, edge, title, body in rows:
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 2.4),
                2.9,
                3.0,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.text(
            x + 1.45,
            y + 0.25,
            title,
            ha="center",
            va="center",
            fontsize=13,
            color=edge,
            fontweight="bold",
            zorder=3,
        )
        ax.text(
            x + 1.45,
            y - 1.15,
            body,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            linespacing=1.45,
            zorder=3,
        )

    for x0, x1 in ((3.35, 3.65), (6.65, 6.95), (9.95, 10.25)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 3.5),
                (x1, 3.5),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.6,
                color=MUTED,
                zorder=4,
            )
        )

    ax.text(
        7.0,
        0.55,
        "口诀：数字是票根，色域是颜料盒；大标签进小柜子要映射；标签错了比矩阵错了更常翻车。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch11_roadmap.png")


def plot_mine():
    """改这里：按开关叠加三角，标试探点，可选硬裁预览。"""
    spaces = []
    if MY_SHOW_SRGB:
        spaces.append(SRGB)
    if MY_SHOW_P3:
        spaces.append(P3)
    if MY_SHOW_2020:
        spaces.append(REC2020)
    if not spaces:
        raise SystemExit(
            "改这里至少打开一个三角：MY_SHOW_SRGB / MY_SHOW_P3 / MY_SHOW_2020"
        )

    fig, ax = plt.subplots(figsize=(7.4, 7.4), layout="constrained")
    _setup_xy_axes(ax, f"改这里：试探 ({MY_MARK_X:.3f}, {MY_MARK_Y:.3f})")
    _draw_horseshoe(ax, fill=True)

    verdicts = []
    for sp in spaces:
        _draw_triangle(ax, sp, fill_alpha=0.10, lw=1.7)
        inside = point_in_triangle(MY_MARK_X, MY_MARK_Y, sp)
        verdicts.append(f"{sp['name']}：{'在内' if inside else '在外'}")

    ax.plot(MY_MARK_X, MY_MARK_Y, "*", color=WAVE, ms=16, zorder=7)
    ax.text(MY_MARK_X + 0.02, MY_MARK_Y + 0.02, "试探点", color=WAVE, fontsize=11)

    clip_note = "硬裁：关"
    key = MY_CLIP_TARGET.strip()
    if key.lower() != "none":
        target = NAME_TO_SPACE.get(key) or NAME_TO_SPACE.get(key.replace("Display ", ""))
        if target is None:
            raise SystemExit(
                'MY_CLIP_TARGET 请用 "sRGB" / "P3" / "Rec.2020" / "none"'
            )
        cx, cy, moved = clip_to_triangle(MY_MARK_X, MY_MARK_Y, target)
        if moved:
            ax.add_patch(
                FancyArrowPatch(
                    (MY_MARK_X, MY_MARK_Y),
                    (cx, cy),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    linewidth=1.8,
                    color=target["color"],
                    zorder=6,
                )
            )
            ax.plot(cx, cy, "s", color=target["color"], ms=9, zorder=7)
            clip_note = (
                f"硬裁→{target['name']} ≈ ({cx:.3f}, {cy:.3f})"
            )
        else:
            clip_note = f"硬裁→{target['name']}：不动（已在内）"

    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.06,
        "　".join(verdicts) + "　|　" + clip_note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=INK,
    )
    ax.text(
        0.02,
        -0.12,
        membership_label(MY_MARK_X, MY_MARK_Y),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch11_my_playground.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_three_overlay()
    plot_layer_rings()
    plot_clip_preview()
    plot_roadmap()
    plot_mine()
    print("第 11 篇配图已生成。")


if __name__ == "__main__":
    main()
