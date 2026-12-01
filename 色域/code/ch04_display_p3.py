"""第 4 篇：Display P3 · 手机和笔记本常说的广色域。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch04_display_p3.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch04_display_p3.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch04_my_clip.png；课文对照图按固定参数重画。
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
# 只影响 ch04_my_clip.png。
# 试探点默认落在「P3 有、sRGB 没有」的青绿一带。
# 改坐标后看：是否在 sRGB 外、是否在 P3 内，以及裁到 sRGB 后往哪挪。
MY_MARK_X = 0.28
MY_MARK_Y = 0.62
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"

# 专题锁定（与 AGENT_CHAPTER_GUIDE 一致）
D65 = (0.3127, 0.3290)
DCI_WHITE = (0.3140, 0.3510)  # 影院 DCI-P3；勿与 Display P3 混称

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

# 近似光谱轨迹（与第 2 篇同形，节选够认）
SPECTRAL_LOCUS = np.array(
    [
        [0.1741, 0.0050],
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
        r[0] * (g[1] - b[1]) + g[0] * (b[1] - r[1]) + b[0] * (r[1] - g[1])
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


def barycentric(px, py, space):
    """相对三原色的重心坐标 (wR, wG, wB)。和为 1。"""
    ax, ay = space["R"]
    bx, by = space["G"]
    cx, cy = space["B"]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
    w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
    w3 = 1.0 - w1 - w2
    return w1, w2, w3


def clip_to_triangle(px, py, space):
    """把出界点沿「白点 → 该点」射线裁回目标三角边界（简易硬裁示意）。"""
    if point_in_triangle(px, py, space):
        return px, py, False
    wx, wy = D65
    # 二分：从白点走到目标，找到仍在三角内的最远点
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


def self_check():
    """锁住 Display P3 原色、D65、与 sRGB/DCI 的差别。"""
    assert P3["R"] == (0.680, 0.320)
    assert P3["G"] == (0.265, 0.690)
    assert P3["B"] == (0.150, 0.060)
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert D65 == (0.3127, 0.3290)
    assert DCI_WHITE == (0.3140, 0.3510)
    assert not np.allclose(D65, DCI_WHITE), "Display P3 与 DCI-P3 白点必须不同"

    # 白点在两三角内
    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(D65[0], D65[1], P3)

    # P3 红/绿原色：在 P3 边界上，出 sRGB
    assert point_in_triangle(P3["R"][0], P3["R"][1], P3)
    assert point_in_triangle(P3["G"][0], P3["G"][1], P3)
    assert not point_in_triangle(P3["R"][0], P3["R"][1], SRGB)
    assert not point_in_triangle(P3["G"][0], P3["G"][1], SRGB)

    # 蓝几乎重合：P3 蓝应在 sRGB 内（或极近边界）
    assert point_in_triangle(P3["B"][0], P3["B"][1], SRGB)

    # 平面面积：P3 > sRGB
    assert triangle_area(P3) > triangle_area(SRGB)

    # 默认试探点应在「P3 环带」示意区：P3 内、sRGB 外
    assert point_in_triangle(MY_MARK_X, MY_MARK_Y, P3)
    assert not point_in_triangle(MY_MARK_X, MY_MARK_Y, SRGB)

    cx, cy, did = clip_to_triangle(MY_MARK_X, MY_MARK_Y, SRGB)
    assert did
    assert point_in_triangle(cx, cy, SRGB)

    print(f"sRGB 三角面积 ≈ {triangle_area(SRGB):.5f}")
    print(f"Display P3 三角面积 ≈ {triangle_area(P3):.5f}")
    print(f"相对增幅 ≈ {(triangle_area(P3) / triangle_area(SRGB) - 1) * 100:.1f}%（平面面积，非感知）")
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
    ax.plot(locus[:, 0], locus[:, 1], color=INK, lw=1.6, zorder=3)
    ax.plot(
        [locus[-1, 0], locus[0, 0]],
        [locus[-1, 1], locus[0, 1]],
        color="#6b4c9a",
        lw=1.6,
        zorder=3,
    )
    ax.plot(D65[0], D65[1], "o", color=INK, ms=6, zorder=5)
    ax.text(D65[0] + 0.02, D65[1] - 0.04, "D65", fontsize=10, color=INK)


def _draw_triangle(ax, space, fill_alpha=0.12, lw=1.8, label=True):
    pts = primaries_xy(space)
    name = space["name"] if label else None
    ax.plot(pts[:, 0], pts[:, 1], color=space["color"], lw=lw, zorder=4, label=name)
    ax.fill(pts[:, 0], pts[:, 1], color=space["color"], alpha=fill_alpha, zorder=2)
    for key in ("R", "G", "B"):
        x, y = space[key]
        ax.plot(x, y, "o", color=space["color"], ms=5, zorder=5)


def plot_srgb_vs_p3():
    """图 4-1：sRGB 与 Display P3 三角叠画，标出红绿更宽。"""
    fig, ax = plt.subplots(figsize=(7.6, 7.4), layout="constrained")
    _setup_xy_axes(ax, "Display P3 相对 sRGB：红、绿明显更宽")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.14, lw=1.7)
    _draw_triangle(ax, P3, fill_alpha=0.08, lw=2.0)

    # 标注红、绿「外扩」箭头
    ax.annotate(
        "",
        xy=P3["R"],
        xytext=SRGB["R"],
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.4, mutation_scale=12),
    )
    ax.annotate(
        "",
        xy=P3["G"],
        xytext=SRGB["G"],
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=12),
    )
    ax.text(0.66, 0.36, "红更外", color=WAVE, fontsize=11)
    ax.text(0.18, 0.72, "绿更外", color=TEAL, fontsize=11)
    ax.text(
        P3["B"][0] + 0.02,
        P3["B"][1] - 0.05,
        "蓝几乎重合",
        color=MUTED,
        fontsize=10,
    )

    ax.legend(loc="upper right", frameon=False, fontsize=10)
    ax.text(
        0.02,
        -0.08,
        "陶土色：sRGB。青色：Display P3。箭头指出红、绿原色往光谱轨迹方向外移；蓝几乎不动。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch04_srgb_vs_p3.png")


def plot_whitepoints():
    """图 4-2：同一套 P3 原色，Display P3（D65）与 DCI-P3（影院白）对照。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), layout="constrained")

    for ax, white, title, label in [
        (axes[0], D65, "Display P3：白点 D65", f"D65\n({D65[0]:.4f}, {D65[1]:.4f})"),
        (
            axes[1],
            DCI_WHITE,
            "DCI-P3：影院白点",
            f"DCI\n({DCI_WHITE[0]:.4f}, {DCI_WHITE[1]:.4f})",
        ),
    ]:
        ax.set_xlim(0.08, 0.76)
        ax.set_ylim(0.02, 0.76)
        ax.set_aspect("equal")
        ax.set_xlabel("x（CIE 1931）")
        ax.set_ylabel("y（CIE 1931）")
        ax.set_title(title, color=INK)
        ax.grid(True, color="#e6dccb", lw=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        pts = primaries_xy(P3)
        ax.fill(pts[:, 0], pts[:, 1], color=TEAL_SOFT, alpha=0.95, zorder=2)
        ax.plot(pts[:, 0], pts[:, 1], color=TEAL, lw=2.0, zorder=3)
        for key, c in (("R", WAVE), ("G", TEAL), ("B", "#3a5f8c")):
            x, y = P3[key]
            ax.plot(x, y, "o", color=c, ms=6, zorder=4)
            ax.text(x + 0.012, y + 0.012, key, color=c, fontsize=10)

        ax.plot(white[0], white[1], "*", color=WAVE, ms=16, zorder=5, markeredgecolor=INK, markeredgewidth=0.5)
        ax.annotate(
            label,
            xy=white,
            xytext=(white[0] + 0.07, white[1] + 0.07),
            fontsize=10,
            color=WAVE,
            arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.2),
        )

    fig.suptitle(
        "原色三角一样 · 白点不同 → Display P3 ≠ DCI-P3",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "手机/笔记本说的「P3」多半是 Display P3（D65）。影院母版流程说 DCI-P3。本专题严禁混称。",
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch04_whitepoints.png")


def plot_web_mute():
    """图 4-3：广色域内容落到 sRGB 网页为何变闷（示意）。"""
    # 取 P3 内、sRGB 外的一点（偏绿，落在两三角之间的「环带」）
    px, py = 0.28, 0.62
    cx, cy, _ = clip_to_triangle(px, py, SRGB)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 1]},
    )

    ax = axes[0]
    _setup_xy_axes(ax, "广色域绿 → 裁进 sRGB 小盒子")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.16, lw=1.6)
    _draw_triangle(ax, P3, fill_alpha=0.07, lw=1.8)
    ax.plot(px, py, "*", color=TEAL, ms=16, zorder=6)
    ax.text(px + 0.02, py + 0.02, "P3 里的鲜绿", color=TEAL, fontsize=10)
    ax.plot(cx, cy, "o", color=WAVE, ms=10, zorder=6)
    ax.text(cx + 0.02, cy - 0.04, "裁到 sRGB 边界", color=WAVE, fontsize=10)
    ax.annotate(
        "",
        xy=(cx, cy),
        xytext=(px, py),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5, mutation_scale=12),
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("落到普通网页时发生了什么", color=INK, pad=8)

    # 左卡片：P3 屏
    card1 = FancyBboxPatch(
        (0.4, 5.2),
        4.2,
        3.8,
        boxstyle="round,pad=0.15,rounding_size=0.3",
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=1.8,
    )
    ax.add_patch(card1)
    ax.text(2.5, 8.4, "广色域屏 / 带标签文件", ha="center", fontsize=11, color=TEAL, fontweight="bold")
    ax.add_patch(
        Polygon(
            [(1.2, 5.7), (2.5, 8.0), (3.8, 6.0)],
            closed=True,
            facecolor="#7ec8c0",
            edgecolor=TEAL,
            lw=1.5,
        )
    )
    ax.text(2.5, 5.9, "鲜", ha="center", fontsize=12, color=INK)

    # 右卡片：sRGB 网页
    card2 = FancyBboxPatch(
        (5.4, 5.2),
        4.2,
        3.8,
        boxstyle="round,pad=0.15,rounding_size=0.3",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=1.8,
    )
    ax.add_patch(card2)
    ax.text(7.5, 8.4, "默认当 sRGB 的网页", ha="center", fontsize=11, color=WAVE, fontweight="bold")
    ax.add_patch(
        Polygon(
            [(6.4, 5.9), (7.5, 7.5), (8.6, 6.1)],
            closed=True,
            facecolor="#d4b5a8",
            edgecolor=WAVE,
            lw=1.5,
        )
    )
    ax.text(7.5, 5.9, "闷", ha="center", fontsize=12, color=INK)

    ax.add_patch(
        FancyArrowPatch(
            (4.7, 7.0),
            (5.3, 7.0),
            arrowstyle="-|>",
            mutation_scale=14,
            color=INK,
            lw=1.6,
        )
    )

    tips = [
        "① 文件是 P3，浏览器/屏按 sRGB 解 → 错读；",
        "② 或正确转换时，出界色被裁/压进小三角；",
        "③ 饱和度往白点方向收回 → 看起来发灰发闷。",
    ]
    for i, line in enumerate(tips):
        ax.text(0.5, 3.6 - i * 1.0, line, ha="left", va="center", fontsize=11, color=INK)

    ax.text(
        5.0,
        0.5,
        "不是「坏了」，是大盒子颜色硬塞进小盒子。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch04_web_mute.png")


def plot_mine():
    """改这里：试探点 + 裁到 sRGB 的落点。"""
    px, py = float(MY_MARK_X), float(MY_MARK_Y)
    cx, cy, did = clip_to_triangle(px, py, SRGB)
    in_s = point_in_triangle(px, py, SRGB)
    in_p = point_in_triangle(px, py, P3)

    fig, ax = plt.subplots(figsize=(7.4, 7.4), layout="constrained")
    _setup_xy_axes(ax, f"改这里：试探点 ({px:.3f}, {py:.3f})")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.14, lw=1.6)
    _draw_triangle(ax, P3, fill_alpha=0.08, lw=1.8)

    ax.plot(px, py, "*", color=WAVE, ms=16, zorder=6)
    ax.text(px + 0.02, py + 0.02, "试探点", color=WAVE, fontsize=11)
    if did:
        ax.plot(cx, cy, "o", color=TEAL, ms=10, zorder=6)
        ax.annotate(
            "",
            xy=(cx, cy),
            xytext=(px, py),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=12),
        )
        ax.text(cx + 0.02, cy - 0.04, "裁到 sRGB", color=TEAL, fontsize=10)

    verdict = (
        f"sRGB：{'在内' if in_s else '在外'}　"
        f"Display P3：{'在内' if in_p else '在外'}　"
        f"{'已沿白点方向裁回 sRGB' if did else '本就在 sRGB 内，无需裁'}"
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(
        0.02,
        -0.08,
        verdict,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color=INK,
    )
    save_fig(fig, "ch04_my_clip.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_srgb_vs_p3()
    plot_whitepoints()
    plot_web_mute()
    plot_mine()
    print("第 4 篇配图已生成。")


if __name__ == "__main__":
    main()
