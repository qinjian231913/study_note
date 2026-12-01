"""第 8 篇：超出色域 · 裁切、压缩、映射。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch08_gamut_map.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch08_gamut_map.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch08_my_map.png；课文对照图按固定参数重画。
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
# 只影响 ch08_my_map.png。
# 试探点默认落在「Display P3 有、sRGB 没有」的环带（偏青绿）。
# 改坐标后看：硬裁落点、软压缩落点，以及色相是否被拧偏。
MY_MARK_X = 0.28
MY_MARK_Y = 0.62
# 软压缩「膝点」：超过该相对饱和度才开始往边界压（0~1）。
# 越大 → 界内色越少被动；越小 → 更早开始整体压缩。
MY_SOFT_KNEE = 0.72
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PURPLE = "#6b4c9a"
GOLD = "#b8860b"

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


def radial_boundary(px, py, space):
    """返回沿白点→P 方向、刚好落在三角边界上的点。"""
    if point_in_triangle(px, py, space):
        # 向外延伸找边界
        wx, wy = D65
        dx, dy = px - wx, py - wy
        if abs(dx) < 1e-15 and abs(dy) < 1e-15:
            return px, py
        # 从 1 倍放大到足够远
        lo, hi = 1.0, 8.0
        # 保证 hi 出界
        for _ in range(20):
            x = wx + hi * dx
            y = wy + hi * dy
            if not point_in_triangle(x, y, space):
                break
            hi *= 2.0
        best = (px, py)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            x = wx + mid * dx
            y = wy + mid * dy
            if point_in_triangle(x, y, space):
                best = (x, y)
                lo = mid
            else:
                hi = mid
        return best[0], best[1]
    bx, by, _ = clip_to_triangle(px, py, space)
    return bx, by


def soft_map_to_triangle(px, py, space, knee=0.72):
    """软压缩示意：过膝点后整体往里收；出界色压到边界内侧（不钉死在墙上）。

    用相对「白点→边界」的径向饱和度 t（>1 表示出界）：
      t' = t                                              若 t ≤ knee
      t' = 1 - (1-knee) / (1 + (t-knee)/(1-knee))         若 t > knee
    性质：t=knee 时连续；t→∞ 时 t'→1（渐近贴边，但不把出界点硬钉在边上）。
    """
    wx, wy = D65
    bx, by = radial_boundary(px, py, space)
    db = np.hypot(bx - wx, by - wy)
    if db < 1e-12:
        return px, py, False
    dp = np.hypot(px - wx, py - wy)
    t = dp / db
    if t <= knee:
        return px, py, False
    span = max(1.0 - knee, 1e-9)
    t_new = 1.0 - span / (1.0 + (t - knee) / span)
    t_new = min(max(t_new, 0.0), 0.999)  # 出界也不钉死在 1.0
    x = wx + t_new * (bx - wx)
    y = wy + t_new * (by - wy)
    return x, y, True


def channel_clip_rgb(rgb):
    """按通道硬夹到 [0,1]——会拧色相的坏例子（示意用）。"""
    return np.clip(rgb, 0.0, 1.0)


def hue_preserving_desat(rgb):
    """按比例缩回正值箱体，尽量保住相对通道比例（色相近似不变）。"""
    rgb = np.asarray(rgb, dtype=float)
    if np.all(rgb >= 0) and np.all(rgb <= 1):
        return rgb.copy()
    # 若有负值，先抬到非负再整体缩放（简化示意）
    shifted = rgb - min(0.0, float(np.min(rgb)))
    m = float(np.max(shifted))
    if m <= 1e-12:
        return np.zeros(3)
    return shifted / m


def self_check():
    """锁住原色、硬裁/软压性质、默认试探点。"""
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert P3["R"] == (0.680, 0.320)
    assert P3["G"] == (0.265, 0.690)
    assert P3["B"] == (0.150, 0.060)
    assert D65 == (0.3127, 0.3290)

    assert point_in_triangle(D65[0], D65[1], SRGB)
    assert point_in_triangle(MY_MARK_X, MY_MARK_Y, P3)
    assert not point_in_triangle(MY_MARK_X, MY_MARK_Y, SRGB)

    hx, hy, did_h = clip_to_triangle(MY_MARK_X, MY_MARK_Y, SRGB)
    assert did_h
    assert point_in_triangle(hx, hy, SRGB)

    sx, sy, did_s = soft_map_to_triangle(MY_MARK_X, MY_MARK_Y, SRGB, knee=MY_SOFT_KNEE)
    assert did_s
    assert point_in_triangle(sx, sy, SRGB)

    # 软压落点应比硬裁更靠近白点（出界时不钉在边界上）
    dist_h = np.hypot(hx - D65[0], hy - D65[1])
    dist_s = np.hypot(sx - D65[0], sy - D65[1])
    assert dist_s < dist_h - 1e-6

    # 通道裁 vs 等比缩：两个通道都越界时，硬夹会把 R/G 拧平（色相偏）
    out = np.array([1.25, 1.10, 0.08])  # 偏橙黄、R 与 G 都 >1
    clipped = channel_clip_rgb(out)  # → [1, 1, 0.08]，R/G 被拧成 1
    scaled = hue_preserving_desat(out)  # 比例近似保留
    assert np.allclose(clipped[:2], [1.0, 1.0])
    rg_src = out[0] / out[1]
    rg_clip = clipped[0] / clipped[1]
    rg_scale = scaled[0] / scaled[1]
    assert abs(rg_scale - rg_src) < abs(rg_clip - rg_src)

    # 膝点合理
    assert 0.05 < MY_SOFT_KNEE < 0.98

    print(f"硬裁落点 ≈ ({hx:.4f}, {hy:.4f})")
    print(f"软压落点 ≈ ({sx:.4f}, {sy:.4f})，膝点={MY_SOFT_KNEE}")
    print(f"径向距离：硬裁 {dist_h:.4f}，软压 {dist_s:.4f}")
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
        color=PURPLE,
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


def plot_hard_vs_soft():
    """图 8-1：硬裁切 vs 软压缩，同一出界点两条落点。"""
    # 一串从白点往外的采样点，有的在内、有的在外
    samples = [
        (0.32, 0.40),
        (0.30, 0.48),
        (0.29, 0.54),
        (0.28, 0.58),
        (0.28, 0.62),
        (0.27, 0.66),
        (0.26, 0.70),
    ]
    knee = 0.72

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), layout="constrained")

    # 左：硬裁
    ax = axes[0]
    _setup_xy_axes(ax, "硬裁切（clip）：出界就钉在边界")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.16, lw=1.7)
    _draw_triangle(ax, P3, fill_alpha=0.06, lw=1.5)

    for i, (px, py) in enumerate(samples):
        cx, cy, did = clip_to_triangle(px, py, SRGB)
        ax.plot(px, py, "o", color=WAVE if did else MUTED, ms=7, zorder=6)
        if did:
            ax.annotate(
                "",
                xy=(cx, cy),
                xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.2, mutation_scale=10),
            )
            ax.plot(cx, cy, "s", color=WAVE, ms=6, zorder=6)
        elif i == 0:
            ax.text(px + 0.02, py - 0.03, "界内不动", color=MUTED, fontsize=9)

    ax.text(0.02, 0.88, "出界色全部挤在边界上\n→ 易糊成一片「过曝饱和」", color=WAVE, fontsize=10)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    # 右：软压缩
    ax = axes[1]
    _setup_xy_axes(ax, "软压缩（soft clip）：提前一起往里收")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.16, lw=1.7)
    _draw_triangle(ax, P3, fill_alpha=0.06, lw=1.5)

    for px, py in samples:
        sx, sy, did = soft_map_to_triangle(px, py, SRGB, knee=knee)
        ax.plot(px, py, "o", color=TEAL if did else MUTED, ms=7, zorder=6)
        if did:
            ax.annotate(
                "",
                xy=(sx, sy),
                xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2, mutation_scale=10),
            )
            ax.plot(sx, sy, "D", color=TEAL, ms=6, zorder=6)

    # 示意膝点环：相对边界的 knee 比例
    # 画一条从白点到 P3 环带方向的虚线膝点位置
    demo_p = (0.28, 0.62)
    bx, by = radial_boundary(demo_p[0], demo_p[1], SRGB)
    kx = D65[0] + knee * (bx - D65[0])
    ky = D65[1] + knee * (by - D65[1])
    ax.plot(kx, ky, "*", color=GOLD, ms=14, zorder=7)
    ax.text(kx + 0.02, ky + 0.02, f"膝点≈{knee}", color=GOLD, fontsize=10)
    ax.text(
        0.02,
        0.88,
        "靠近边界的色也略收\n→ 层次更顺，不堵在墙上",
        color=TEAL,
        fontsize=10,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle(
        "同一串颜色：硬裁钉墙 vs 软压留层次",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "示意用径向饱和度；真实 ICC / 显卡管线更复杂，但「钉边界」与「提前压缩」的差别就是这个味道。",
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch08_hard_vs_soft.png")


def plot_intents():
    """图 8-2：四种渲染意图的白话卡片。"""
    fig, ax = plt.subplots(figsize=(11.2, 6.4), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("四种常见意图（ICC rendering intent）· 白话版", color=INK, pad=10)

    cards = [
        (
            0.4,
            5.2,
            "相对色度",
            "Relative colorimetric",
            WAVE,
            SOFT,
            [
                "白点对齐到目标白",
                "能装下的色尽量原样",
                "装不下的 → 裁到边界",
                "照片打印常用默认",
            ],
        ),
        (
            6.2,
            5.2,
            "绝对色度",
            "Absolute colorimetric",
            "#3a5f8c",
            "#e8eef5",
            [
                "不把源白强行拉成目标白",
                "偏纸白/偏屏白会留下来",
                "出界仍裁切",
                "打样、比「纸有多黄」时用",
            ],
        ),
        (
            0.4,
            0.5,
            "感知",
            "Perceptual",
            TEAL,
            TEAL_SOFT,
            [
                "整体压缩进小盒子",
                "宁可人人略淡，保住关系",
                "像把大合照缩小塞进相框",
                "跨色域预览常选它",
            ],
        ),
        (
            6.2,
            0.5,
            "饱和度",
            "Saturation",
            PURPLE,
            "#efe8f6",
            [
                "优先「看起来鲜」",
                "色相可能被拧一点",
                "商务图表、图标更爱用",
                "人像皮肤慎用",
            ],
        ),
    ]

    for x, y, title, en, edge, face, lines in cards:
        box = FancyBboxPatch(
            (x, y),
            5.4,
            4.2,
            boxstyle="round,pad=0.12,rounding_size=0.25",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + 2.7, y + 3.6, title, ha="center", fontsize=15, color=edge, fontweight="bold")
        ax.text(x + 2.7, y + 3.15, en, ha="center", fontsize=10, color=MUTED)
        for i, line in enumerate(lines):
            ax.text(x + 0.35, y + 2.5 - i * 0.55, "· " + line, ha="left", fontsize=11, color=INK)

    fig.text(
        0.5,
        -0.01,
        "记口诀：相对=对齐白再裁；绝对=保留纸色再裁；感知=大家一起挤；饱和=保鲜可能拧相。",
        ha="center",
        va="top",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch08_intents.png")


def plot_before_after():
    """图 8-3：裁切前后对比——保色相降饱和 vs 通道硬夹拧色相。"""
    # 用简化线性 RGB 示意：过饱和橙黄（R、G 都 >1）——通道夹最容易拧相
    src = np.array([1.25, 1.10, 0.08])
    clipped = channel_clip_rgb(src)
    scaled = hue_preserving_desat(src)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.2, 1]},
    )

    # 左：xy 上径向硬裁（保大致色相）
    ax = axes[0]
    px, py = 0.48, 0.42  # 偏橙红、出 sRGB 一点
    # 确认出界；若在内则换点
    if point_in_triangle(px, py, SRGB):
        px, py = 0.55, 0.38
    cx, cy, _ = clip_to_triangle(px, py, SRGB)

    _setup_xy_axes(ax, "宁可降饱和：沿白点往回收")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.18, lw=1.8)
    ax.plot([D65[0], px], [D65[1], py], color=MUTED, lw=1.0, ls=":", zorder=4)
    ax.plot(px, py, "*", color=WAVE, ms=16, zorder=6)
    ax.text(px + 0.02, py + 0.02, "出界色", color=WAVE, fontsize=10)
    ax.plot(cx, cy, "o", color=TEAL, ms=11, zorder=6)
    ax.text(cx + 0.02, cy - 0.04, "裁后（更淡）", color=TEAL, fontsize=10)
    ax.annotate(
        "",
        xy=(cx, cy),
        xytext=(px, py),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5, mutation_scale=12),
    )
    ax.text(
        0.02,
        0.90,
        "色相方向大致不变\n只是更靠近白 → 更「淡」",
        color=INK,
        fontsize=10,
    )

    # 右：色块对比 + 通道夹 vs 等比缩
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("通道硬夹会拧色相（坏例子）", color=INK, pad=8)

    def swatch(ax_, x, y, rgb, label, sub):
        # 显示用：夹到可视范围
        show = np.clip(rgb, 0, 1)
        rect = FancyBboxPatch(
            (x, y),
            2.6,
            2.8,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            facecolor=show,
            edgecolor=INK,
            linewidth=1.2,
        )
        ax_.add_patch(rect)
        ax_.text(x + 1.3, y - 0.45, label, ha="center", fontsize=11, color=INK)
        ax_.text(x + 1.3, y - 0.95, sub, ha="center", fontsize=9, color=MUTED)

    # 源色过饱和：显示时用等比缩预览「原本很鲜的橙黄」
    preview = hue_preserving_desat(src)
    swatch(ax, 0.6, 5.5, preview, "理想鲜色（示意）", "R、G 都曾 >1")
    swatch(ax, 3.7, 5.5, clipped, "按通道夹到 1", "R≈G → 拧成更纯黄")
    swatch(ax, 6.8, 5.5, scaled, "整体比例缩小", "R/G 仍接近原样")

    tips = [
        "生活类比：一杯过浓的果汁。",
        "① 整杯加水稀释 → 味道比例还在（保色相）。",
        "② 只把某几味砍到上限 → 配方比拧了（偏色相）。",
        "照片里皮肤、天空最怕被拧相；图表才偶尔保鲜优先。",
    ]
    for i, line in enumerate(tips):
        ax.text(0.5, 3.6 - i * 0.7, line, ha="left", fontsize=11, color=INK)

    fig.suptitle(
        "裁切前后：降饱和可以；拧色相要小心",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    save_fig(fig, "ch08_before_after.png")


def plot_mine():
    """改这里：试探点的硬裁与软压对照。"""
    px, py = float(MY_MARK_X), float(MY_MARK_Y)
    knee = float(MY_SOFT_KNEE)
    hx, hy, did_h = clip_to_triangle(px, py, SRGB)
    sx, sy, did_s = soft_map_to_triangle(px, py, SRGB, knee=knee)
    in_s = point_in_triangle(px, py, SRGB)
    in_p = point_in_triangle(px, py, P3)

    fig, ax = plt.subplots(figsize=(7.6, 7.4), layout="constrained")
    _setup_xy_axes(ax, f"改这里：试探 ({px:.3f}, {py:.3f})，膝点 {knee:.2f}")
    _draw_horseshoe(ax, fill=True)
    _draw_triangle(ax, SRGB, fill_alpha=0.14, lw=1.6)
    _draw_triangle(ax, P3, fill_alpha=0.07, lw=1.7)

    ax.plot(px, py, "*", color=WAVE, ms=16, zorder=7)
    ax.text(px + 0.02, py + 0.02, "试探点", color=WAVE, fontsize=11)

    if did_h:
        ax.plot(hx, hy, "s", color=WAVE, ms=9, zorder=6)
        ax.annotate(
            "",
            xy=(hx, hy),
            xytext=(px, py),
            arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.3, mutation_scale=11),
        )
        ax.text(hx + 0.015, hy - 0.035, "硬裁", color=WAVE, fontsize=10)

    if did_s:
        ax.plot(sx, sy, "D", color=TEAL, ms=9, zorder=6)
        ax.annotate(
            "",
            xy=(sx, sy),
            xytext=(px, py),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3, mutation_scale=11),
        )
        ax.text(sx + 0.015, sy + 0.02, "软压", color=TEAL, fontsize=10)

    # 膝点标记
    bx, by = radial_boundary(px, py, SRGB)
    kx = D65[0] + knee * (bx - D65[0])
    ky = D65[1] + knee * (by - D65[1])
    ax.plot(kx, ky, "*", color=GOLD, ms=12, zorder=6)
    ax.text(kx - 0.02, ky + 0.03, "膝点", color=GOLD, fontsize=9)

    ax.legend(loc="upper right", frameon=False, fontsize=9)
    verdict = (
        f"sRGB：{'在内' if in_s else '在外'}　"
        f"P3：{'在内' if in_p else '在外'}　"
        f"硬裁{'已动' if did_h else '未动'}　"
        f"软压{'已动' if did_s else '未动'}"
    )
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
    save_fig(fig, "ch08_my_map.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_hard_vs_soft()
    plot_intents()
    plot_before_after()
    plot_mine()
    print("第 8 篇配图已生成。")


if __name__ == "__main__":
    main()
