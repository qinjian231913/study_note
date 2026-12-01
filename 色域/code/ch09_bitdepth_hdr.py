"""第 9 篇：色域、位深与 HDR · 三件别搅在一起。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch09_bitdepth_hdr.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch09_bitdepth_hdr.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch09_my_bitdepth.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch09_my_bitdepth.png。
# 位深：每个通道用几位整数编码（常见 8 / 10）。
MY_BITS = 8
# 「色域宽度」示意倍率：1.0 ≈ sRGB 量级；约 1.3 ≈ P3；约 1.7 ≈ Rec.2020。
# 倍率越大，同样位数下台阶越粗，banding 越明显。
MY_GAMUT_WIDTH = 1.7
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PURPLE = "#6b4c9a"
GOLD = "#b8860b"
REC = "#3d5a80"
SKY = "#4a7c9b"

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
    "color": REC,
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


def levels_for_bits(bits):
    """n bit → 2^n 个整数台阶。"""
    return 1 << int(bits)


def step_size(gamut_width, bits):
    """示意：色域宽度 / (台阶数 - 1)。宽度越大、位数越少 → 台阶越粗。"""
    n = levels_for_bits(bits)
    return float(gamut_width) / max(n - 1, 1)


def quantize_ramp(ramp, bits):
    """把 0~1 的平滑渐变量化到 n bit。"""
    n = levels_for_bits(bits)
    q = np.round(ramp * (n - 1)) / (n - 1)
    return q


def banding_score(gamut_width, bits):
    """示意分数：台阶越粗，分数越高（越容易看出 banding）。"""
    return step_size(gamut_width, bits) * 1000.0


def self_check():
    """锁住原色、位数台阶、宽色域与粗台阶的关系、改这里范围。"""
    assert SRGB["R"] == (0.64, 0.33)
    assert SRGB["G"] == (0.30, 0.60)
    assert SRGB["B"] == (0.15, 0.06)
    assert P3["R"] == (0.680, 0.320)
    assert REC2020["R"] == (0.708, 0.292)
    assert REC2020["G"] == (0.170, 0.797)
    assert REC2020["B"] == (0.131, 0.046)
    assert D65 == (0.3127, 0.3290)

    assert levels_for_bits(8) == 256
    assert levels_for_bits(10) == 1024
    assert levels_for_bits(10) == 4 * levels_for_bits(8)

    # 同样「色域宽度」下，10 bit 台阶应比 8 bit 细
    w = 1.7
    assert step_size(w, 10) < step_size(w, 8) / 3.5

    # 同样 8 bit，更宽色域 → 台阶更粗
    assert step_size(1.7, 8) > step_size(1.0, 8)

    # 宽色域 + 8 bit 的 banding 示意分数，应高于窄色域 + 10 bit
    assert banding_score(1.7, 8) > banding_score(1.0, 10)

    assert MY_BITS in (8, 10, 12) or (6 <= MY_BITS <= 16)
    assert 0.5 <= MY_GAMUT_WIDTH <= 2.5

    print(f"8 bit 台阶数 = {levels_for_bits(8)}，10 bit = {levels_for_bits(10)}")
    print(
        f"示意步长：宽色域×8bit={step_size(1.7, 8):.6f}，"
        f"宽色域×10bit={step_size(1.7, 10):.6f}，"
        f"窄色域×8bit={step_size(1.0, 8):.6f}"
    )
    print(f"改这里：MY_BITS={MY_BITS}，MY_GAMUT_WIDTH={MY_GAMUT_WIDTH}")
    print("自检通过")


def _draw_quantized_bar(ax, y0, h, bits, title, accent, show_ticks=True):
    """在 axes 上画一条量化后的灰阶条（示意 banding）。"""
    width_px = 512
    x = np.linspace(0, 1, width_px)
    q = quantize_ramp(x, bits)
    # 做成图像条
    img = np.tile(q[np.newaxis, :], (24, 1))
    ax.imshow(
        img,
        aspect="auto",
        cmap="gray",
        vmin=0,
        vmax=1,
        extent=[0, 1, y0, y0 + h],
        interpolation="nearest",
        zorder=2,
    )
    ax.add_patch(
        Rectangle(
            (0, y0),
            1,
            h,
            fill=False,
            edgecolor=accent,
            linewidth=1.6,
            zorder=3,
        )
    )
    ax.text(-0.02, y0 + h / 2, title, ha="right", va="center", fontsize=11, color=accent)
    if show_ticks:
        n = levels_for_bits(bits)
        # 只标少量刻度，避免糊成一团
        for k in (0, n // 4, n // 2, 3 * n // 4, n - 1):
            t = k / (n - 1)
            ax.plot([t, t], [y0 - 0.02, y0], color=MUTED, lw=0.7, zorder=1)
        ax.text(
            1.02,
            y0 + h / 2,
            f"{n} 级",
            ha="left",
            va="center",
            fontsize=10,
            color=MUTED,
        )


def plot_banding():
    """图 9-1：同样渐变，8 bit vs 10 bit；宽色域让 8 bit 更易见台阶。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4), layout="constrained")

    # 左：位数对比
    ax = axes[0]
    ax.set_xlim(-0.35, 1.25)
    ax.set_ylim(-0.15, 1.15)
    ax.axis("off")
    ax.set_title("同一段平滑渐变：8 bit vs 10 bit", color=INK, pad=8)

    _draw_quantized_bar(ax, 0.72, 0.22, 8, "8 bit", WAVE)
    _draw_quantized_bar(ax, 0.32, 0.22, 10, "10 bit", TEAL)

    # 放大局部：取中间一段，用柱状示意「台阶高度」
    ax.text(0.5, 0.12, "台阶数：8 bit → 256；10 bit → 1024（约 4 倍细）",
            ha="center", fontsize=11, color=INK)
    ax.text(
        0.5,
        0.02,
        "生活类比：电梯楼层少 → 两层之间落差大，容易「一顿一顿」。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )

    # 右：宽色域 + 8 bit 更易 banding
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("色域变宽 + 仍用 8 bit → 台阶更「粗」", color=INK, pad=8)

    cards = [
        (0.4, 5.5, "窄色域 · 8 bit", WAVE, SOFT,
         ["盒子小，256 级还够用", "常见：网页 sRGB JPEG", "渐变天空较少「一层层」"]),
        (5.1, 5.5, "宽色域 · 8 bit", GOLD, "#fff3e0",
         ["盒子大，同样 256 级", "每级跨度更大", "高饱和渐变易 banding"]),
        (0.4, 0.6, "宽色域 · 10 bit", TEAL, TEAL_SOFT,
         ["盒子大，但台阶约 4×", "UHD / HDR 片源常见", "减轻「海报化」"]),
        (5.1, 0.6, "记一句", PURPLE, "#efe8f6",
         ["广色域 ≠ 自动更顺", "宽了往往要加位深", "位深管「台阶细不细」"]),
    ]
    for x, y, title, edge, face, lines in cards:
        box = FancyBboxPatch(
            (x, y),
            4.4,
            3.8,
            boxstyle="round,pad=0.1,rounding_size=0.22",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + 2.2, y + 3.2, title, ha="center", fontsize=12, color=edge, fontweight="bold")
        for i, line in enumerate(lines):
            ax.text(x + 0.3, y + 2.4 - i * 0.65, "· " + line, ha="left", fontsize=10, color=INK)

    fig.suptitle(
        "位深决定台阶有多细；色域变宽会让同样位数「显得更粗」",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "示意用线性量化灰阶。真实显示还有伽马 / PQ、抖动（dither）等；味道是：盒子大了，整数台阶更显眼。",
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch09_banding.png")


def plot_two_axes():
    """图 9-2：色度平面（色域） vs 亮度轴（HDR）。"""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.6, 5.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.15, 0.95]},
    )

    # 左：色度平面上的三角
    ax = axes[0]
    ax.set_xlim(-0.02, 0.82)
    ax.set_ylim(-0.02, 0.92)
    ax.set_aspect("equal")
    ax.set_xlabel("x（CIE 1931）")
    ax.set_ylabel("y（CIE 1931）")
    ax.set_title("色域轴：色度平面上的「盒子宽不宽」", color=INK)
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
    ax.plot(locus[:, 0], locus[:, 1], color=INK, lw=1.5, zorder=3)
    ax.plot(
        [locus[-1, 0], locus[0, 0]],
        [locus[-1, 1], locus[0, 1]],
        color=PURPLE,
        lw=1.5,
        zorder=3,
    )

    for space, alpha, lw in (
        (SRGB, 0.18, 1.6),
        (P3, 0.10, 1.5),
        (REC2020, 0.06, 1.7),
    ):
        pts = np.array([space["R"], space["G"], space["B"], space["R"]], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color=space["color"], lw=lw, zorder=4, label=space["name"])
        ax.fill(pts[:, 0], pts[:, 1], color=space["color"], alpha=alpha, zorder=2)

    ax.plot(D65[0], D65[1], "o", color=INK, ms=6, zorder=5)
    ax.text(D65[0] + 0.02, D65[1] - 0.04, "D65", fontsize=10, color=INK)
    ax.text(
        0.02,
        0.88,
        "平面上走：更鲜、更广\n不管「能有多亮」",
        color=INK,
        fontsize=10,
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    finish(ax)

    # 右：亮度轴示意
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("HDR 轴：亮度「能拉多开」", color=INK, pad=8)

    # SDR 短柱 vs HDR 长柱
    ax.add_patch(Rectangle((1.2, 1.2), 2.4, 3.2, facecolor=SOFT, edgecolor=WAVE, lw=1.8))
    ax.text(2.4, 4.7, "SDR", ha="center", fontsize=13, color=WAVE, fontweight="bold")
    ax.text(2.4, 2.6, "约几十～\n几百 nit\n量级", ha="center", fontsize=11, color=INK)

    ax.add_patch(Rectangle((5.8, 1.2), 2.8, 7.2, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.8))
    ax.text(7.2, 8.7, "HDR", ha="center", fontsize=13, color=TEAL, fontweight="bold")
    ax.text(7.2, 5.0, "暗部更暗\n亮部更亮\n（nit 跨度大）", ha="center", fontsize=11, color=INK)

    ax.annotate(
        "",
        xy=(7.2, 1.2),
        xytext=(7.2, 8.4),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4),
    )
    ax.text(8.9, 4.8, "亮度轴", rotation=90, va="center", fontsize=12, color=INK)

    ax.text(
        5.0,
        0.35,
        "HDR ≠「颜色更鲜」；那是色域的事。\nHDR 主攻明暗能拉开多远。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )

    fig.suptitle(
        "两根轴：色度平面（宽色域）× 亮度轴（HDR）",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "口诀：色域看「横着的盒子」；HDR 看「竖着的明暗尺子」。常捆在一起卖，但是两件货。",
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch09_two_axes.png")


def plot_rec2100():
    """图 9-3：Rec.2100 = 大色域 + PQ/HLG（点到为止）。"""
    fig, ax = plt.subplots(figsize=(11.2, 6.2), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("Rec.2100：把「大色域」和「HDR 传递」捆成一套", color=INK, pad=10)

    # 左：Rec.2020 色域块
    box_g = FancyBboxPatch(
        (0.5, 2.2),
        4.6,
        6.2,
        boxstyle="round,pad=0.12,rounding_size=0.25",
        facecolor=SOFT,
        edgecolor=WAVE,
        linewidth=2.0,
    )
    ax.add_patch(box_g)
    ax.text(2.8, 7.8, "色域半边", ha="center", fontsize=14, color=WAVE, fontweight="bold")
    ax.text(2.8, 7.15, "常用 Rec.2020 原色", ha="center", fontsize=11, color=MUTED)
    for i, line in enumerate(
        [
            "R (0.708, 0.292)",
            "G (0.170, 0.797)",
            "B (0.131, 0.046)",
            "白点 D65",
            "→ 色度平面上的大三角",
        ]
    ):
        ax.text(0.9, 6.3 - i * 0.7, "· " + line, ha="left", fontsize=12, color=INK)

    # 加号
    ax.text(5.6, 5.3, "+", ha="center", va="center", fontsize=36, color=INK, fontweight="bold")

    # 右：传递函数块
    box_t = FancyBboxPatch(
        (6.6, 2.2),
        4.8,
        6.2,
        boxstyle="round,pad=0.12,rounding_size=0.25",
        facecolor=TEAL_SOFT,
        edgecolor=TEAL,
        linewidth=2.0,
    )
    ax.add_patch(box_t)
    ax.text(9.0, 7.8, "亮度半边", ha="center", fontsize=14, color=TEAL, fontweight="bold")
    ax.text(9.0, 7.15, "PQ 或 HLG（二选一打包）", ha="center", fontsize=11, color=MUTED)
    for i, line in enumerate(
        [
            "PQ：按绝对亮度编码",
            "HLG：广播友好的相对曲线",
            "管的是「多亮 / 多暗」",
            "本篇不展开公式",
            "留给 HDR 专题细讲",
        ]
    ):
        ax.text(7.0, 6.3 - i * 0.7, "· " + line, ha="left", fontsize=12, color=INK)

    # 底部结果条
    box_r = FancyBboxPatch(
        (1.5, 0.35),
        9.0,
        1.5,
        boxstyle="round,pad=0.1,rounding_size=0.2",
        facecolor="#efe8f6",
        edgecolor=PURPLE,
        linewidth=1.8,
    )
    ax.add_patch(box_r)
    ax.text(
        6.0,
        1.1,
        "Rec.2100 ≈ Rec.2020 色域 +（PQ 或 HLG）",
        ha="center",
        va="center",
        fontsize=14,
        color=PURPLE,
        fontweight="bold",
    )

    # 箭头指向底部
    ax.annotate(
        "",
        xy=(6.0, 1.95),
        xytext=(2.8, 2.2),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.4),
    )
    ax.annotate(
        "",
        xy=(6.0, 1.95),
        xytext=(9.0, 2.2),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4),
    )

    fig.text(
        0.5,
        -0.02,
        "宣传语里的「HDR + 广色域」常常就是这套捆包。拆开记：一边是三角，一边是亮度曲线。",
        ha="center",
        va="top",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch09_rec2100.png")


def plot_mine():
    """改这里：自选位深 × 色域宽度，看台阶粗细与 banding 示意。"""
    bits = int(MY_BITS)
    width = float(MY_GAMUT_WIDTH)
    n = levels_for_bits(bits)
    step = step_size(width, bits)
    score = banding_score(width, bits)

    # 对照：同一宽度的 8/10，以及窄色域 8 bit
    ref_rows = [
        ("本篇默认宽×8", 1.7, 8),
        ("本篇默认宽×10", 1.7, 10),
        ("窄色域×8", 1.0, 8),
        ("你的改这里", width, bits),
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1]},
    )

    # 左：量化条
    ax = axes[0]
    ax.set_xlim(-0.4, 1.3)
    ax.set_ylim(-0.1, 1.2)
    ax.axis("off")
    ax.set_title(f"改这里：{bits} bit × 宽度 {width:.2f}", color=INK, pad=8)
    _draw_quantized_bar(ax, 0.55, 0.28, bits, f"{bits} bit", WAVE)
    ax.text(
        0.5,
        0.25,
        f"台阶数 = {n}\n示意步长 ≈ {step:.5f}\nbanding 示意分 ≈ {score:.1f}",
        ha="center",
        fontsize=12,
        color=INK,
    )
    ax.text(
        0.5,
        0.02,
        "分数只是「步长×1000」的教具，不是行业指标。",
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    # 右：对照柱
    ax = axes[1]
    labels = [r[0] for r in ref_rows]
    scores = [banding_score(r[1], r[2]) for r in ref_rows]
    colors = [MUTED, TEAL, WAVE, GOLD]
    ys = np.arange(len(labels))
    ax.barh(ys, scores, color=colors, height=0.55, edgecolor=INK, linewidth=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("banding 示意分（越高越容易看出台阶）")
    ax.set_title("对照：宽+8 / 宽+10 / 窄+8 / 你的设置", color=INK)
    ax.invert_yaxis()
    for y, s in zip(ys, scores):
        ax.text(s + 0.05, y, f"{s:.1f}", va="center", fontsize=10, color=INK)
    finish(ax)
    ax.axhline(0, color=MUTED, lw=0)  # finish 画了 y=0，这里柱图不需要；保持一致即可

    fig.suptitle(
        "改这里：调位深与色域宽度，看台阶粗细怎么变",
        fontsize=14,
        color=INK,
        y=1.02,
    )
    save_fig(fig, "ch09_my_bitdepth.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_banding()
    plot_two_axes()
    plot_rec2100()
    plot_mine()
    print("第 9 篇配图已生成。")


if __name__ == "__main__":
    main()
