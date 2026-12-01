"""第 8 篇：UHDR 兼容性 · 相册、社交、导出翻车。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch08_uhdr_compat.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch08_uhdr_compat.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch08_my_compat.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch08_my_compat.png。
# 目标 App 是否「认增益图」：True = 能合成 HDR 预览；False = 只剩底图 SDR。
MY_APP_SUPPORTS_GAINMAP = False
# 导出时是否「剥掉增益图」：True = 转成普通 JPEG；False = 保留 UHDR 容器。
MY_STRIP_GAINMAP = True
# 底图峰值示意（nit，教学圆整）：老软件只能看到这一层。
MY_BASE_PEAK_NITS = 100.0
# 增益图能「再抬」多少倍（相对底图高光区）：越大 → 支持端越亮。
MY_GAIN_BOOST = 4.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"
OK_GREEN = "#2f6f4e"
BAD_RED = "#a33b2b"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def hdr_peak(base_peak, gain_boost, supports, strip):
    """教学示意：最终「看见」的峰值。

    不支持或剥掉增益图 → 只剩底图峰值（≈ SDR 参考白量级）。
    支持且保留 → 底图 × 增益倍数（高光区示意）。
    """
    base = float(base_peak)
    boost = max(float(gain_boost), 1.0)
    if strip or (not supports):
        return base, "SDR 底图"
    return base * boost, "UHDR 合成"


def fig_sandwich():
    """图 8-1：UHDR 像三明治——底图 JPEG + 增益图。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    layers = [
        (0.8, 3.6, 5.4, 1.5, TEAL_SOFT, TEAL, "上层：增益图\n「哪里该再亮多少」"),
        (0.8, 1.6, 5.4, 1.5, SOFT, WAVE, "下层：普通 JPEG 底图\n老软件只认这一层 ≈ SDR"),
    ]
    for x, y, w, h, face, edge, text in layers:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12, color=INK)

    ax.add_patch(
        FancyBboxPatch(
            (6.6, 2.2),
            2.8,
            2.4,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            linewidth=2.0,
        )
    )
    ax.text(
        8.0,
        3.4,
        "一个文件\nUltra HDR /\n增益图 JPEG",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )
    ax.annotate(
        "",
        xy=(6.6, 3.4),
        xytext=(6.3, 3.4),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.8),
    )

    ax.text(
        5.0,
        0.55,
        "生活类比：底图是「普通照片」；增益图是夹层说明「窗边再加亮几档」。\n撕掉夹层 → 只剩普通照片。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    ax.set_title("UHDR 文件像三明治：兼容靠「底下那层」", color=INK, pad=8)
    save_fig(fig, "ch08_sandwich.png")


def fig_two_platforms():
    """图 8-2：Android Ultra HDR 与 Apple 增益图同一思路、不同包装。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))

    cards = [
        (
            axes[0],
            "Android Ultra HDR",
            [
                "JPEG 底图（SDR 可看）",
                "+ 增益图（ISO 21496-1 思路）",
                "相册 / 部分 App 能合成",
                "不认 → 自动只显示底图",
            ],
            TEAL,
            TEAL_SOFT,
        ),
        (
            axes[1],
            "Apple 增益图照片",
            [
                "主图可看（兼容层）",
                "+ 增益图（HEIC 等容器）",
                "系统相册 / 支持端能亮",
                "跨到 Android / 网页常掉层",
            ],
            WAVE,
            SOFT,
        ),
    ]
    for ax, title, bullets, edge, face in cards:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (0.4, 0.6),
                9.2,
                8.6,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.2,
            )
        )
        ax.text(5, 8.6, title, ha="center", va="center", fontsize=14, color=INK, fontweight="bold")
        for i, line in enumerate(bullets):
            y = 7.2 - i * 1.5
            ax.add_patch(Circle((1.3, y), 0.28, facecolor=edge, edgecolor="none"))
            ax.text(1.3, y, str(i + 1), ha="center", va="center", fontsize=9, color=PAPER)
            ax.text(2.0, y, line, ha="left", va="center", fontsize=11, color=INK)

    fig.suptitle("同一条增益图思路 · 两家包装不同", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch08_two_platforms.png")


def fig_export_loss():
    """图 8-3：转普通 JPEG 会丢什么。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    # before
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 1.8),
            3.6,
            3.6,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=2,
        )
    )
    ax.text(2.2, 4.8, "导出前 UHDR", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(2.2, 3.9, "[有] 底图 JPEG", ha="center", fontsize=11, color=INK)
    ax.text(2.2, 3.2, "[有] 增益图", ha="center", fontsize=11, color=TEAL)
    ax.text(2.2, 2.5, "[有] 「我是 HDR」标记", ha="center", fontsize=11, color=TEAL)

    ax.annotate(
        "「另存为普通 JPEG」\n/ 二次压缩 / 截图",
        xy=(7.2, 3.6),
        xytext=(4.4, 3.6),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=2.0),
        fontsize=10,
        color=WAVE,
        ha="center",
        va="center",
    )

    # after
    ax.add_patch(
        FancyBboxPatch(
            (7.2, 1.8),
            4.2,
            3.6,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=WAVE,
            lw=2,
        )
    )
    ax.text(9.3, 4.8, "导出后普通 JPEG", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(9.3, 3.9, "[留] 底图还在（SDR）", ha="center", fontsize=11, color=INK)
    ax.text(9.3, 3.2, "[丢] 增益图没了", ha="center", fontsize=11, color=BAD_RED)
    ax.text(9.3, 2.5, "[丢] HDR 标记没了", ha="center", fontsize=11, color=BAD_RED)

    ax.text(
        6.0,
        0.7,
        "丢的不是「整张照片」，而是「哪里该更亮」那一层。\n画面还能看，只是高光回到普通照片的天花板。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    ax.set_title("转普通 JPEG：兼容层留下，增益层被剥掉", color=INK, pad=6)
    save_fig(fig, "ch08_export_loss.png")


def fig_share_pipeline():
    """图 8-4：分享到不支持 App → 变 SDR。"""
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.3, 2.2, 2.8, 2.4, TEAL_SOFT, TEAL, "手机相册\nUHDR 原片\n（两层齐全）"),
        (4.0, 2.2, 2.8, 2.4, GOLD_SOFT, GOLD, "分享 / 上传\n可能重编码\n或剥元数据"),
        (7.7, 3.4, 2.8, 2.0, SOFT, WAVE, "不支持 App\n只显示底图\n→ 看起来像 SDR"),
        (7.7, 0.6, 2.8, 2.0, TEAL_SOFT, TEAL, "支持 App\n读增益图\n→ 高光能跳"),
        (11.2, 2.2, 2.5, 2.4, PAPER, INK, "你的眼睛\n看见哪一种\n取决于链路"),
    ]
    for x, y, w, h, face, edge, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.8,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color=INK)

    # arrows
    ax.add_patch(
        FancyArrowPatch(
            (3.1, 3.4),
            (4.0, 3.4),
            arrowstyle="->",
            mutation_scale=14,
            color=INK,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (6.8, 3.6),
            (7.7, 4.2),
            arrowstyle="->",
            mutation_scale=14,
            color=WAVE,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (6.8, 3.0),
            (7.7, 1.8),
            arrowstyle="->",
            mutation_scale=14,
            color=TEAL,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (10.5, 4.2),
            (11.2, 3.6),
            arrowstyle="->",
            mutation_scale=12,
            color=MUTED,
            lw=1.3,
            connectionstyle="arc3,rad=-0.15",
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (10.5, 1.6),
            (11.2, 3.0),
            arrowstyle="->",
            mutation_scale=12,
            color=MUTED,
            lw=1.3,
            connectionstyle="arc3,rad=0.15",
        )
    )

    ax.set_title("同一文件：链路认不认增益图，观感完全不同", color=INK, pad=6)
    save_fig(fig, "ch08_share_pipeline.png")


def fig_tag_analogy():
    """图 8-5：与色域「标签」类比。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5))

    # left: color tag
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.8),
            9.0,
            8.2,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=SOFT,
            edgecolor=WAVE,
            lw=2,
        )
    )
    ax.text(5, 8.4, "色域专题：色彩标签", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(
        5,
        6.6,
        "RGB 数字还在\n撕掉 / 贴错 ICC\n→ 颜色发灰、发艳、发飘",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )
    ax.text(
        5,
        3.2,
        "类比：快递箱上的\n「配方说明书」丢了\n原料还在，味道不对",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )

    # right: gainmap tag
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.8),
            9.0,
            8.2,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=2,
        )
    )
    ax.text(5, 8.4, "本篇：增益图层", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(
        5,
        6.6,
        "底图像素还在\n剥掉增益图 / 不认\n→ 高光回落到 SDR",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )
    ax.text(
        5,
        3.2,
        "类比：三明治夹层丢了\n面包还在，只是\n「再加亮」的说明没了",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )

    fig.suptitle("对照记：色域丢「标签」偏色；UHDR 丢「增益层」变暗平", color=INK, fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch08_tag_analogy.png")


def fig_compat_matrix():
    """图 8-6：常见场景兼容示意（教学圆整，非厂商实测表）。"""
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    headers = ["场景", "增益图还在吗？", "你大概看见"]
    rows = [
        ("本机系统相册（支持端）", "在", "HDR 高光"),
        ("支持 UHDR 的聊天 App", "多半在", "HDR 或接近"),
        ("老版 / 不支持的 App", "当没有", "只有 SDR 底图"),
        ("网页随便另存 JPEG", "常被剥掉", "SDR"),
        ("截图 / 录屏再发", "几乎必丢", "SDR"),
        ("打印店收普通 JPEG", "已无", "SDR"),
    ]

    # header
    col_x = [0.3, 3.6, 7.0]
    widths = [3.2, 3.2, 2.6]
    y0 = 6.2
    for i, h in enumerate(headers):
        ax.add_patch(
            Rectangle(
                (col_x[i], y0),
                widths[i],
                0.55,
                facecolor=INK,
                edgecolor=INK,
                lw=0.8,
            )
        )
        ax.text(
            col_x[i] + widths[i] / 2,
            y0 + 0.27,
            h,
            ha="center",
            va="center",
            fontsize=11,
            color=PAPER,
        )

    for r, (a, b, c) in enumerate(rows):
        y = y0 - 0.7 - r * 0.7
        face = PAPER if r % 2 == 0 else "#f3efe6"
        for i, val in enumerate((a, b, c)):
            ax.add_patch(
                Rectangle(
                    (col_x[i], y),
                    widths[i],
                    0.65,
                    facecolor=face,
                    edgecolor="#d9d0c0",
                    lw=0.8,
                )
            )
            color = INK
            if i == 2:
                color = TEAL if "HDR" in val else WAVE
            ax.text(
                col_x[i] + widths[i] / 2,
                y + 0.32,
                val,
                ha="center",
                va="center",
                fontsize=10,
                color=color,
            )

    ax.text(
        5.0,
        0.35,
        "教学示意，不是某品牌官方兼容表。口诀：谁剥层、谁不认，高光就回 SDR。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    ax.set_title("相册 / 社交 / 导出：常见翻车地图", color=INK, pad=4)
    save_fig(fig, "ch08_compat_matrix.png")


def fig_peak_bars():
    """图 8-7：支持 vs 不支持时的「看见峰值」对照。"""
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    base = 100.0
    boost = 5.0
    peaks = [base, base * boost, base]  # 底图 / 支持合成 / 不支持
    labels = ["底图 alone\n（老软件）", "支持端合成\n（UHDR）", "不支持 App\n（当 SDR）"]
    colors = [MUTED, TEAL, WAVE]
    bars = ax.bar([0, 1, 2], peaks, color=colors, width=0.55, edgecolor=INK, linewidth=0.8)
    ax.axhline(100, color=GOLD, ls="--", lw=1.3, label="SDR 参考白示意 ≈ 100 nit")
    for bar, p in zip(bars, peaks):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            p + 12,
            f"{p:.0f} nit",
            ha="center",
            va="bottom",
            fontsize=11,
            color=INK,
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("教学示意峰值（nit）")
    ax.set_ylim(0, base * boost * 1.25)
    ax.set_title("同一文件：认不认增益图，峰值差一截")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    finish(ax)
    save_fig(fig, "ch08_peak_bars.png")


def fig_mine():
    """改这里 → ch08_my_compat.png。"""
    seen, mode = hdr_peak(
        MY_BASE_PEAK_NITS,
        MY_GAIN_BOOST,
        MY_APP_SUPPORTS_GAINMAP,
        MY_STRIP_GAINMAP,
    )
    full = MY_BASE_PEAK_NITS * max(MY_GAIN_BOOST, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    # layers status
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 4.2),
            9.0,
            2.8,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT if (not MY_STRIP_GAINMAP) else SOFT,
            edgecolor=TEAL if (not MY_STRIP_GAINMAP) else WAVE,
            lw=2,
        )
    )
    gain_txt = "增益图：已保留" if not MY_STRIP_GAINMAP else "增益图：已剥掉"
    app_txt = "App：支持合成" if MY_APP_SUPPORTS_GAINMAP else "App：不支持 / 当没有"
    ax.text(5, 6.2, "你的导出 + 分享配方", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(5, 5.3, gain_txt, ha="center", fontsize=12, color=INK)
    ax.text(5, 4.6, app_txt, ha="center", fontsize=12, color=INK)

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.6),
            9.0,
            3.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            lw=1.8,
        )
    )
    ax.text(
        5,
        2.3,
        f"最终看见：{mode}\n示意峰值 ≈ {seen:.0f} nit\n（完整 UHDR 可达 ≈ {full:.0f} nit）",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )

    ax = axes[1]
    vals = [MY_BASE_PEAK_NITS, full, seen]
    labs = ["底图", "完整合成", "你现在看见"]
    cols = [MUTED, TEAL, WAVE if seen <= MY_BASE_PEAK_NITS + 1e-6 else TEAL]
    ax.bar([0, 1, 2], vals, color=cols, width=0.55, edgecolor=INK, lw=0.8)
    ax.axhline(100, color=GOLD, ls="--", lw=1.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labs)
    ax.set_ylabel("nit（教学）")
    ax.set_title("改参数：剥层 / 不支持 → 看见值掉回底图")
    for i, v in enumerate(vals):
        ax.text(i, v + max(full, 100) * 0.03, f"{v:.0f}", ha="center", fontsize=10, color=INK)
    finish(ax)

    fig.suptitle("改这里：模拟「导出剥层」与「App 认不认」", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch08_my_compat.png")


def self_check():
    """固定抽检：剥层 / 不支持 → 峰值回底图；支持且保留 → 放大。"""
    base, boost = 100.0, 4.0
    sdr, mode_sdr = hdr_peak(base, boost, supports=False, strip=False)
    assert abs(sdr - base) < 1e-9, "不支持时应只见底图"
    assert "SDR" in mode_sdr

    stripped, mode_strip = hdr_peak(base, boost, supports=True, strip=True)
    assert abs(stripped - base) < 1e-9, "剥掉增益图应只见底图"
    assert "SDR" in mode_strip

    hdr, mode_hdr = hdr_peak(base, boost, supports=True, strip=False)
    assert abs(hdr - base * boost) < 1e-9, "支持且保留应得到合成峰值"
    assert "UHDR" in mode_hdr
    assert hdr > sdr

    # 「改这里」：boost 至少按 1 计
    assert MY_GAIN_BOOST >= 1.0, "增益倍数教学上应 ≥ 1"
    assert MY_BASE_PEAK_NITS > 0

    mine, _ = hdr_peak(
        MY_BASE_PEAK_NITS,
        MY_GAIN_BOOST,
        MY_APP_SUPPORTS_GAINMAP,
        MY_STRIP_GAINMAP,
    )
    if MY_STRIP_GAINMAP or (not MY_APP_SUPPORTS_GAINMAP):
        assert abs(mine - MY_BASE_PEAK_NITS) < 1e-9
    else:
        assert abs(mine - MY_BASE_PEAK_NITS * MY_GAIN_BOOST) < 1e-9

    print("自检通过")


def main():
    use_style()
    fig_sandwich()
    fig_two_platforms()
    fig_export_loss()
    fig_share_pipeline()
    fig_tag_analogy()
    fig_compat_matrix()
    fig_peak_bars()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
