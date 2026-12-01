"""第 10 篇：动图遇上 HDR · 封面增益图与视频色调。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch10_motion_hdr.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch10_motion_hdr.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch10_my_motion_hdr.png；课文对照图按固定参数重画。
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
# 只影响 ch10_my_motion_hdr.png。
# 转换后是否还保留封面增益图（UHDR 高光）：True = 封面仍可合成 HDR。
MY_KEEP_GAINMAP = False
# 转换后是否还保留短视频轨：True = 长按还能动。
MY_KEEP_MOTION = True
# 视频轨本身是不是 HDR（HLG/PQ 一类）：True = 轨上带 HDR 传递曲线。
MY_VIDEO_IS_HDR = True
# 预览端有没有做色调映射：False + 视频是 HDR → 预览发灰（常见翻车）。
MY_PREVIEW_TONE_MAP = False
# 封面底图峰值示意（nit，教学圆整）。
MY_BASE_PEAK_NITS = 100.0
# 增益倍数（封面高光区示意）。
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
PURPLE_SOFT = "#efe8f6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def cover_peak(base_peak, gain_boost, keep_gainmap):
    """封面「看见」峰值：保留增益图 → 底 × boost；否则只剩底图。"""
    base = float(base_peak)
    boost = max(float(gain_boost), 1.0)
    if keep_gainmap:
        return base * boost, "封面 HDR（增益合成）"
    return base, "封面 SDR（无底图）"


def outcome_label(keep_gainmap, keep_motion):
    """四象限口令：亮不亮 × 动不动。"""
    if keep_gainmap and keep_motion:
        return "完整：能动 + 封面高亮"
    if keep_motion and (not keep_gainmap):
        return "半残：能动但不（怎么）高亮"
    if keep_gainmap and (not keep_motion):
        return "半残：高亮但不动"
    return "双丢：普通静图 SDR"


def video_preview_mode(video_is_hdr, tone_map):
    """短视频预览观感（教学开关）。"""
    if not video_is_hdr:
        return "视频 SDR，预览正常偏平"
    if tone_map:
        return "HDR 视频 + 色调映射，预览可看"
    return "HDR 视频无映射 → 预览发灰"


def fig_two_tracks():
    """图 10-1：一个动图文件 = 封面轨 + 视频轨，彼此独立。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # container
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.5),
            9.2,
            5.5,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            linewidth=2.0,
        )
    )
    ax.text(
        5.0,
        5.55,
        "一个 Live Photo / Motion Photo 文件",
        ha="center",
        fontsize=13,
        color=INK,
        fontweight="bold",
    )

    # cover track
    ax.add_patch(
        FancyBboxPatch(
            (0.8, 2.85),
            4.0,
            2.2,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=WAVE,
            linewidth=2.0,
        )
    )
    ax.text(2.8, 4.55, "封面轨（静图）", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(
        2.8,
        3.7,
        "可能带增益图\n→ 相册里「跳」的高光\n管的是「亮不亮」",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )

    # video track
    ax.add_patch(
        FancyBboxPatch(
            (5.2, 2.85),
            4.0,
            2.2,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(7.2, 4.55, "视频轨（短片）", ha="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(
        7.2,
        3.7,
        "一两秒画面 + 常有声音\n→ 长按「会动」\n管的是「动不动」",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )

    ax.annotate(
        "",
        xy=(5.15, 3.95),
        xytext=(4.85, 3.95),
        arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.6),
    )
    ax.text(5.0, 4.25, "正交", ha="center", fontsize=10, color=MUTED)

    ax.add_patch(
        FancyBboxPatch(
            (1.2, 0.85),
            7.6,
            1.55,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=PAPER,
            edgecolor=MUTED,
            linewidth=1.4,
        )
    )
    ax.text(
        5.0,
        1.6,
        "口诀：增益图 ≠ 视频轨。丢一层 ≠ 丢另一层。\n跨平台转换时，两边常被分开剥。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.set_title("封面增益与短视频：两条独立管子", color=INK, pad=6)
    save_fig(fig, "ch10_two_tracks.png")


def fig_orthogonal_matrix():
    """图 10-2：亮 × 动 四象限。"""
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    cells = [
        (0.6, 5.2, 4.2, 3.8, TEAL_SOFT, TEAL, "能动 + 高亮\n（理想完整）", "增益图在\n视频轨在"),
        (5.2, 5.2, 4.2, 3.8, SOFT, WAVE, "能动 + 不高亮\n（常见半残 A）", "增益图丢了\n视频还在"),
        (0.6, 0.8, 4.2, 3.8, GOLD_SOFT, GOLD, "高亮 + 不动\n（常见半残 B）", "增益图还在\n视频轨丢了"),
        (5.2, 0.8, 4.2, 3.8, "#f0ebe3", MUTED, "不动 + 不高亮\n（双丢）", "只剩普通静图"),
    ]
    for x, y, w, h, face, edge, title, sub in cells:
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
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=12, color=INK, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=11, color=MUTED)

    ax.text(5.0, 9.55, "跨平台转换：四种「看见」", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(0.4, 9.1, "↑ 封面更亮", fontsize=10, color=WAVE, rotation=90, va="center")
    ax.text(5.0, 0.25, "→ 更能「动」", ha="center", fontsize=10, color=TEAL)
    save_fig(fig, "ch10_orthogonal.png")


def fig_convert_loss():
    """图 10-3：两条常见翻车路径对照。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))

    # path A
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("半残 A：能动但不（怎么）高亮", color=WAVE, fontsize=12, pad=4)

    boxes_a = [
        (1.0, 7.2, "原文件\n封面增益 + 视频", TEAL_SOFT, TEAL),
        (1.0, 4.2, "社交 App 重编码\n剥掉增益图", SOFT, WAVE),
        (1.0, 1.2, "结果：长按能动\n封面变普通 SDR", GOLD_SOFT, GOLD),
    ]
    for x, y, text, face, edge in boxes_a:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                8.0,
                2.0,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                lw=1.8,
            )
        )
        ax.text(5.0, y + 1.0, text, ha="center", va="center", fontsize=11, color=INK)
    for y0, y1 in ((7.2, 6.2), (4.2, 3.2)):
        ax.annotate(
            "",
            xy=(5.0, y1),
            xytext=(5.0, y0),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5),
        )

    # path B
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("半残 B：高亮但不动", color=TEAL, fontsize=12, pad=4)

    boxes_b = [
        (1.0, 7.2, "原文件\n封面增益 + 视频", TEAL_SOFT, TEAL),
        (1.0, 4.2, "「另存为照片」\n只导出封面", SOFT, WAVE),
        (1.0, 1.2, "结果：仍可能很亮\n但长按不再动", GOLD_SOFT, GOLD),
    ]
    for x, y, text, face, edge in boxes_b:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                8.0,
                2.0,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                lw=1.8,
            )
        )
        ax.text(5.0, y + 1.0, text, ha="center", va="center", fontsize=11, color=INK)
    for y0, y1 in ((7.2, 6.2), (4.2, 3.2)):
        ax.annotate(
            "",
            xy=(5.0, y1),
            xytext=(5.0, y0),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5),
        )

    fig.suptitle("同一起点，两条剥层路径 → 两种「半残」", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch10_convert_loss.png")


def fig_gray_preview():
    """图 10-4：HLG/PQ 短视频在无映射预览上发灰。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))

    # left: HDR codes shown as mid-gray wash
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    # washed rectangle simulating gray look
    wash = np.linspace(0.55, 0.72, 80)
    wash2d = np.tile(wash, (60, 1))
    ax.imshow(wash2d, extent=[0.8, 9.2, 1.2, 6.5], cmap="gray", vmin=0, vmax=1, aspect="auto")
    ax.add_patch(Rectangle((0.8, 1.2), 8.4, 5.3, fill=False, edgecolor=WAVE, lw=2))
    ax.text(5.0, 7.2, "无色调映射的预览", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(
        5.0,
        0.45,
        "HLG/PQ 代码被当 SDR 伽马硬啃\n→ 中间调发灰、高光不「跳」",
        ha="center",
        fontsize=10,
        color=INK,
    )

    # right: after tone map — brighter window strip
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    base = np.linspace(0.22, 0.48, 80)
    img = np.tile(base, (60, 1))
    # bright window band
    img[:, 48:72] = np.linspace(0.75, 0.98, 24)
    ax.imshow(img, extent=[0.8, 9.2, 1.2, 6.5], cmap="gray", vmin=0, vmax=1, aspect="auto")
    ax.add_patch(Rectangle((0.8, 1.2), 8.4, 5.3, fill=False, edgecolor=TEAL, lw=2))
    ax.text(5.0, 7.2, "正确色调映射后", ha="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(
        5.0,
        0.45,
        "把 HDR 亮度「塞进」SDR 屏\n→ 对比回来，窗边重新跳",
        ha="center",
        fontsize=10,
        color=INK,
    )

    fig.suptitle("短视频是 HLG/PQ 时：预览发灰，多半是映射没跟上", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch10_gray_preview.png")


def fig_share_pipeline():
    """图 10-5：原文件 → 转换分叉 → 四种结果。"""
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.4, 3.2),
            2.8,
            2.2,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            lw=2,
        )
    )
    ax.text(1.8, 4.3, "原文件\n增益封面\n+ 短视频", ha="center", va="center", fontsize=11, color=INK)

    ax.annotate("", xy=(4.0, 4.3), xytext=(3.3, 4.3), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))

    ax.add_patch(
        FancyBboxPatch(
            (4.0, 3.2),
            2.6,
            2.2,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            facecolor=PAPER,
            edgecolor=MUTED,
            lw=1.6,
        )
    )
    ax.text(5.3, 4.3, "跨平台转换\n重编码 / 另存\n / 只抽静图", ha="center", va="center", fontsize=10, color=INK)

    outs = [
        (8.0, 6.2, "完整", TEAL_SOFT, TEAL),
        (8.0, 4.4, "能动不高亮", SOFT, WAVE),
        (8.0, 2.6, "高亮不动", GOLD_SOFT, GOLD),
        (8.0, 0.8, "双丢 SDR", "#f0ebe3", MUTED),
    ]
    for x, y, label, face, edge in outs:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.4,
                1.4,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor=face,
                edgecolor=edge,
                lw=1.6,
            )
        )
        ax.text(x + 1.7, y + 0.7, label, ha="center", va="center", fontsize=11, color=INK)
        ax.annotate(
            "",
            xy=(x, y + 0.7),
            xytext=(6.7, 4.3),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1, connectionstyle="arc3,rad=0.05"),
        )

    ax.set_title("转换时「增益」与「动效」可被分开剥掉", color=INK, pad=4)
    save_fig(fig, "ch10_share_pipeline.png")


def fig_peak_vs_motion():
    """图 10-6：封面峰值柱 + 是否还能动。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))

    ax = axes[0]
    base, boost = 100.0, 4.0
    peaks = [base * boost, base, base * boost, base]
    labels = ["完整\n（增益在）", "能动半残\n（增益丢）", "高亮半残\n（视频丢）", "双丢"]
    colors = [TEAL, WAVE, TEAL, MUTED]
    bars = ax.bar([0, 1, 2, 3], peaks, color=colors, width=0.6, edgecolor=INK, lw=0.8)
    ax.axhline(100, color=GOLD, ls="--", lw=1.2, label="SDR≈100 nit")
    for bar, p in zip(bars, peaks):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            p + 8,
            f"{p:.0f}",
            ha="center",
            fontsize=10,
            color=INK,
        )
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylabel("封面教学峰值（nit）")
    ax.set_ylim(0, base * boost * 1.25)
    ax.set_title("封面亮不亮：只看增益图在不在")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    finish(ax)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    motion = [
        (1.0, 7.0, "完整 / 能动半残", "长按：会动", TEAL),
        (1.0, 4.0, "高亮半残 / 双丢", "长按：静图（无动画）", WAVE),
        (1.0, 1.0, "提醒", "峰值柱与「会不会动」\n是两根独立开关", GOLD),
    ]
    for x, y, title, body, edge in motion:
        face = TEAL_SOFT if edge == TEAL else (SOFT if edge == WAVE else GOLD_SOFT)
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                8.0,
                2.2,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                lw=1.8,
            )
        )
        ax.text(5.0, y + 1.45, title, ha="center", fontsize=11, color=INK, fontweight="bold")
        ax.text(5.0, y + 0.7, body, ha="center", fontsize=11, color=INK)
    ax.set_title("动不动：只看视频轨在不在", color=INK)

    fig.suptitle("别用「亮」去猜「动」，也别用「动」去猜「亮」", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch10_peak_vs_motion.png")


def fig_mine():
    """改这里 → ch10_my_motion_hdr.png。"""
    seen, cover_mode = cover_peak(MY_BASE_PEAK_NITS, MY_GAIN_BOOST, MY_KEEP_GAINMAP)
    full = MY_BASE_PEAK_NITS * max(MY_GAIN_BOOST, 1.0)
    label = outcome_label(MY_KEEP_GAINMAP, MY_KEEP_MOTION)
    preview = video_preview_mode(MY_VIDEO_IS_HDR, MY_PREVIEW_TONE_MAP)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 6.4),
            9.0,
            3.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT if MY_KEEP_GAINMAP else SOFT,
            edgecolor=TEAL if MY_KEEP_GAINMAP else WAVE,
            lw=2,
        )
    )
    ax.text(5.0, 8.5, "你的转换配方", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(
        5.0,
        7.5,
        f"增益图：{'保留' if MY_KEEP_GAINMAP else '已剥'}　｜　动效：{'保留' if MY_KEEP_MOTION else '已丢'}",
        ha="center",
        fontsize=11,
        color=INK,
    )
    ax.text(
        5.0,
        6.85,
        f"视频 HDR：{'是' if MY_VIDEO_IS_HDR else '否'}　｜　预览映射：{'有' if MY_PREVIEW_TONE_MAP else '无'}",
        ha="center",
        fontsize=11,
        color=INK,
    )

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.6),
            9.0,
            5.2,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            lw=1.8,
        )
    )
    ax.text(5.0, 4.6, f"结果：「{label}」", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(5.0, 3.5, f"{cover_mode}\n示意峰值 ≈ {seen:.0f} nit（完整可达 ≈ {full:.0f}）", ha="center", fontsize=11, color=INK)
    ax.text(5.0, 1.7, f"视频预览：{preview}", ha="center", fontsize=11, color=MUTED)

    ax = axes[1]
    vals = [MY_BASE_PEAK_NITS, full, seen]
    labs = ["底图", "完整合成", "现在封面"]
    cols = [MUTED, TEAL, WAVE if seen <= MY_BASE_PEAK_NITS + 1e-6 else TEAL]
    ax.bar([0, 1, 2], vals, color=cols, width=0.55, edgecolor=INK, lw=0.8)
    ax.axhline(100, color=GOLD, ls="--", lw=1.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labs)
    ax.set_ylabel("nit（教学）")
    motion_txt = "会动" if MY_KEEP_MOTION else "静图"
    ax.set_title(f"封面峰值 · 动效：{motion_txt}")
    for i, v in enumerate(vals):
        ax.text(i, v + max(full, 100) * 0.03, f"{v:.0f}", ha="center", fontsize=10, color=INK)
    finish(ax)

    fig.suptitle("改这里：模拟「增益 / 动效 / 预览映射」三开关", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch10_my_motion_hdr.png")


def self_check():
    """固定抽检：增益与动效正交；无映射 HDR 视频 → 发灰文案。"""
    base, boost = 100.0, 4.0

    p_hdr, m_hdr = cover_peak(base, boost, keep_gainmap=True)
    assert abs(p_hdr - base * boost) < 1e-9
    assert "HDR" in m_hdr

    p_sdr, m_sdr = cover_peak(base, boost, keep_gainmap=False)
    assert abs(p_sdr - base) < 1e-9
    assert "SDR" in m_sdr

    assert outcome_label(True, True).startswith("完整")
    assert "能动" in outcome_label(False, True) and "高亮" in outcome_label(False, True)
    assert "高亮" in outcome_label(True, False) and "不动" in outcome_label(True, False)
    assert "双丢" in outcome_label(False, False)

    gray = video_preview_mode(True, False)
    assert "发灰" in gray
    ok = video_preview_mode(True, True)
    assert "映射" in ok
    sdr_v = video_preview_mode(False, False)
    assert "SDR" in sdr_v

    assert MY_GAIN_BOOST >= 1.0
    assert MY_BASE_PEAK_NITS > 0

    mine, _ = cover_peak(MY_BASE_PEAK_NITS, MY_GAIN_BOOST, MY_KEEP_GAINMAP)
    if MY_KEEP_GAINMAP:
        assert abs(mine - MY_BASE_PEAK_NITS * MY_GAIN_BOOST) < 1e-9
    else:
        assert abs(mine - MY_BASE_PEAK_NITS) < 1e-9

    print("自检通过")


def main():
    use_style()
    fig_two_tracks()
    fig_orthogonal_matrix()
    fig_convert_loss()
    fig_gray_preview()
    fig_share_pipeline()
    fig_peak_vs_motion()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
