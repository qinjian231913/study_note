"""第 9 篇：编码与传输——两只眼怎么分带宽。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch09_codec.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch09_my_bitrate.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch09_my_bitrate.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_TOTAL_MBPS = 8.0  # 总码率预算（Mbps），左右眼一起分
MY_LEFT_SHARE = 0.70  # 左眼分到的比例（0～1）；右眼拿剩下的
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文固定参数：总码率、独立双编参考、MVC 残差系数
TEXTBOOK_TOTAL_MBPS = 8.0
TEXTBOOK_INDEP_FACTOR = 2.0  # 独立双编：约等于两路各编一遍
TEXTBOOK_MVC_RESIDUAL = 0.35  # MVC：右眼残差相对「整路」的码率系数（示意）
PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"
SOFT = "#e8e2d6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def indep_bitrates(total_mbps, left_share=0.5):
    """独立双编：总码率按比例切给左、右两路（互不参考）。

    返回 (left_mbps, right_mbps)。
    """
    left_share = float(np.clip(left_share, 0.05, 0.95))
    left = float(total_mbps) * left_share
    right = float(total_mbps) * (1.0 - left_share)
    return left, right


def mvc_bitrates(base_mbps, residual_factor=TEXTBOOK_MVC_RESIDUAL):
    """MVC 示意：左眼整路 base，右眼只编残差 ≈ base × residual_factor。

    返回 (left_mbps, right_residual_mbps, total_mbps)。
    """
    base = float(base_mbps)
    residual = base * float(residual_factor)
    return base, residual, base + residual


def quality_score(bitrate_mbps, ref_mbps=4.0):
    """极简「清晰度」示意：码率相对参考的饱和曲线，落在约 0.15～1.0。

    不是真实编解码器模型，只用来画「一眼清一眼糊」。
    """
    r = max(float(bitrate_mbps), 1e-6) / float(ref_mbps)
    # 对数饱和：码率翻倍，观感不会翻倍
    q = 0.15 + 0.85 * (np.log1p(3.0 * r) / np.log1p(3.0))
    return float(np.clip(q, 0.15, 1.0))


def stereo_balance_penalty(q_l, q_r):
    """双眼清晰度差越大，立体「融合感」越差（惩罚项 0～1，越大越糟）。"""
    return float(abs(q_l - q_r))


def draw_eye_panel(ax, title, quality, color, blur_note):
    """在轴上画一只「眼睛画面」示意：清晰度越低，格子越糊、字越大块。"""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, color=color, fontsize=12)

    # 背景
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 1.2),
            9.2,
            7.4,
            boxstyle="round,pad=0.12",
            facecolor=PAPER,
            edgecolor=color,
            lw=1.8,
        )
    )

    # 用方块网格表示「像素清晰度」：质量低 → 格子大、数量少
    n = int(round(4 + 10 * quality))  # 4～14
    n = max(4, min(14, n))
    margin = 0.9
    cell = (8.2) / n
    alpha = 0.35 + 0.55 * quality
    for i in range(n):
        for j in range(n):
            x = 0.9 + i * cell
            y = 2.0 + j * cell
            # 前景块偏 WAVE，背景偏 TEAL，糊了就灰
            if (i + j) % 3 == 0:
                c = WAVE
            elif (i + j) % 3 == 1:
                c = TEAL
            else:
                c = SOFT
            ax.add_patch(
                Rectangle(
                    (x, y),
                    cell * 0.92,
                    cell * 0.92,
                    facecolor=c,
                    edgecolor="none",
                    alpha=alpha,
                )
            )

    ax.text(
        5,
        1.55,
        f"清晰度示意 ≈ {quality:.0%}　{blur_note}",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=9,
    )


def plot_indep_vs_mvc():
    """图 9-1：独立双编（两路全编）vs MVC（左全 + 右残差）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")

    # --- 左：独立双编 ---
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("独立双编：两路各编一遍", color=WAVE, fontsize=12)

    boxes = [
        (0.6, 6.2, "左眼原图", WAVE, PEACH),
        (5.2, 6.2, "右眼原图", TEAL, MINT),
        (0.6, 2.8, "左码流 ≈ 1×", WAVE, PEACH),
        (5.2, 2.8, "右码流 ≈ 1×", TEAL, MINT),
    ]
    for x, y, label, edge, face in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                4.0,
                2.2,
                boxstyle="round,pad=0.12",
                facecolor=face,
                edgecolor=edge,
                lw=1.6,
            )
        )
        ax.text(x + 2.0, y + 1.1, label, ha="center", va="center", color=INK, fontsize=11)

    for x in (2.6, 7.2):
        ax.annotate(
            "",
            xy=(x, 5.1),
            xytext=(x, 6.15),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5),
        )

    ax.add_patch(
        FancyBboxPatch(
            (2.2, 0.35),
            5.6,
            1.5,
            boxstyle="round,pad=0.1",
            facecolor=SOFT,
            edgecolor=INK,
            lw=1.2,
        )
    )
    ax.text(
        5.0,
        1.1,
        "总码率 ≈ 2× 单路　最简单，也最费",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    # --- 右：MVC ---
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("MVC / 多视图：左全 + 右残差", color=TEAL, fontsize=12)

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 6.4), 4.2, 2.4, boxstyle="round,pad=0.12", facecolor=PEACH, edgecolor=WAVE, lw=1.6
        )
    )
    ax.text(2.6, 7.9, "左眼（参考）", ha="center", color=WAVE, fontsize=11, fontweight="bold")
    ax.text(2.6, 7.1, "整路编码 ≈ 1×", ha="center", color=INK, fontsize=10)

    ax.add_patch(
        FancyBboxPatch(
            (5.3, 6.4), 4.2, 2.4, boxstyle="round,pad=0.12", facecolor=MINT, edgecolor=TEAL, lw=1.6
        )
    )
    ax.text(7.4, 7.9, "右眼 − 预测", ha="center", color=TEAL, fontsize=11, fontweight="bold")
    ax.text(7.4, 7.1, "只编残差 ≈ 0.3～0.5×", ha="center", color=INK, fontsize=10)

    ax.annotate(
        "",
        xy=(5.2, 7.6),
        xytext=(4.8, 7.6),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4),
    )
    ax.text(5.0, 8.15, "参考", ha="center", color=MUTED, fontsize=8)

    ax.add_patch(
        FancyBboxPatch(
            (1.5, 3.2), 7.0, 2.0, boxstyle="round,pad=0.12", facecolor=PAPER, edgecolor=TEAL, lw=1.5
        )
    )
    ax.text(
        5.0,
        4.5,
        "解码：右眼 ≈ 从左眼预测 + 残差",
        ha="center",
        color=INK,
        fontsize=11,
    )
    ax.text(
        5.0,
        3.7,
        "两眼很像 → 残差小 → 更省带宽",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    ax.add_patch(
        FancyBboxPatch(
            (2.2, 0.35),
            5.6,
            1.5,
            boxstyle="round,pad=0.1",
            facecolor=MINT,
            edgecolor=TEAL,
            lw=1.2,
        )
    )
    ax.text(
        5.0,
        1.1,
        f"总码率示意 ≈ 1 + {TEXTBOOK_MVC_RESIDUAL:.2f} = {1 + TEXTBOOK_MVC_RESIDUAL:.2f}× 单路",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    fig.suptitle("图 9-1　独立双编 vs MVC：一只眼当参考，另一只眼编差多少", color=INK, fontsize=12)
    save_fig(fig, "ch09_indep_vs_mvc.png")


def plot_bitrate_imbalance():
    """图 9-2：码率分配不均 → 一眼清一眼糊。"""
    total = TEXTBOOK_TOTAL_MBPS
    shares = [(0.5, "均分 50/50"), (0.75, "偏左 75/25"), (0.90, "极偏 90/10")]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), layout="constrained")
    for ax, (share, label) in zip(axes, shares):
        left_b, right_b = indep_bitrates(total, share)
        q_l = quality_score(left_b, ref_mbps=total / 2)
        q_r = quality_score(right_b, ref_mbps=total / 2)
        pen = stereo_balance_penalty(q_l, q_r)
        note_l = "清" if q_l >= 0.7 else ("还行" if q_l >= 0.45 else "糊")
        note_r = "清" if q_r >= 0.7 else ("还行" if q_r >= 0.45 else "糊")

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 11)
        ax.axis("off")
        ax.set_title(label, color=INK, fontsize=12)

        # 两只眼小面板
        for x0, q, col, eye, note in (
            (0.4, q_l, WAVE, "左", note_l),
            (5.1, q_r, TEAL, "右", note_r),
        ):
            ax.add_patch(
                FancyBboxPatch(
                    (x0, 3.2),
                    4.4,
                    6.2,
                    boxstyle="round,pad=0.1",
                    facecolor=PAPER,
                    edgecolor=col,
                    lw=1.5,
                )
            )
            ax.text(x0 + 2.2, 8.8, f"{eye}眼", ha="center", color=col, fontsize=11, fontweight="bold")
            n = int(round(3 + 8 * q))
            n = max(3, min(11, n))
            cell = 3.2 / n
            for i in range(n):
                for j in range(n):
                    xx = x0 + 0.55 + i * cell
                    yy = 3.6 + j * cell
                    c = WAVE if (i + j) % 2 == 0 else TEAL
                    ax.add_patch(
                        Rectangle(
                            (xx, yy),
                            cell * 0.88,
                            cell * 0.88,
                            facecolor=c,
                            edgecolor="none",
                            alpha=0.3 + 0.6 * q,
                        )
                    )
            ax.text(
                x0 + 2.2,
                3.55,
                f"{note} · Q≈{q:.0%}",
                ha="center",
                color=MUTED,
                fontsize=8,
            )

        ax.text(
            5,
            2.3,
            f"左 {left_b:.1f} / 右 {right_b:.1f} Mbps",
            ha="center",
            color=INK,
            fontsize=10,
        )
        warn = "平衡，融合舒服" if pen < 0.15 else ("略偏，立体发虚" if pen < 0.35 else "一眼糊，立体难受")
        ax.text(5, 1.2, warn, ha="center", color=WAVE if pen >= 0.2 else TEAL, fontsize=10)
        ax.text(5, 0.35, f"清晰度差 |ΔQ| ≈ {pen:.2f}", ha="center", color=MUTED, fontsize=9)

    fig.suptitle(
        f"图 9-3　总码率 {total:.0f} Mbps 怎么切：不均 → 一眼清一眼糊",
        color=INK,
        fontsize=12,
    )
    save_fig(fig, "ch09_bitrate_imbalance.png")


def plot_compat_fallback():
    """图 9-3：普通播放器兼容——降级 2D、只播左眼。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.0), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # 片源
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 2.5), 3.2, 4.0, boxstyle="round,pad=0.12", facecolor=PEACH, edgecolor=WAVE, lw=1.6
        )
    )
    ax.text(2.0, 5.8, "立体片源", ha="center", color=WAVE, fontsize=12, fontweight="bold")
    ax.text(2.0, 4.9, "左 + 右", ha="center", color=INK, fontsize=11)
    ax.text(2.0, 4.1, "（独立 / MVC）", ha="center", color=MUTED, fontsize=9)
    ax.text(2.0, 3.2, "带「立体」标记", ha="center", color=MUTED, fontsize=9)

    ax.annotate(
        "",
        xy=(4.2, 4.5),
        xytext=(3.7, 4.5),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
    )

    # 分支
    ax.add_patch(
        FancyBboxPatch(
            (4.4, 5.2), 3.4, 2.2, boxstyle="round,pad=0.1", facecolor=MINT, edgecolor=TEAL, lw=1.5
        )
    )
    ax.text(6.1, 6.7, "懂立体的播放器", ha="center", color=TEAL, fontsize=11, fontweight="bold")
    ax.text(6.1, 5.9, "解出左+右", ha="center", color=INK, fontsize=10)
    ax.text(6.1, 5.4, "送进 3D 显示", ha="center", color=MUTED, fontsize=9)

    ax.add_patch(
        FancyBboxPatch(
            (4.4, 2.0), 3.4, 2.2, boxstyle="round,pad=0.1", facecolor=SOFT, edgecolor=INK, lw=1.5
        )
    )
    ax.text(6.1, 3.5, "普通 2D 播放器", ha="center", color=INK, fontsize=11, fontweight="bold")
    ax.text(6.1, 2.7, "读不懂右眼轨", ha="center", color=MUTED, fontsize=10)
    ax.text(6.1, 2.3, "或当奇怪宽画幅", ha="center", color=MUTED, fontsize=9)

    ax.annotate(
        "",
        xy=(8.4, 6.3),
        xytext=(7.9, 6.3),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5),
    )
    ax.annotate(
        "",
        xy=(8.4, 3.1),
        xytext=(7.9, 3.1),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )

    ax.add_patch(
        FancyBboxPatch(
            (8.5, 5.2), 3.2, 2.2, boxstyle="round,pad=0.1", facecolor=MINT, edgecolor=TEAL, lw=1.5
        )
    )
    ax.text(10.1, 6.5, "立体播出", ha="center", color=TEAL, fontsize=11, fontweight="bold")
    ax.text(10.1, 5.8, "两眼都看", ha="center", color=INK, fontsize=10)

    ax.add_patch(
        FancyBboxPatch(
            (8.5, 2.0), 3.2, 2.2, boxstyle="round,pad=0.1", facecolor=PEACH, edgecolor=WAVE, lw=1.5
        )
    )
    ax.text(10.1, 3.5, "降级策略", ha="center", color=WAVE, fontsize=11, fontweight="bold")
    ax.text(10.1, 2.8, "只播左眼 → 2D", ha="center", color=INK, fontsize=10)
    ax.text(10.1, 2.3, "别把 SBS 当一张图", ha="center", color=MUTED, fontsize=9)

    ax.text(
        6.0,
        0.7,
        "兼容口诀：主轨放「能单独看的左眼」；右眼放增强轨 / 附属轨。普通机顶盒丢右眼也不花屏。",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("图 9-4　普通播放器怎么兼容：降级 2D、只播左眼", color=INK, fontsize=12)
    save_fig(fig, "ch09_compat_fallback.png")


def plot_savings_curve():
    """图 9-4：独立双编 vs MVC 总码率随「两眼相似度」怎么变（示意）。"""
    similarity = np.linspace(0.0, 1.0, 50)  # 0=完全不像，1=几乎一样
    # 独立：几乎恒为 2×
    indep = np.full_like(similarity, TEXTBOOK_INDEP_FACTOR)
    # MVC：残差随相似度下降；不像时接近 1×（几乎等于再编一路）
    # residual_factor ≈ 1 − 0.7 * similarity  （像 → 残差小）
    residual = 1.0 - 0.70 * similarity
    mvc_total = 1.0 + residual

    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    ax.plot(similarity, indep, color=WAVE, lw=2.4, label="独立双编 ≈ 2× 单路")
    ax.plot(similarity, mvc_total, color=TEAL, lw=2.4, label="MVC 总码率（左 1× + 右残差）")
    ax.fill_between(similarity, mvc_total, indep, color=TEAL, alpha=0.12, label="MVC 省下的带宽")

    # 标一个课文点
    sim0 = 0.7
    res0 = 1.0 - 0.70 * sim0
    ax.scatter([sim0], [1.0 + res0], color=TEAL, s=60, zorder=5)
    ax.annotate(
        f"相似度 0.7 → 总约 {1.0 + res0:.2f}×",
        xy=(sim0, 1.0 + res0),
        xytext=(0.35, 1.85),
        arrowprops=dict(arrowstyle="->", color=MUTED),
        color=INK,
        fontsize=10,
    )

    ax.set_xlabel("两眼画面相似度（示意，1 = 几乎一样）")
    ax.set_ylabel("相对「单路」的总码率倍数")
    ax.set_xlim(0, 1)
    ax.set_ylim(1.0, 2.2)
    ax.legend(loc="upper right", frameon=False)
    finish(ax)
    ax.set_title("独立最稳；两眼越像，MVC 越省", color=INK, fontsize=12)
    fig.suptitle("图 9-2　带宽怎么省：残差跟着「像不像」走", color=INK, fontsize=12, y=1.02)
    save_fig(fig, "ch09_savings_curve.png")


def plot_mine():
    """改这里：用户总码率 + 左眼占比 → 左右清晰度对比。"""
    total = float(MY_TOTAL_MBPS)
    share = float(MY_LEFT_SHARE)
    left_b, right_b = indep_bitrates(total, share)
    q_l = quality_score(left_b, ref_mbps=total / 2)
    q_r = quality_score(right_b, ref_mbps=total / 2)
    pen = stereo_balance_penalty(q_l, q_r)

    # MVC 对照：同样「单路预算」= total / (1+residual) 的左眼，残差用课文系数
    base_for_mvc = total / (1.0 + TEXTBOOK_MVC_RESIDUAL)
    m_l, m_r, m_tot = mvc_bitrates(base_for_mvc, TEXTBOOK_MVC_RESIDUAL)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), layout="constrained")

    draw_eye_panel(axes[0], f"左眼　{left_b:.2f} Mbps", q_l, WAVE, "你的分配")
    draw_eye_panel(axes[1], f"右眼　{right_b:.2f} Mbps", q_r, TEAL, "你的分配")

    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("读数卡片", color=INK, fontsize=12)
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 1.0), 9.0, 8.0, boxstyle="round,pad=0.15", facecolor=PEACH, edgecolor=WAVE, lw=1.5
        )
    )
    ax.text(5, 8.2, f"总码率 = {total:.2f} Mbps", ha="center", color=INK, fontsize=12)
    ax.text(5, 7.2, f"左占比 = {share:.0%}　右 = {1 - share:.0%}", ha="center", color=INK, fontsize=12)
    ax.text(5, 6.1, f"Q左 ≈ {q_l:.0%}　Q右 ≈ {q_r:.0%}", ha="center", color=TEAL, fontsize=12)
    ax.text(5, 5.1, f"|ΔQ| ≈ {pen:.2f}", ha="center", color=WAVE if pen >= 0.2 else TEAL, fontsize=12)
    tip = "还算平衡" if pen < 0.15 else ("略偏，立体易发虚" if pen < 0.35 else "一眼糊，建议靠近 50/50")
    ax.text(5, 4.0, tip, ha="center", color=INK, fontsize=11)
    ax.text(
        5,
        2.6,
        f"同总码率下 MVC 示意：\n左 {m_l:.2f} + 残差 {m_r:.2f} = {m_tot:.2f} Mbps",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    ax.text(5, 1.4, "改 MY_LEFT_SHARE 再跑，看哪只眼变糊", ha="center", color=MUTED, fontsize=9)

    fig.suptitle("改这里：总码率与左右占比 → 一眼清一眼糊？", color=INK, fontsize=12, y=1.04)
    save_fig(fig, "ch09_my_bitrate.png")
    print(
        f"你的参数：总={total} Mbps，左占比={share:.0%} "
        f"→ 左 {left_b:.3f} / 右 {right_b:.3f} Mbps，"
        f"Q左={q_l:.3f}，Q右={q_r:.3f}，|ΔQ|={pen:.3f}"
    )


def self_check():
    # 独立双编：左右之和 = 总码率
    for total, share in ((8.0, 0.5), (8.0, 0.7), (10.0, 0.9), (6.0, 0.2)):
        l, r = indep_bitrates(total, share)
        if abs(l + r - total) > 1e-9:
            raise SystemExit(f"独立双编左右之和应对齐总码率：{l}+{r} vs {total}")
        if l <= 0 or r <= 0:
            raise SystemExit("左右码率应都 > 0")

    # 均分时清晰度应接近
    l, r = indep_bitrates(8.0, 0.5)
    q_l = quality_score(l, 4.0)
    q_r = quality_score(r, 4.0)
    if abs(q_l - q_r) > 1e-9:
        raise SystemExit("均分时左右清晰度应相同")

    # 偏左时：左更清、右更糊，惩罚变大
    l2, r2 = indep_bitrates(8.0, 0.85)
    q_l2 = quality_score(l2, 4.0)
    q_r2 = quality_score(r2, 4.0)
    if not (q_l2 > q_r2):
        raise SystemExit("偏左分配时左眼清晰度应高于右眼")
    if stereo_balance_penalty(q_l2, q_r2) <= stereo_balance_penalty(q_l, q_r):
        raise SystemExit("更不均时 |ΔQ| 应更大")

    # MVC：总 = 左 + 残差；残差 = 左 × 系数
    base, res, tot = mvc_bitrates(5.0, TEXTBOOK_MVC_RESIDUAL)
    if abs(res - 5.0 * TEXTBOOK_MVC_RESIDUAL) > 1e-9:
        raise SystemExit("MVC 残差应对齐 base × residual_factor")
    if abs(tot - (base + res)) > 1e-9:
        raise SystemExit("MVC 总码率 = 左 + 残差")
    if tot >= TEXTBOOK_INDEP_FACTOR * base - 1e-9:
        # 5 * 2 = 10；MVC = 5 * (1+0.35) = 6.75，应更省
        pass
    if tot >= 2.0 * base:
        raise SystemExit("课文 MVC 系数下总码率应明显小于独立 2×")

    # 用户参数
    ul, ur = indep_bitrates(MY_TOTAL_MBPS, MY_LEFT_SHARE)
    if abs(ul + ur - MY_TOTAL_MBPS) > 1e-6:
        raise SystemExit("用户总码率切分不一致")
    uq_l = quality_score(ul, MY_TOTAL_MBPS / 2)
    uq_r = quality_score(ur, MY_TOTAL_MBPS / 2)
    if not (0.14 <= uq_l <= 1.01 and 0.14 <= uq_r <= 1.01):
        raise SystemExit("用户清晰度应落在示意区间内")

    # 码率越高，示意清晰度不降
    if quality_score(8.0) < quality_score(2.0):
        raise SystemExit("更高码率的示意清晰度不应更低")

    print("自检通过")


def main():
    use_style()
    plot_indep_vs_mvc()
    plot_bitrate_imbalance()
    plot_compat_fallback()
    plot_savings_curve()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
