"""第 0 篇：闭上一只眼：世界为什么变平。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    python code/ch00_one_eye.py

课文对照图每次按固定参数重画。顶部「改这里」只影响 ch00_my_parallax.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch00_my_parallax.png。课文图始终用固定的近点 / 远点。
MY_BASELINE_CM = 6.5  # 两眼间距（厘米）。人眼大约 6～7 cm
MY_NEAR_M = 1.0  # 近处物体距离（米）
MY_FAR_M = 4.0  # 远处物体距离（米）
MY_FOCAL_PX = 800  # 假想焦距（像素）。只用来把视差画成「差几个像素」
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定：基线 6.5 cm，近 1 m，远 4 m，焦距 800 px
TEXTBOOK_B_CM = 6.5
TEXTBOOK_NEAR_M = 1.0
TEXTBOOK_FAR_M = 4.0
TEXTBOOK_F_PX = 800


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def disparity_px(baseline_cm, depth_m, focal_px):
    """水平视差（像素）≈ 焦距 × 基线 / 深度。

    基线用厘米，深度用米，先统一成米再算。
    深度越大，视差越小；基线越大，视差越大。
    """
    baseline_m = baseline_cm / 100.0
    if depth_m <= 0:
        raise ValueError("深度必须大于 0")
    return focal_px * baseline_m / depth_m


def plot_one_vs_two():
    """单眼一条线 vs 双眼两条线，说明为什么闭一眼会「变平」。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    # —— 左：闭上一只眼 ——
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("闭上一只眼：只有一条视线", color=WAVE, fontsize=13)

    eye = (2.0, 2.0)
    near = (7.2, 4.6)
    far = (8.6, 2.8)
    ax.add_patch(Circle(eye, 0.38, facecolor="#fde8df", edgecolor=WAVE, lw=1.8))
    ax.text(eye[0], eye[1] - 0.85, "右眼", ha="center", color=INK, fontsize=11)
    ax.plot([eye[0], near[0]], [eye[1], near[1]], color=WAVE, lw=1.8)
    ax.plot([eye[0], far[0]], [eye[1], far[1]], color=MUTED, lw=1.4, ls="--")
    ax.add_patch(Circle(near, 0.28, facecolor=WAVE, edgecolor=INK, lw=0.8))
    ax.add_patch(Circle(far, 0.22, facecolor=MUTED, edgecolor=INK, lw=0.8))
    ax.text(near[0] + 0.35, near[1] + 0.15, "近", color=WAVE, fontsize=12)
    ax.text(far[0] + 0.35, far[1] - 0.1, "远", color=MUTED, fontsize=12)
    ax.text(
        5.0,
        0.55,
        "一条线对不上「有多远」\n只能靠大小、遮挡等猜",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    # —— 右：两只眼睛 ——
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("两只眼睛：同一点两条视线", color=TEAL, fontsize=13)

    left = (1.5, 2.0)
    right = (3.1, 2.0)
    near = (7.0, 4.8)
    far = (8.4, 2.9)
    ax.add_patch(Circle(left, 0.35, facecolor="#e5f3f1", edgecolor=TEAL, lw=1.8))
    ax.add_patch(Circle(right, 0.35, facecolor="#fde8df", edgecolor=WAVE, lw=1.8))
    ax.text(left[0], left[1] - 0.85, "左", ha="center", color=TEAL, fontsize=11)
    ax.text(right[0], right[1] - 0.85, "右", ha="center", color=WAVE, fontsize=11)

    for eye_pt, color in ((left, TEAL), (right, WAVE)):
        ax.plot([eye_pt[0], near[0]], [eye_pt[1], near[1]], color=color, lw=1.6)
        ax.plot([eye_pt[0], far[0]], [eye_pt[1], far[1]], color=color, lw=1.1, ls="--")

    ax.add_patch(Circle(near, 0.28, facecolor=WAVE, edgecolor=INK, lw=0.8))
    ax.add_patch(Circle(far, 0.22, facecolor=MUTED, edgecolor=INK, lw=0.8))
    ax.text(near[0] + 0.35, near[1] + 0.15, "近", color=WAVE, fontsize=12)
    ax.text(far[0] + 0.35, far[1] - 0.1, "远", color=MUTED, fontsize=12)

    # 角标：近处两条线夹角更大
    ax.annotate(
        "",
        xy=(6.55, 4.55),
        xytext=(6.1, 3.55),
        arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.1},
    )
    ax.text(5.35, 4.15, "近处\n夹角大", ha="center", color=INK, fontsize=10)
    ax.text(
        5.0,
        0.55,
        "近处两条线差得更开\n大脑用这个差量估远近",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    save_fig(fig, "ch00_one_vs_two.png")


def plot_depth_cues():
    """五种常见深度线索一览。"""
    fig, axes = plt.subplots(1, 5, figsize=(11.2, 3.6), layout="constrained")
    cues = (
        ("双眼视差", "左右图位置差", WAVE, "stereo"),
        ("运动视差", "头一动谁先挪", TEAL, "motion"),
        ("遮挡", "谁挡住谁更近", MUTED, "occlusion"),
        ("相对大小", "同样东西近大远小", WAVE, "size"),
        ("透视", "平行线往远处收", TEAL, "persp"),
    )

    for ax, (title, foot, color, kind) in zip(axes, cues):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, color=color, fontsize=12, pad=6)

        if kind == "stereo":
            ax.add_patch(Rectangle((1.2, 3.5), 3.2, 3.8, facecolor="#fffdf8", edgecolor=TEAL, lw=1.4))
            ax.add_patch(Rectangle((5.6, 3.5), 3.2, 3.8, facecolor="#fffdf8", edgecolor=WAVE, lw=1.4))
            ax.add_patch(Circle((2.4, 5.6), 0.55, facecolor=WAVE, edgecolor=INK, lw=0.7))
            ax.add_patch(Circle((7.6, 5.6), 0.55, facecolor=WAVE, edgecolor=INK, lw=0.7))
            ax.add_patch(
                FancyArrowPatch((2.95, 5.6), (7.05, 5.6), arrowstyle="<->", mutation_scale=10, color=INK, lw=1.0)
            )
            ax.text(5.0, 6.6, "差", ha="center", color=INK, fontsize=11)
            ax.text(2.8, 2.4, "左", ha="center", color=TEAL, fontsize=10)
            ax.text(7.2, 2.4, "右", ha="center", color=WAVE, fontsize=10)
        elif kind == "motion":
            ax.add_patch(Circle((3.0, 6.2), 0.7, facecolor=WAVE, edgecolor=INK, lw=0.8, alpha=0.35))
            ax.add_patch(Circle((5.5, 6.2), 0.7, facecolor=WAVE, edgecolor=INK, lw=0.8))
            ax.add_patch(Circle((6.0, 3.8), 0.4, facecolor=MUTED, edgecolor=INK, lw=0.8, alpha=0.35))
            ax.add_patch(Circle((6.8, 3.8), 0.4, facecolor=MUTED, edgecolor=INK, lw=0.8))
            ax.add_patch(
                FancyArrowPatch((3.2, 7.3), (5.2, 7.3), arrowstyle="-|>", mutation_scale=10, color=WAVE, lw=1.2)
            )
            ax.add_patch(
                FancyArrowPatch((6.1, 4.7), (6.7, 4.7), arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=1.0)
            )
            ax.text(5.0, 1.8, "近的挪得快", ha="center", color=INK, fontsize=10)
        elif kind == "occlusion":
            ax.add_patch(Rectangle((2.2, 2.8), 3.6, 4.4, facecolor="#e5f3f1", edgecolor=TEAL, lw=1.3))
            ax.add_patch(Rectangle((4.4, 3.6), 3.4, 3.6, facecolor="#fde8df", edgecolor=WAVE, lw=1.5))
            ax.text(5.0, 1.6, "前面挡住后面", ha="center", color=INK, fontsize=10)
        elif kind == "size":
            ax.add_patch(Circle((3.2, 4.8), 1.35, facecolor="#fde8df", edgecolor=WAVE, lw=1.4))
            ax.add_patch(Circle((7.2, 4.8), 0.55, facecolor="#e5f3f1", edgecolor=TEAL, lw=1.2))
            ax.text(3.2, 2.2, "近·大", ha="center", color=WAVE, fontsize=10)
            ax.text(7.2, 2.2, "远·小", ha="center", color=TEAL, fontsize=10)
        else:  # perspective
            ax.plot([1.5, 5.0], [2.2, 7.2], color=INK, lw=1.3)
            ax.plot([8.5, 5.0], [2.2, 7.2], color=INK, lw=1.3)
            for t, y in ((0.25, 3.4), (0.5, 4.7), (0.75, 6.0)):
                x0 = 1.5 + (5.0 - 1.5) * t
                x1 = 8.5 + (5.0 - 8.5) * t
                ax.plot([x0, x1], [y, y], color=MUTED, lw=0.9)
            ax.text(5.0, 1.4, "越远越收拢", ha="center", color=INK, fontsize=10)

        ax.text(5.0, 0.45, foot, ha="center", color=MUTED, fontsize=9)

    save_fig(fig, "ch00_depth_cues.png")


def plot_what_stereo_copies():
    """强调：立体视频主要补双眼视差；其他线索 2D 本来就有。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.8), layout="constrained")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("立体视频在补哪一条线索？", fontsize=14, pad=8)

    # 左框：2D 本来就有
    ax.add_patch(
        FancyBboxPatch(
            (0.6, 1.4),
            8.6,
            7.2,
            boxstyle="round,pad=0.15,rounding_size=0.4",
            facecolor="#fffdf8",
            edgecolor=MUTED,
            lw=1.6,
        )
    )
    ax.text(4.9, 8.0, "普通 2D 画面里本来就有", ha="center", color=MUTED, fontsize=12)
    for i, label in enumerate(("遮挡", "相对大小", "透视", "运动视差（镜头一动）")):
        y = 6.6 - i * 1.15
        ax.add_patch(
            FancyBboxPatch(
                (1.4, y - 0.35),
                7.0,
                0.85,
                boxstyle="round,pad=0.08,rounding_size=0.25",
                facecolor="#e5f3f1",
                edgecolor=TEAL,
                lw=1.1,
            )
        )
        ax.text(4.9, y + 0.08, label, ha="center", va="center", color=INK, fontsize=12)

    # 右框：立体专门复制
    ax.add_patch(
        FancyBboxPatch(
            (10.8, 1.4),
            8.6,
            7.2,
            boxstyle="round,pad=0.15,rounding_size=0.4",
            facecolor="#fffdf8",
            edgecolor=WAVE,
            lw=2.0,
        )
    )
    ax.text(15.1, 8.0, "立体视频主要在复制", ha="center", color=WAVE, fontsize=12)
    ax.add_patch(
        FancyBboxPatch(
            (11.6, 4.2),
            7.0,
            2.4,
            boxstyle="round,pad=0.1,rounding_size=0.3",
            facecolor="#fde8df",
            edgecolor=WAVE,
            lw=1.6,
        )
    )
    ax.text(15.1, 5.7, "双眼视差", ha="center", va="center", color=WAVE, fontsize=16)
    ax.text(15.1, 4.75, "左右眼各看一张稍有差别的图", ha="center", va="center", color=INK, fontsize=11)
    ax.text(
        15.1,
        2.4,
        "没有这条，再漂亮的 2D\n也缺「戳出来」的立体感",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    ax.add_patch(
        FancyArrowPatch((9.4, 5.4), (10.6, 5.4), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.4)
    )

    save_fig(fig, "ch00_what_stereo_copies.png")


def plot_disparity_bars():
    """课文：近点与远点的视差柱状对比。"""
    near_d = disparity_px(TEXTBOOK_B_CM, TEXTBOOK_NEAR_M, TEXTBOOK_F_PX)
    far_d = disparity_px(TEXTBOOK_B_CM, TEXTBOOK_FAR_M, TEXTBOOK_F_PX)

    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    labels = [f"近 {TEXTBOOK_NEAR_M:.0f} m", f"远 {TEXTBOOK_FAR_M:.0f} m"]
    values = [near_d, far_d]
    colors = [WAVE, TEAL]
    xs = np.arange(len(labels))
    ax.bar(xs, values, color=colors, width=0.55, zorder=3)
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("水平视差（像素）")
    ax.set_title(
        f"基线 {TEXTBOOK_B_CM} cm，焦距 {TEXTBOOK_F_PX} px：近处视差更大"
    )
    ax.set_ylim(0, max(values) * 1.25)
    for x, v in zip(xs, values):
        ax.text(x, v + max(values) * 0.04, f"{v:.1f} px", ha="center", color=INK, fontsize=12)
    ax.text(
        0.5,
        -0.18,
        "白话：同样两只眼睛，东西越近，左右图上差得越多",
        transform=ax.transAxes,
        ha="center",
        color=MUTED,
        fontsize=11,
    )
    save_fig(fig, "ch00_disparity_near_far.png")


def plot_mine():
    """「改这里」：按用户参数画近/远视差对比。"""
    b = float(MY_BASELINE_CM)
    near = float(MY_NEAR_M)
    far = float(MY_FAR_M)
    f = float(MY_FOCAL_PX)
    if not (1.0 <= b <= 20.0):
        raise SystemExit("改这里的 MY_BASELINE_CM 请放在 1～20 cm。")
    if not (0.2 <= near < far <= 50.0):
        raise SystemExit("改这里请保证 0.2 ≤ MY_NEAR_M < MY_FAR_M ≤ 50。")
    if not (100 <= f <= 4000):
        raise SystemExit("改这里的 MY_FOCAL_PX 请放在 100～4000。")

    d_near = disparity_px(b, near, f)
    d_far = disparity_px(b, far, f)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")

    # 左：顶视图示意
    ax = axes[0]
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.3, max(far, 1.0) * 1.15)
    ax.set_aspect("equal")
    ax.set_title(f"你的基线 {b:.1f} cm", fontsize=12)
    half = (b / 100.0) / 2.0
    ax.plot([-half, half], [0, 0], color=INK, lw=2.2)
    ax.scatter([-half, half], [0, 0], c=[TEAL, WAVE], s=60, zorder=5)
    ax.text(-half, -0.18, "左", ha="center", color=TEAL, fontsize=10)
    ax.text(half, -0.18, "右", ha="center", color=WAVE, fontsize=10)
    ax.scatter([0], [near], c=WAVE, s=90, zorder=5)
    ax.scatter([0], [far], c=TEAL, s=70, zorder=5)
    ax.plot([-half, 0], [0, near], color=TEAL, lw=1.2)
    ax.plot([half, 0], [0, near], color=WAVE, lw=1.2)
    ax.plot([-half, 0], [0, far], color=TEAL, lw=1.0, ls="--")
    ax.plot([half, 0], [0, far], color=WAVE, lw=1.0, ls="--")
    ax.text(0.12, near, f"近 {near:.1f} m", color=WAVE, fontsize=10, va="center")
    ax.text(0.12, far, f"远 {far:.1f} m", color=TEAL, fontsize=10, va="center")
    ax.set_xlabel("水平（米）")
    ax.set_ylabel("深度（米）")
    finish(ax)

    # 右：视差柱
    ax = axes[1]
    xs = np.arange(2)
    vals = [d_near, d_far]
    ax.bar(xs, vals, color=[WAVE, TEAL], width=0.55, zorder=3)
    finish(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"近 {near:.1f} m", f"远 {far:.1f} m"])
    ax.set_ylabel("视差（像素）")
    ax.set_title(f"焦距 {f:.0f} px 时的视差")
    ax.set_ylim(0, max(vals) * 1.3)
    for x, v in zip(xs, vals):
        ax.text(x, v + max(vals) * 0.05, f"{v:.1f}", ha="center", color=INK, fontsize=12)

    save_fig(fig, "ch00_my_parallax.png")
    print(f"你的图：基线 {b} cm，近 {near} m → {d_near:.1f} px，远 {far} m → {d_far:.1f} px")


def self_check():
    # 基线越大视差越大；深度越大视差越小
    d1 = disparity_px(6.5, 1.0, 800)
    d2 = disparity_px(13.0, 1.0, 800)
    d3 = disparity_px(6.5, 2.0, 800)
    if not np.isclose(d2, 2 * d1):
        raise SystemExit("基线翻倍时视差应翻倍")
    if not np.isclose(d3, d1 / 2):
        raise SystemExit("深度翻倍时视差应减半")

    # 课文近/远
    near_d = disparity_px(TEXTBOOK_B_CM, TEXTBOOK_NEAR_M, TEXTBOOK_F_PX)
    far_d = disparity_px(TEXTBOOK_B_CM, TEXTBOOK_FAR_M, TEXTBOOK_F_PX)
    if near_d <= far_d:
        raise SystemExit("近处视差应大于远处")
    expect_near = TEXTBOOK_F_PX * (TEXTBOOK_B_CM / 100.0) / TEXTBOOK_NEAR_M
    if not np.isclose(near_d, expect_near):
        raise SystemExit("近处视差公式对不上")

    # 单眼 ≈ 基线为 0 → 视差为 0；极小基线仍应给出正视差
    if disparity_px(0.0, 1.0, 800) != 0.0:
        raise SystemExit("基线为 0（单眼）时视差应为 0")
    if disparity_px(1e-6, 1.0, 800) <= 0:
        raise SystemExit("极小基线也应给出正视差")

    print("自检通过")


def main():
    use_style()
    plot_one_vs_two()
    plot_depth_cues()
    plot_what_stereo_copies()
    plot_disparity_bars()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
