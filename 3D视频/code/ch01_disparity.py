"""第 1 篇：视差——同一点在左右图里差了多少。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch01_disparity.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch01_my_depth.png。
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
# 只影响 ch01_my_depth.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_FOCAL_PX = 700.0  # 焦距，单位：像素（把镜头焦距换算到像素格子后的数）
MY_BASELINE_M = 0.065  # 左右镜头间距（基线），单位：米。人眼大约 6～7 cm
MY_DEPTH_M = 2.0  # 你想算的那个点离镜头有多远，单位：米
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定的几何，和网页公式、交互读数对得上。
TEXTBOOK_F_PX = 700.0
TEXTBOOK_B_M = 0.065
TEXTBOOK_DEPTHS_M = (1.0, 2.0, 4.0, 8.0)  # 近 → 远
PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def disparity_px(focal_px, baseline_m, depth_m):
    """水平视差（像素）≈ 焦距(像素) × 基线(米) / 深度(米)。

    深度越大，视差越小；深度趋近无限远时，视差趋近 0。
    传入标量返回 float；传入 numpy 数组则按元素计算。
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if np.any(depth <= 0):
        raise ValueError("深度必须大于 0")
    out = float(focal_px) * float(baseline_m) / depth
    if out.ndim == 0:
        return float(out)
    return out


def depth_from_disparity(focal_px, baseline_m, disparity):
    """深度（米）≈ 焦距(像素) × 基线(米) / 视差(像素)。"""
    d = np.asarray(disparity, dtype=np.float64)
    if np.any(d <= 0):
        raise ValueError("视差必须大于 0")
    out = float(focal_px) * float(baseline_m) / d
    if out.ndim == 0:
        return float(out)
    return out


def plot_stereo_pair():
    """左右两幅「照片」：近处圆球、中间方块、远处三角，标出水平错位。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    # 世界里三个点的深度，再用同一套 f、B 算视差。
    points = (
        ("近处 · 圆", 1.0, WAVE, "o"),
        ("中间 · 方", 2.5, TEAL, "s"),
        ("远处 · 三角", 6.0, MUTED, "^"),
    )
    # 左图里三个点的「成像列坐标」（随便挑好看的位置）。
    left_xs = (2.2, 5.0, 7.6)
    img_w, img_h = 10.0, 7.0

    for ax, eye, title_color in (
        (axes[0], "left", WAVE),
        (axes[1], "right", TEAL),
    ):
        ax.set_xlim(0, img_w)
        ax.set_ylim(0, img_h)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(PAPER)
        for spine in ax.spines.values():
            spine.set_color(title_color)
            spine.set_linewidth(2.0)

        # 简单地面与天空
        ax.add_patch(Rectangle((0, 0), img_w, 2.4, facecolor="#efe6d6", edgecolor="none"))
        ax.add_patch(Rectangle((0, 2.4), img_w, img_h - 2.4, facecolor="#eef4f6", edgecolor="none"))
        ax.axhline(2.4, color=MUTED, lw=0.8, alpha=0.5)

        for (label, z, color, marker), x_l in zip(points, left_xs):
            d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
            # 右图相对左图往左移（平行光轴、点在前方时的常见约定）。
            x = x_l if eye == "left" else x_l - d / 80.0  # 80：把「像素视差」缩到图坐标好看
            y = 2.4 + 1.1 + (0.35 if z > 3 else 0.0) + (0.55 if z > 5 else 0.0)
            size = 220 if z < 2 else (160 if z < 4 else 110)
            ax.scatter([x], [y], s=size, c=color, marker=marker, zorder=5, edgecolors=INK, linewidths=0.8)
            ax.annotate(
                f"d≈{d:.0f}px" if eye == "left" else "",
                xy=(x, y),
                xytext=(x, y + 1.15),
                ha="center",
                color=color,
                fontsize=10,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8} if eye == "left" else None,
            )
            if eye == "left":
                ax.text(x, 0.55, label.split(" · ")[0], ha="center", color=color, fontsize=10)

        side = "左眼画面" if eye == "left" else "右眼画面"
        ax.set_title(side, color=title_color, fontsize=13)

    fig.suptitle(
        "同一场景：近处点左右差得多，远处点几乎贴在一起",
        color=INK,
        fontsize=13,
        y=1.02,
    )
    # 底部总说明
    fig.text(
        0.5,
        -0.02,
        f"本图用 f={TEXTBOOK_F_PX:.0f} px，B={TEXTBOOK_B_M * 100:.1f} cm。"
        "右图相对左图整体「往左挪」；挪得越多，说明那一点越近。",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    save_fig(fig, "ch01_stereo_pair.png")


def plot_geometry():
    """俯视：两台相机、基线、近点与远点、三角形相似。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.6), layout="constrained")
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(-0.8, 6.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("俯视：基线 B、焦距 f、深度 Z，怎么变成视差 d", fontsize=13, pad=6)

    # 相机：左 L、右 R
    cam_y = 0.6
    left_x, right_x = 3.2, 5.0
    baseline_draw = right_x - left_x
    ax.add_patch(FancyBboxPatch((left_x - 0.35, cam_y - 0.28), 0.7, 0.55,
                                boxstyle="round,pad=0.02", facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.add_patch(FancyBboxPatch((right_x - 0.35, cam_y - 0.28), 0.7, 0.55,
                                boxstyle="round,pad=0.02", facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.text(left_x, cam_y, "L", ha="center", va="center", color=WAVE, fontsize=12, fontweight="bold")
    ax.text(right_x, cam_y, "R", ha="center", va="center", color=TEAL, fontsize=12, fontweight="bold")

    # 基线标注
    ax.annotate(
        "",
        xy=(right_x, cam_y - 0.55),
        xytext=(left_x, cam_y - 0.55),
        arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.3},
    )
    ax.text((left_x + right_x) / 2, cam_y - 0.95, "基线 B", ha="center", color=INK, fontsize=11)

    # 成像平面（示意，画在相机前方一点点）
    focal_draw = 1.15
    plane_y = cam_y + focal_draw
    ax.plot([left_x - 1.1, left_x + 1.1], [plane_y, plane_y], color=WAVE, lw=1.4)
    ax.plot([right_x - 1.1, right_x + 1.1], [plane_y, plane_y], color=TEAL, lw=1.4)
    ax.text(left_x - 1.25, plane_y + 0.15, "像平面", color=WAVE, fontsize=9, ha="right")
    ax.annotate(
        "",
        xy=(left_x, plane_y),
        xytext=(left_x, cam_y + 0.28),
        arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1.0},
    )
    ax.text(left_x - 0.15, (cam_y + plane_y) / 2 + 0.05, "f", color=MUTED, fontsize=11, ha="right")

    # 近点 P_near、远点 P_far（在中线稍偏右，方便看视差）
    mid = (left_x + right_x) / 2
    near_z_draw = 3.2
    far_z_draw = 5.4
    p_near = (mid + 0.55, cam_y + near_z_draw)
    p_far = (mid + 0.15, cam_y + far_z_draw)

    ax.scatter(*p_near, s=90, c=WAVE, zorder=6, edgecolors=INK, linewidths=0.7)
    ax.scatter(*p_far, s=70, c=TEAL, zorder=6, edgecolors=INK, linewidths=0.7)
    ax.text(p_near[0] + 0.25, p_near[1], "近点 P", color=WAVE, fontsize=11, va="center")
    ax.text(p_far[0] + 0.25, p_far[1], "远点 Q", color=TEAL, fontsize=11, va="center")

    # 视线
    for cam, color in ((left_x, WAVE), (right_x, TEAL)):
        ax.plot([cam, p_near[0]], [cam_y, p_near[1]], color=color, lw=1.0, ls="--", alpha=0.85)
        ax.plot([cam, p_far[0]], [cam_y, p_far[1]], color=color, lw=0.9, ls=":", alpha=0.7)

    # 在左/右像平面上标出投影位置（相似三角形直觉）
    def project_on_plane(cam_x, point):
        # 直线从 (cam_x, cam_y) 到 point，与 y=plane_y 的交点
        x0, y0 = cam_x, cam_y
        x1, y1 = point
        t = (plane_y - y0) / (y1 - y0)
        return x0 + t * (x1 - x0), plane_y

    ln = project_on_plane(left_x, p_near)
    rn = project_on_plane(right_x, p_near)
    lf = project_on_plane(left_x, p_far)
    rf = project_on_plane(right_x, p_far)

    ax.scatter([ln[0], rn[0]], [ln[1], rn[1]], s=28, c=WAVE, zorder=7)
    ax.scatter([lf[0], rf[0]], [lf[1], rf[1]], s=22, c=TEAL, zorder=7)

    # 近点视差示意：把右像点平移到左像平面坐标系比较（示意箭头）
    # 画在右侧空白处的放大条
    bar_x0 = 8.3
    ax.text(9.7, 5.6, "水平视差 d（像素）", ha="center", color=INK, fontsize=11)
    # 近
    ax.add_patch(Rectangle((bar_x0, 4.2), 2.8, 0.7, facecolor=PEACH, edgecolor=WAVE, lw=1.2))
    ax.plot([bar_x0 + 0.45, bar_x0 + 2.35], [4.55, 4.55], color=WAVE, lw=2.2)
    ax.plot([bar_x0 + 0.45, bar_x0 + 0.45], [4.4, 4.7], color=WAVE, lw=1.5)
    ax.plot([bar_x0 + 2.35, bar_x0 + 2.35], [4.4, 4.7], color=WAVE, lw=1.5)
    ax.text(9.7, 3.85, "近点：d 大", ha="center", color=WAVE, fontsize=11)
    # 远
    ax.add_patch(Rectangle((bar_x0, 2.5), 2.8, 0.7, facecolor=MINT, edgecolor=TEAL, lw=1.2))
    ax.plot([bar_x0 + 1.05, bar_x0 + 1.75], [2.85, 2.85], color=TEAL, lw=2.2)
    ax.plot([bar_x0 + 1.05, bar_x0 + 1.05], [2.7, 3.0], color=TEAL, lw=1.5)
    ax.plot([bar_x0 + 1.75, bar_x0 + 1.75], [2.7, 3.0], color=TEAL, lw=1.5)
    ax.text(9.7, 2.15, "远点：d 小", ha="center", color=TEAL, fontsize=11)

    ax.text(
        5.5,
        -0.35,
        "相似三角形：Z / f  ≈  B / d   →   Z ≈ f · B / d",
        ha="center",
        color=INK,
        fontsize=12,
    )
    save_fig(fig, "ch01_geometry.png")


def plot_depth_curve():
    """视差 ↔ 深度：近大远小的双曲线。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    depths = np.linspace(0.6, 12.0, 400)
    ds = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, depths)
    ax.plot(ds, depths, color=TEAL, lw=2.2, label="Z = f·B / d", zorder=3)

    marks = []
    for z in TEXTBOOK_DEPTHS_M:
        d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
        marks.append((d, z))
        ax.scatter([d], [z], s=70, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.6)
        ax.annotate(
            f"Z={z:.0f} m\nd={d:.1f} px",
            xy=(d, z),
            xytext=(d + 4.5, z + 0.55),
            fontsize=10,
            color=INK,
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
        )

    finish(ax)
    ax.set_xlabel("水平视差 d（像素）")
    ax.set_ylabel("深度 Z（米）")
    ax.set_title(
        f"近处视差大、远处视差小　（f={TEXTBOOK_F_PX:.0f} px，B={TEXTBOOK_B_M * 100:.1f} cm）"
    )
    ax.set_xlim(0, max(ds) * 1.05)
    ax.set_ylim(0, 12.5)
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.98,
        0.08,
        "d 减半 → Z 大约翻倍",
        transform=ax.transAxes,
        ha="right",
        color=MUTED,
        fontsize=11,
    )
    save_fig(fig, "ch01_depth_curve.png")


def plot_mine():
    """用户改「改这里」后，画一张自己的深度示意。"""
    f = float(MY_FOCAL_PX)
    b = float(MY_BASELINE_M)
    z = float(MY_DEPTH_M)
    if not (10.0 <= f <= 5000.0):
        raise SystemExit("改这里的 MY_FOCAL_PX 请放在 10～5000。")
    if not (0.01 <= b <= 0.5):
        raise SystemExit("改这里的 MY_BASELINE_M 请放在 0.01～0.5 米（约 1～50 cm）。")
    if not (0.2 <= z <= 50.0):
        raise SystemExit("改这里的 MY_DEPTH_M 请放在 0.2～50 米。")

    d = disparity_px(f, b, z)
    z_back = depth_from_disparity(f, b, d)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")

    # 左：标尺式视差条
    ax0 = axes[0]
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 6)
    ax0.axis("off")
    ax0.set_title("你的水平视差", color=WAVE, fontsize=13)
    ax0.add_patch(Rectangle((1.0, 2.4), 8.0, 1.4, facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    # 视差条长度按相对「参考 45px」缩放，夹在合理范围
    bar = np.clip(d / 45.0, 0.08, 0.95) * 7.2
    x0 = 1.4
    ax0.plot([x0, x0 + bar], [3.1, 3.1], color=WAVE, lw=3.0)
    ax0.plot([x0, x0], [2.85, 3.35], color=WAVE, lw=2.0)
    ax0.plot([x0 + bar, x0 + bar], [2.85, 3.35], color=WAVE, lw=2.0)
    ax0.text(5, 4.5, f"d ≈ {d:.2f} 像素", ha="center", color=INK, fontsize=14)
    ax0.text(5, 1.4, f"f={f:.0f} px　B={b * 100:.1f} cm　Z={z:.2f} m", ha="center", color=MUTED, fontsize=11)
    ax0.text(5, 0.6, "近 → 条更长；远 → 条更短", ha="center", color=MUTED, fontsize=10)

    # 右：在深度曲线上标出自己的点
    ax1 = axes[1]
    depths = np.linspace(0.4, max(12.0, z * 1.4), 300)
    ds = disparity_px(f, b, depths)
    ax1.plot(ds, depths, color=TEAL, lw=2.0, zorder=3)
    ax1.scatter([d], [z], s=90, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.7)
    ax1.annotate(
        f"你的点\nZ={z:.2f} m\nd={d:.1f} px",
        xy=(d, z),
        xytext=(d + max(ds) * 0.12, z + max(0.4, z * 0.08)),
        fontsize=10,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
    )
    finish(ax1)
    ax1.set_xlabel("视差 d（像素）")
    ax1.set_ylabel("深度 Z（米）")
    ax1.set_title("套进 Z ≈ f·B / d", color=TEAL, fontsize=13)
    ax1.set_xlim(0, max(ds) * 1.05)
    ax1.set_ylim(0, max(depths) * 1.05)

    fig.suptitle(f"反算核对：用 d 再算回深度 ≈ {z_back:.4f} m（应接近 {z:.4f} m）", fontsize=11)
    save_fig(fig, "ch01_my_depth.png")
    print(f"你的参数：f={f} px，B={b} m，Z={z} m → d={d:.4f} px")


def self_check():
    # 基本公式：Z = f B / d，d = f B / Z
    f, b = TEXTBOOK_F_PX, TEXTBOOK_B_M
    for z in TEXTBOOK_DEPTHS_M:
        d = disparity_px(f, b, z)
        z2 = depth_from_disparity(f, b, d)
        if abs(z2 - z) > 1e-9:
            raise SystemExit(f"往返不一致：Z={z} → d={d} → Z'={z2}")

    # 近大远小
    d_near = disparity_px(f, b, 1.0)
    d_far = disparity_px(f, b, 8.0)
    if not (d_near > d_far > 0):
        raise SystemExit("近处视差应大于远处")

    # 深度翻倍，视差减半
    d1 = disparity_px(f, b, 2.0)
    d2 = disparity_px(f, b, 4.0)
    if abs(d1 / d2 - 2.0) > 1e-9:
        raise SystemExit("深度翻倍时视差应减半")

    # 基线翻倍，视差翻倍
    d_b = disparity_px(f, 2 * b, 2.0)
    if abs(d_b / d1 - 2.0) > 1e-9:
        raise SystemExit("基线翻倍时视差应翻倍")

    # 用户区参数也能算
    d_my = disparity_px(MY_FOCAL_PX, MY_BASELINE_M, MY_DEPTH_M)
    if d_my <= 0:
        raise SystemExit("用户视差应大于 0")

    # 锁定课文四个点的数值，避免以后改坏网页对照
    expected = {
        1.0: f * b / 1.0,
        2.0: f * b / 2.0,
        4.0: f * b / 4.0,
        8.0: f * b / 8.0,
    }
    for z, want in expected.items():
        got = disparity_px(f, b, z)
        if abs(got - want) > 1e-9:
            raise SystemExit(f"课文点 Z={z} 视差不对：{got} vs {want}")

    print("自检通过")


def main():
    use_style()
    plot_stereo_pair()
    plot_geometry()
    plot_depth_curve()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
