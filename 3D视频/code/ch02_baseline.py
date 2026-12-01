"""第 2 篇：基线与会聚——两台相机怎么摆。

在「3D视频」文件夹里运行：

    MPLCONFIGDIR=.mpl-cache .venv/Scripts/python code/ch02_baseline.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch02_my_rig.png。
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
# 只影响 ch02_my_rig.png。课文图始终用固定参数。
MY_BASELINE_CM = 6.5  # 左右镜头间距（厘米）。约 6～7 接近人眼；太大夸张，太小几乎没立体
MY_CONVERGE_M = 2.0  # 会聚距离（米）。两光轴交汇处 ≈ 零视差平面。平行光轴可想成「交在无穷远」
MY_OBJECT_M = 1.2  # 被摄物距离（米）。比会聚近 → 负视差（出屏）；比会聚远 → 正视差（入屏）
MY_MODE = "converge"  # "parallel" 或 "converge"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定：人眼瞳距锚、三种基线对照
IPD_CM = 6.5
TEXTBOOK_BASELINES_CM = (3.0, 6.5, 14.0)
FOCAL_PX = 800.0  # 假想焦距（像素），只为把视差画成可读数字
SCREEN_PLANE_M = 2.0  # 示意里把「屏幕 / 零视差」画在这一深度


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def disparity_px(baseline_cm, depth_m, focal_px=FOCAL_PX):
    """平行光轴近似：d ≈ f · B / Z。基线用米。"""
    b_m = baseline_cm / 100.0
    if depth_m <= 1e-9:
        return float("inf")
    return focal_px * b_m / depth_m


def signed_disparity_px(baseline_cm, object_m, converge_m, mode="converge", focal_px=FOCAL_PX):
    """相对零视差平面的水平视差（像素）。

    约定（本专题统一）：
    - 负视差：物体比零视差近 → 出屏
    - 正视差：物体比零视差远 → 入屏
    - 平行光轴：零视差在无穷远，常用后期平移把某深度挪到屏幕平面
    """
    d_obj = disparity_px(baseline_cm, object_m, focal_px)
    if mode == "parallel":
        # 把 SCREEN_PLANE_M 当后期对齐的零视差平面
        d_zero = disparity_px(baseline_cm, SCREEN_PLANE_M, focal_px)
    else:
        d_zero = disparity_px(baseline_cm, converge_m, focal_px)
    # 近处原始视差更大；相对屏幕：d_rel = d_zero - d_obj
    # 物体更近 → d_obj > d_zero → d_rel < 0 → 负视差（出屏）
    return d_zero - d_obj


def draw_camera(ax, x, y, yaw_deg, color, label):
    """顶视图小相机：矩形机身 + 朝向箭头。"""
    w, h = 0.22, 0.14
    yaw = np.deg2rad(yaw_deg)
    body = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor="#fffdf8",
        edgecolor=color,
        lw=1.6,
        zorder=5,
    )
    ax.add_patch(body)
    # 朝向
    dx, dy = 0.38 * np.cos(yaw), 0.38 * np.sin(yaw)
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8),
        zorder=6,
    )
    ax.text(x, y - 0.28, label, ha="center", va="top", color=color, fontsize=11, fontweight="bold")


def plot_baseline_three():
    """三种基线：太小 / 接近瞳距 / 太大。"""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), layout="constrained")
    depths = np.linspace(0.6, 6.0, 200)
    titles = ("基线 3 cm\n立体几乎摸不到", "基线 6.5 cm\n接近人眼瞳距", "基线 14 cm\n夸张，容易晕")
    colors = (MUTED, TEAL, WAVE)

    for ax, b_cm, title, color in zip(axes, TEXTBOOK_BASELINES_CM, titles, colors):
        d = [disparity_px(b_cm, z) for z in depths]
        ax.plot(depths, d, color=color, lw=2.4, zorder=3)
        ax.axvline(2.0, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.text(2.05, max(d) * 0.92, "2 m", color=MUTED, fontsize=9)
        # 标 2 m 处的视差
        d2 = disparity_px(b_cm, 2.0)
        ax.scatter([2.0], [d2], color=color, s=36, zorder=4)
        ax.text(2.15, d2, f"{d2:.0f} px", color=color, fontsize=10, va="bottom")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("物体距离 Z（米）")
        ax.set_ylabel("水平视差（像素）" if ax is axes[0] else "")
        finish(ax)
        ax.set_xlim(0.5, 6.2)
        ax.set_ylim(0, max(disparity_px(14.0, 0.6) * 1.05, 50))

    fig.suptitle("同一焦距下：基线越大，同一深度的视差越大", color=INK, fontsize=13)
    save_fig(fig, "ch02_baseline_three.png")


def plot_parallel_vs_converge():
    """顶视图：平行光轴 vs 会聚光轴，零视差落在哪。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained")
    b = 0.65  # 米，放大画清楚
    cam_y = 0.0

    # --- 左：平行 ---
    ax = axes[0]
    ax.set_aspect("equal")
    draw_camera(ax, -b / 2, cam_y, 90, WAVE, "左眼")
    draw_camera(ax, b / 2, cam_y, 90, TEAL, "右眼")
    # 光轴平行向上
    for x, c in ((-b / 2, WAVE), (b / 2, TEAL)):
        ax.plot([x, x], [0.2, 3.6], color=c, lw=1.2, ls=(0, (4, 3)), alpha=0.85)
    ax.annotate(
        "",
        xy=(-b / 2, -0.45),
        xytext=(b / 2, -0.45),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4),
    )
    ax.text(0, -0.62, "基线 B", ha="center", color=INK, fontsize=11)
    # 无穷远零视差示意
    ax.axhline(3.4, color=MUTED, lw=1.4, ls=(0, (2, 2)))
    ax.text(0, 3.55, "零视差 ≈ 无穷远\n（后期可平移到屏幕）", ha="center", va="bottom", color=MUTED, fontsize=10)
    # 近物
    ax.scatter([0.15], [1.4], s=70, color=WAVE, zorder=7)
    ax.text(0.28, 1.4, "近物\n视差大", color=WAVE, fontsize=10, va="center")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.95, 4.0)
    ax.set_title("平行光轴", fontsize=13, color=TEAL)
    ax.axis("off")

    # --- 右：会聚 ---
    ax = axes[1]
    ax.set_aspect("equal")
    converge_y = 2.2
    # 相机朝向交汇点
    left_x, right_x = -b / 2, b / 2
    yaw_l = np.rad2deg(np.arctan2(converge_y - cam_y, 0 - left_x))
    yaw_r = np.rad2deg(np.arctan2(converge_y - cam_y, 0 - right_x))
    draw_camera(ax, left_x, cam_y, yaw_l, WAVE, "左眼")
    draw_camera(ax, right_x, cam_y, yaw_r, TEAL, "右眼")
    ax.plot([left_x, 0], [cam_y + 0.15, converge_y], color=WAVE, lw=1.3, ls=(0, (4, 3)))
    ax.plot([right_x, 0], [cam_y + 0.15, converge_y], color=TEAL, lw=1.3, ls=(0, (4, 3)))
    ax.scatter([0], [converge_y], s=90, facecolors="#fffdf8", edgecolors=INK, lw=1.6, zorder=8)
    ax.text(0.15, converge_y + 0.12, "会聚点\n= 零视差平面", color=INK, fontsize=10, va="bottom")
    # 零视差水平线
    ax.axhline(converge_y, color=MUTED, lw=1.2, ls=(0, (2, 2)), xmin=0.15, xmax=0.85)
    # 出屏 / 入屏物
    ax.scatter([0.2], [1.2], s=60, color=WAVE, zorder=7)
    ax.text(0.35, 1.2, "更近 → 负视差\n（出屏）", color=WAVE, fontsize=9.5, va="center")
    ax.scatter([-0.15], [3.2], s=60, color=TEAL, zorder=7)
    ax.text(0.05, 3.2, "更远 → 正视差\n（入屏）", color=TEAL, fontsize=9.5, va="center")
    ax.annotate(
        "",
        xy=(left_x, -0.45),
        xytext=(right_x, -0.45),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4),
    )
    ax.text(0, -0.62, "基线 B", ha="center", color=INK, fontsize=11)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.95, 4.0)
    ax.set_title("会聚光轴（toe-in）", fontsize=13, color=WAVE)
    ax.axis("off")

    fig.suptitle("光轴怎么摆，决定「屏幕平面」落在多远", color=INK, fontsize=13)
    save_fig(fig, "ch02_axes.png")


def plot_parallax_sign():
    """屏幕平面上：负视差出屏、正视差入屏、零视差贴屏。"""
    use_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # 屏幕
    screen = FancyBboxPatch(
        (3.6, 0.9),
        0.35,
        3.2,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#e5f3f1",
        edgecolor=TEAL,
        lw=2.0,
        zorder=2,
    )
    ax.add_patch(screen)
    ax.text(3.78, 4.3, "屏幕平面\n（零视差）", ha="center", color=TEAL, fontsize=11, fontweight="bold")

    # 观众眼睛
    ax.scatter([1.2, 1.2], [2.0, 2.9], s=80, color=INK, zorder=5)
    ax.text(1.2, 1.55, "观众双眼", ha="center", color=INK, fontsize=11)
    # 视线到出屏物
    ax.plot([1.2, 2.4], [2.45, 2.45], color=WAVE, lw=1.5)
    ax.scatter([2.4], [2.45], s=120, color=WAVE, zorder=6)
    ax.text(2.4, 3.15, "负视差\n虚像出屏", ha="center", color=WAVE, fontsize=11, fontweight="bold")

    # 视线穿屏到入屏物
    ax.plot([1.2, 7.2], [2.2, 2.2], color=TEAL, lw=1.5, ls=(0, (4, 3)))
    ax.scatter([7.2], [2.2], s=120, color=TEAL, zorder=6)
    ax.text(7.2, 2.95, "正视差\n虚像入屏", ha="center", color=TEAL, fontsize=11, fontweight="bold")

    # 贴屏点
    ax.scatter([3.78], [3.5], s=70, facecolors="#fffdf8", edgecolors=INK, lw=1.5, zorder=6)
    ax.text(4.5, 3.55, "零视差：贴在屏上", color=INK, fontsize=10, va="center")

    # 箭头标注深度方向
    ax.annotate(
        "越出屏",
        xy=(2.4, 0.55),
        xytext=(3.5, 0.55),
        color=WAVE,
        fontsize=11,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="<-", color=WAVE, lw=1.2),
    )
    ax.annotate(
        "越入屏",
        xy=(7.2, 0.55),
        xytext=(4.2, 0.55),
        color=TEAL,
        fontsize=11,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )

    ax.set_title("相对屏幕：负视差往外跳，正视差往里缩", color=INK, fontsize=13)
    save_fig(fig, "ch02_parallax.png")


def plot_vertical_disparity():
    """垂直视差从哪来：一只相机抬高 / 滚转。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")

    # 左：正常——同一特征只水平错开
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
    # 左图框、右图框
    ax.add_patch(Rectangle((0.5, 1.0), 4.0, 5.0, fill=False, edgecolor=WAVE, lw=1.8))
    ax.add_patch(Rectangle((5.5, 1.0), 4.0, 5.0, fill=False, edgecolor=TEAL, lw=1.8))
    ax.text(2.5, 6.3, "左眼画面", ha="center", color=WAVE, fontsize=11)
    ax.text(7.5, 6.3, "右眼画面", ha="center", color=TEAL, fontsize=11)
    # 同一特征点
    ax.scatter([2.2], [3.5], s=90, color=WAVE, zorder=4)
    ax.scatter([6.8], [3.5], s=90, color=TEAL, zorder=4)
    ax.annotate(
        "",
        xy=(6.8, 3.5),
        xytext=(2.2, 3.5),
        arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2),
    )
    ax.text(4.5, 3.9, "只有水平差", ha="center", color=MUTED, fontsize=11)
    ax.set_title("正常：大脑好融合", fontsize=12, color=TEAL)
    ax.set_xticks([])
    ax.set_yticks([])

    # 右：一只相机抬高 → 垂直错开
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0.5, 1.0), 4.0, 5.0, fill=False, edgecolor=WAVE, lw=1.8))
    ax.add_patch(Rectangle((5.5, 1.0), 4.0, 5.0, fill=False, edgecolor=TEAL, lw=1.8))
    ax.text(2.5, 6.3, "左眼画面", ha="center", color=WAVE, fontsize=11)
    ax.text(7.5, 6.3, "右眼画面", ha="center", color=TEAL, fontsize=11)
    ax.scatter([2.2], [3.5], s=90, color=WAVE, zorder=4)
    ax.scatter([6.8], [4.6], s=90, color=TEAL, zorder=4)
    ax.annotate(
        "",
        xy=(6.8, 4.6),
        xytext=(6.8, 3.5),
        arrowprops=dict(arrowstyle="<->", color=WAVE, lw=1.4),
    )
    ax.text(7.15, 4.05, "垂直差", color=WAVE, fontsize=11, va="center")
    ax.plot([2.2, 6.8], [3.5, 3.5], color=MUTED, lw=0.9, ls=(0, (3, 3)))
    ax.set_title("相机一高一低 / 歪了：垂直视差", fontsize=12, color=WAVE)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle("垂直视差几乎帮不上「远近」，却会让融合失败——必须先消掉", color=INK, fontsize=12)
    save_fig(fig, "ch02_vertical.png")


def plot_my_rig():
    """按「改这里」画一台双目：基线、模式、物体深度 → 视差符号。"""
    use_style()
    mode = MY_MODE.strip().lower()
    if mode not in ("parallel", "converge"):
        mode = "converge"
    b_cm = float(MY_BASELINE_CM)
    obj_m = float(MY_OBJECT_M)
    conv_m = float(MY_CONVERGE_M)
    d_rel = signed_disparity_px(b_cm, obj_m, conv_m, mode=mode)

    if abs(d_rel) < 1.0:
        verdict = "≈ 零视差（贴屏）"
        vcolor = INK
    elif d_rel < 0:
        verdict = "负视差 → 出屏"
        vcolor = WAVE
    else:
        verdict = "正视差 → 入屏"
        vcolor = TEAL

    zero_m = SCREEN_PLANE_M if mode == "parallel" else conv_m
    fig, ax = plt.subplots(figsize=(9.0, 5.0), layout="constrained")
    ax.set_aspect("equal")

    # 顶视：相机在 y=0，深度沿 +y
    b_draw = max(b_cm / 100.0, 0.15)
    scale = 1.0
    max_y = max(obj_m, zero_m, conv_m if mode == "converge" else 0) * 1.25 + 0.4

    if mode == "parallel":
        yaw_l = yaw_r = 90.0
    else:
        yaw_l = np.rad2deg(np.arctan2(conv_m, 0 - (-b_draw / 2)))
        yaw_r = np.rad2deg(np.arctan2(conv_m, 0 - (b_draw / 2)))

    draw_camera(ax, -b_draw / 2, 0, yaw_l, WAVE, "左")
    draw_camera(ax, b_draw / 2, 0, yaw_r, TEAL, "右")
    ax.annotate(
        "",
        xy=(-b_draw / 2, -0.35),
        xytext=(b_draw / 2, -0.35),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3),
    )
    ax.text(0, -0.55, f"B = {b_cm:.1f} cm", ha="center", color=INK, fontsize=11)

    # 零视差线
    ax.axhline(zero_m, color=MUTED, lw=1.5, ls=(0, (3, 3)))
    ax.text(
        b_draw / 2 + 0.35,
        zero_m,
        f"零视差 @ {zero_m:.2f} m",
        color=MUTED,
        fontsize=10,
        va="center",
    )

    # 物体
    ax.scatter([0.0], [obj_m], s=110, color=vcolor, zorder=8)
    ax.text(0.2, obj_m, f"物体 @ {obj_m:.2f} m", color=vcolor, fontsize=11, va="bottom")

    if mode == "converge":
        ax.plot([-b_draw / 2, 0], [0.12, conv_m], color=WAVE, lw=1.0, ls=(0, (4, 3)), alpha=0.7)
        ax.plot([b_draw / 2, 0], [0.12, conv_m], color=TEAL, lw=1.0, ls=(0, (4, 3)), alpha=0.7)

    mode_cn = "平行光轴" if mode == "parallel" else "会聚光轴"
    ax.set_title(
        f"我的双目：{mode_cn}　相对视差 ≈ {d_rel:+.1f} px　{verdict}",
        color=vcolor,
        fontsize=12,
    )
    ax.set_xlim(-max(1.2, b_draw) * 1.4, max(1.2, b_draw) * 1.8)
    ax.set_ylim(-0.9, max_y)
    ax.set_xlabel("横向（米）")
    ax.set_ylabel("深度 Z（米）")
    finish(ax)
    save_fig(fig, "ch02_my_rig.png")


def self_check():
    """断言关键关系，打印「自检通过」。"""
    # 1) 视差与基线成正比、与深度成反比
    d1 = disparity_px(6.5, 2.0)
    d2 = disparity_px(13.0, 2.0)
    assert abs(d2 / d1 - 2.0) < 1e-9, "基线加倍，视差应加倍"
    d3 = disparity_px(6.5, 4.0)
    assert abs(d1 / d3 - 2.0) < 1e-9, "深度加倍，视差应减半"

    # 2) 会聚：物体恰在会聚距离 → 相对视差 ≈ 0
    d0 = signed_disparity_px(6.5, 2.0, 2.0, mode="converge")
    assert abs(d0) < 1e-6, "会聚点上应为零视差"

    # 3) 比会聚近 → 负（出屏）；比会聚远 → 正（入屏）
    d_near = signed_disparity_px(6.5, 1.0, 2.0, mode="converge")
    d_far = signed_disparity_px(6.5, 4.0, 2.0, mode="converge")
    assert d_near < 0, "近物应为负视差（出屏）"
    assert d_far > 0, "远物应为正视差（入屏）"

    # 4) 人眼瞳距锚在 6～7 cm
    assert 6.0 <= IPD_CM <= 7.0

    # 5) 课文三档基线顺序
    assert TEXTBOOK_BASELINES_CM[0] < TEXTBOOK_BASELINES_CM[1] < TEXTBOOK_BASELINES_CM[2]

    print("自检通过")


def main():
    use_style()
    plot_baseline_three()
    plot_parallel_vs_converge()
    plot_parallax_sign()
    plot_vertical_disparity()
    plot_my_rig()
    self_check()


if __name__ == "__main__":
    main()
