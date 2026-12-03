"""第 1 篇：二维平面上，一个角就够了。

在「四元数与欧拉角」文件夹里运行：

    .\\.venv\\Scripts\\python.exe code\\ch01_2d_angle.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch01_2d_angle.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch01_my_rotate.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch01_my_rotate.png
MY_THETA_DEG = 60.0  # 绕原点逆时针转多少度（正数 = 正方向）
MY_POINT = (1.5, 0.4)  # 转之前的点 (x, y)
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def rot2(theta_rad: float) -> np.ndarray:
    """2×2 主动旋转矩阵：把列向量绕原点逆时针转 theta_rad 弧度。"""
    c = float(np.cos(theta_rad))
    s = float(np.sin(theta_rad))
    return np.array([[c, -s], [s, c]], dtype=float)


def apply_rot(point, theta_rad: float) -> np.ndarray:
    p = np.asarray(point, dtype=float).reshape(2)
    return rot2(theta_rad) @ p


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=2.4):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def draw_axes_labels(ax):
    ax.text(2.15, 0.08, "x", color=MUTED, fontsize=12)
    ax.text(0.08, 2.15, "y", color=MUTED, fontsize=12)


def draw_point_arrow(ax, point, color, label, lw=2.2, zorder=4):
    x, y = float(point[0]), float(point[1])
    ax.plot([0, x], [0, y], color=color, lw=lw, zorder=zorder)
    ax.scatter([x], [y], s=48, color=color, zorder=zorder + 1, edgecolors="white", linewidths=0.8)
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
        zorder=zorder,
    )
    ax.text(x + 0.08, y + 0.08, label, color=color, fontsize=11, zorder=zorder + 2)


def plot_plane_theta():
    """图 1-1：一点绕原点转 θ，弧线标出正方向。"""
    theta_deg = 55.0
    theta = np.deg2rad(theta_deg)
    p0 = np.array([1.8, 0.0])
    p1 = apply_rot(p0, theta)

    fig, ax = plt.subplots(figsize=(7.2, 7.0), layout="constrained")
    setup_plane(ax, lim=2.5)
    draw_axes_labels(ax)

    # 轨迹虚线弧
    arc_r = 1.8
    arc = Arc(
        (0, 0),
        2 * arc_r,
        2 * arc_r,
        angle=0,
        theta1=0,
        theta2=theta_deg,
        color=TEAL,
        lw=1.6,
        ls=(0, (4, 3)),
        zorder=2,
    )
    ax.add_patch(arc)

    # 正方向小箭头（弧中点附近）
    mid = theta / 2
    tip = np.array([arc_r * np.cos(mid), arc_r * np.sin(mid)])
    tang = np.array([-np.sin(mid), np.cos(mid)]) * 0.28
    ax.annotate(
        "",
        xy=tip + tang * 0.15,
        xytext=tip - tang * 0.55,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=12),
        zorder=3,
    )
    ax.text(1.05, 1.15, "正方向\n（逆时针）", color=TEAL, fontsize=11, ha="center")

    draw_point_arrow(ax, p0, MUTED, "转前 p", lw=1.8, zorder=3)
    draw_point_arrow(ax, p1, WAVE, "转后 p′", lw=2.3, zorder=5)

    ax.text(0.55, 0.22, f"θ = {theta_deg:.0f}°", color=WAVE, fontsize=13)
    ax.set_title("平面上绕原点转一个角")
    save(fig, "ch01_plane_theta.png")


def plot_ccw_convention():
    """图 1-2：右手定则在二维里 = 拇指朝外、四指逆时针。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), layout="constrained")

    # 左：屏幕平面，逆时针
    ax = axes[0]
    setup_plane(ax, lim=2.2)
    draw_axes_labels(ax)
    circle = plt.Circle((0, 0), 1.35, fill=False, color=TEAL, lw=1.5, zorder=2)
    ax.add_patch(circle)
    for deg in (20, 110, 200, 290):
        a = np.deg2rad(deg)
        b = np.deg2rad(deg + 35)
        ax.annotate(
            "",
            xy=(1.35 * np.cos(b), 1.35 * np.sin(b)),
            xytext=(1.35 * np.cos(a), 1.35 * np.sin(a)),
            arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.6, mutation_scale=11),
            zorder=4,
        )
    ax.text(0, 0, "⊙\n朝外", ha="center", va="center", color=INK, fontsize=13)
    ax.set_title("纸面：逆时针为正")

    # 右：右手示意（简化）
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#fffdf8")
    # 拇指朝外：用圆点 + 射线示意
    ax.scatter([3.2], [3.8], s=420, color=TEAL, zorder=3, edgecolors=INK, linewidths=1.2)
    ax.text(3.2, 3.8, "⊙", ha="center", va="center", color="white", fontsize=16, zorder=4)
    ax.text(3.2, 5.3, "拇指：穿出纸面\n（朝向你）", ha="center", color=TEAL, fontsize=11)
    # 四指弯成弧
    arc = Arc((3.2, 3.8), 4.2, 4.2, angle=0, theta1=-40, theta2=220, color=WAVE, lw=2.4)
    ax.add_patch(arc)
    tip_a = np.deg2rad(200)
    ax.annotate(
        "",
        xy=(3.2 + 2.1 * np.cos(tip_a), 3.8 + 2.1 * np.sin(tip_a)),
        xytext=(3.2 + 2.1 * np.cos(tip_a + 0.35), 3.8 + 2.1 * np.sin(tip_a + 0.35)),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.0, mutation_scale=14),
    )
    ax.text(7.2, 3.8, "四指弯曲\n= 正转方向", ha="center", va="center", color=WAVE, fontsize=12)
    ax.set_title("右手定则（二维特例）")

    fig.suptitle("本专题约定：正角 = 逆时针 = 右手拇指朝外时四指所指", color=INK, fontsize=13)
    save(fig, "ch01_ccw_convention.png")


def plot_matrix_action():
    """图 1-3：矩阵把点乘过去；对照转前转后。"""
    theta_deg = 40.0
    theta = np.deg2rad(theta_deg)
    p0 = np.array([1.6, 0.5])
    p1 = apply_rot(p0, theta)
    R = rot2(theta)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8), layout="constrained")

    ax = axes[0]
    setup_plane(ax, lim=2.4)
    draw_axes_labels(ax)
    draw_point_arrow(ax, p0, MUTED, f"p = ({p0[0]:.1f}, {p0[1]:.1f})", lw=1.8)
    draw_point_arrow(ax, p1, WAVE, f"p′ = ({p1[0]:.2f}, {p1[1]:.2f})", lw=2.3)
    arc = Arc((0, 0), 2.0, 2.0, angle=0, theta1=np.rad2deg(np.arctan2(p0[1], p0[0])),
              theta2=np.rad2deg(np.arctan2(p1[1], p1[0])), color=TEAL, lw=1.4, ls=(0, (3, 2)))
    ax.add_patch(arc)
    ax.set_title(f"主动旋转 θ = {theta_deg:.0f}°")

    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.88, "2×2 旋转矩阵", ha="center", fontsize=14, color=INK)
    ax.text(
        0.5,
        0.62,
        f"R = [[{R[0, 0]:.3f}, {R[0, 1]:.3f}],\n"
        f"     [{R[1, 0]:.3f}, {R[1, 1]:.3f}]]",
        ha="center",
        va="center",
        fontsize=13,
        family="monospace",
        color=WAVE,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fffdf8", edgecolor=WAVE, linewidth=1.2),
    )
    ax.text(
        0.5,
        0.28,
        "人话：新 x = 旧 x·cosθ − 旧 y·sinθ\n"
        "　　　新 y = 旧 x·sinθ + 旧 y·cosθ\n\n"
        "左边乘一次，点就转到新位置。",
        ha="center",
        va="center",
        fontsize=12,
        color=MUTED,
    )
    ax.set_title("公式算出来的数")
    save(fig, "ch01_matrix_action.png")


def plot_mine():
    """「改这里」只影响这一张。"""
    theta = np.deg2rad(MY_THETA_DEG)
    p0 = np.asarray(MY_POINT, dtype=float)
    p1 = apply_rot(p0, theta)

    fig, ax = plt.subplots(figsize=(7.0, 6.8), layout="constrained")
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax)
    draw_point_arrow(ax, p0, MUTED, "转前", lw=1.8)
    draw_point_arrow(ax, p1, WAVE, "转后", lw=2.4)
    r = float(np.linalg.norm(p0))
    if r > 1e-9:
        a0 = np.rad2deg(np.arctan2(p0[1], p0[0]))
        a1 = a0 + MY_THETA_DEG
        ax.add_patch(
            Arc((0, 0), 2 * r, 2 * r, angle=0, theta1=a0, theta2=a1, color=TEAL, lw=1.5, ls=(0, (4, 2)))
        )
    ax.set_title(f"你的旋转：θ = {MY_THETA_DEG:g}°，点 = ({p0[0]:g}, {p0[1]:g})")
    save(fig, "ch01_my_rotate.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 90°：把 (1, 0) 转到 (0, 1)
    p = apply_rot((1.0, 0.0), np.pi / 2)
    if abs(p[0] - 0.0) > 1e-9 or abs(p[1] - 1.0) > 1e-9:
        raise SystemExit(f"自检失败：90° 旋转 (1,0) 得到 {p}")
    # 矩阵正交且行列式为 1
    R = rot2(np.deg2rad(37.0))
    eye = R.T @ R
    if np.max(np.abs(eye - np.eye(2))) > 1e-9:
        raise SystemExit("自检失败：旋转矩阵应保持正交")
    if abs(np.linalg.det(R) - 1.0) > 1e-9:
        raise SystemExit("自检失败：旋转行列式应为 1")
    # 负角 = 顺时针
    q = apply_rot((1.0, 0.0), -np.pi / 2)
    if abs(q[0] - 0.0) > 1e-9 or abs(q[1] - (-1.0)) > 1e-9:
        raise SystemExit(f"自检失败：-90° 应到 (0,-1)，得到 {q}")
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_plane_theta()
    plot_ccw_convention()
    plot_matrix_action()
    plot_mine()
    print("课文对照图：ch01_plane_theta.png、ch01_ccw_convention.png、ch01_matrix_action.png")
    print("你的图：ch01_my_rotate.png（只跟随文件顶部的 MY_THETA_DEG / MY_POINT）")


if __name__ == "__main__":
    main()
