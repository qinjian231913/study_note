"""第 2 篇：三维轴、右手定则、转一个点。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch02_3d_axes.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch02_my_rotate.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch02_my_rotate.png。课文对照图不看这几个数。
MY_AXIS = "z"  # 绕哪根轴转：x / y / z
MY_ANGLE_DEG = 60.0  # 主动旋转角度（度）。正角按右手定则
MY_POINT = (1.0, 0.2, 0.0)  # 被转的点 (x, y, z)
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def rot_x(theta):
    """绕 x 轴主动旋转矩阵。θ 为弧度。右手拇指朝 +x，四指弯曲为正方向。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta):
    """绕 y 轴主动旋转矩阵。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta):
    """绕 z 轴主动旋转矩阵。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_about(axis, theta):
    axis = axis.lower()
    if axis == "x":
        return rot_x(theta)
    if axis == "y":
        return rot_y(theta)
    if axis == "z":
        return rot_z(theta)
    raise ValueError(f"未知轴: {axis}")


def rotate_point(axis, angle_deg, point):
    """主动旋转：转物体/向量。坐标系不动，点跟着转。"""
    R = rot_about(axis, np.deg2rad(angle_deg))
    p = np.asarray(point, dtype=float)
    return R @ p


def setup_3d(ax, elev=22, azim=-60, lim=1.35):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("x", color=INK)
    ax.set_ylabel("y", color=INK)
    ax.set_zlabel("z", color=INK)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.35)


def draw_axes(ax, length=1.15, lw=2.2):
    """右手坐标系三根轴：+x 陶土，+y 青绿，+z 深墨。"""
    colors = {"x": WAVE, "y": TEAL, "z": INK}
    origins = np.zeros(3)
    for name, vec, color in (
        ("x", np.array([length, 0, 0]), colors["x"]),
        ("y", np.array([0, length, 0]), colors["y"]),
        ("z", np.array([0, 0, length]), colors["z"]),
    ):
        ax.quiver(
            *origins,
            *vec,
            color=color,
            arrow_length_ratio=0.12,
            linewidth=lw,
            normalize=False,
        )
        tip = vec * 1.08
        ax.text(*tip, f" {name}", color=color, fontsize=12, fontweight="bold")


def orbit_points(axis, point, n=73):
    """绕指定轴转一整圈的采样点。"""
    angles = np.linspace(0, 2 * np.pi, n)
    pts = []
    for a in angles:
        R = rot_about(axis, a)
        pts.append(R @ np.asarray(point, dtype=float))
    return np.array(pts)


def fig_axes():
    """图 2-1：右手坐标系。"""
    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-55)
    draw_axes(ax)
    # 原点
    ax.scatter([0], [0], [0], color=INK, s=36, zorder=5)
    ax.text(0.05, 0.05, -0.18, "原点 O", color=MUTED, fontsize=10)
    # 提示：x→y→z 符合右手
    ax.text2D(
        0.02,
        0.96,
        "右手系：拇指 +x，食指 +y，中指 +z（另一种口诀）",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
    )
    ax.set_title("三维右手坐标系", pad=8)
    save_fig(fig, "ch02_axes.png")


def fig_right_hand():
    """图 2-2：右手定则——绕某轴正转方向。"""
    fig = plt.figure(figsize=(10.2, 4.0))
    axes_names = ("x", "y", "z")
    elevs = (18, 22, 28)
    azims = (-70, -50, -40)
    for i, axis in enumerate(axes_names):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=elevs[i], azim=azims[i], lim=1.25)
        draw_axes(ax, length=1.05, lw=1.8)
        # 在垂直于轴的平面上画一段正转弧
        t = np.linspace(0.15 * np.pi, 1.55 * np.pi, 40)
        r = 0.72
        if axis == "x":
            arc = np.column_stack([np.zeros_like(t), r * np.cos(t), r * np.sin(t)])
            # 弧上箭头方向：右手拇指 +x → y→z 为正
            tip = arc[-1]
            d = arc[-1] - arc[-2]
        elif axis == "y":
            arc = np.column_stack([r * np.sin(t), np.zeros_like(t), r * np.cos(t)])
            tip = arc[-1]
            d = arc[-1] - arc[-2]
        else:
            arc = np.column_stack([r * np.cos(t), r * np.sin(t), np.zeros_like(t)])
            tip = arc[-1]
            d = arc[-1] - arc[-2]
        ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WAVE, lw=2.4)
        ax.quiver(
            tip[0],
            tip[1],
            tip[2],
            d[0],
            d[1],
            d[2],
            color=WAVE,
            arrow_length_ratio=0.45,
            lw=1.6,
            normalize=True,
            length=0.28,
        )
        ax.set_title(f"绕 {axis} 轴正转（右手定则）", fontsize=11)
    fig.suptitle("拇指指向轴的正方向，四指弯曲 = 正角度转法", color=INK, fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch02_right_hand.png")


def fig_orbits():
    """图 2-3：同一点绕 x / y / z 各转一圈的轨迹。"""
    p0 = np.array([0.85, 0.45, 0.35])
    fig = plt.figure(figsize=(11.0, 4.0))
    for i, axis in enumerate(("x", "y", "z")):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=22, azim=-58, lim=1.3)
        draw_axes(ax, length=1.1, lw=1.6)
        pts = orbit_points(axis, p0)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=WAVE, lw=2.2, alpha=0.9)
        ax.scatter([p0[0]], [p0[1]], [p0[2]], color=TEAL, s=48, zorder=6, label="起点")
        # 半圈处一点，表示走向
        mid = pts[len(pts) // 4]
        ax.scatter([mid[0]], [mid[1]], [mid[2]], color=WAVE, s=28, zorder=6)
        ax.set_title(f"绕 {axis} 转一圈", fontsize=12)
        if i == 0:
            ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(
        f"点 P=({p0[0]:.2f}, {p0[1]:.2f}, {p0[2]:.2f}) 主动旋转轨迹（坐标系不动）",
        color=INK,
        fontsize=12,
        y=1.03,
    )
    fig.tight_layout()
    save_fig(fig, "ch02_orbit_xyz.png")


def fig_active():
    """图 2-4：主动旋转——坐标系不动，点从 P 转到 P'。"""
    p0 = np.array([1.0, 0.0, 0.0])
    angle = 70.0
    p1 = rotate_point("z", angle, p0)

    fig = plt.figure(figsize=(6.4, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=28, azim=-70, lim=1.25)
    draw_axes(ax, length=1.1, lw=1.8)

    # 弧线
    arc = orbit_points("z", p0, n=40)[: int(40 * angle / 360) + 1]
    if len(arc) >= 2:
        ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WAVE, lw=2.0, ls="--")

    ax.scatter([p0[0]], [p0[1]], [p0[2]], color=TEAL, s=70, zorder=6)
    ax.scatter([p1[0]], [p1[1]], [p1[2]], color=WAVE, s=70, zorder=6)
    ax.text(*p0, "  P（转前）", color=TEAL, fontsize=11)
    ax.text(*p1, "  P′（转后）", color=WAVE, fontsize=11)
    # 向量
    ax.quiver(0, 0, 0, *p0, color=TEAL, arrow_length_ratio=0.08, lw=1.5, alpha=0.7)
    ax.quiver(0, 0, 0, *p1, color=WAVE, arrow_length_ratio=0.08, lw=1.5, alpha=0.7)

    ax.set_title(f"主动旋转：绕 z 转 {angle:.0f}°（坐标系不动）", pad=10)
    ax.text2D(
        0.02,
        0.02,
        "教学默认：转物体 / 转向量。若是「转坐标系」（被动），必须另标，且与主动互为逆。",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    save_fig(fig, "ch02_active.png")


def fig_my_rotate():
    """只跟随「改这里」。"""
    axis = MY_AXIS.lower().strip()
    p0 = np.asarray(MY_POINT, dtype=float)
    p1 = rotate_point(axis, MY_ANGLE_DEG, p0)

    fig = plt.figure(figsize=(6.4, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-58, lim=1.35)
    draw_axes(ax, length=1.15, lw=1.8)

    # 完整一圈淡轨迹 + 实际转过的弧
    full = orbit_points(axis, p0, n=90)
    ax.plot(full[:, 0], full[:, 1], full[:, 2], color="#e6dccb", lw=1.2)
    n_arc = max(2, int(90 * (abs(MY_ANGLE_DEG) % 360) / 360) + 1)
    if MY_ANGLE_DEG >= 0:
        arc = full[:n_arc]
    else:
        arc = full[::-1][:n_arc]
    ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WAVE, lw=2.4)

    ax.scatter([p0[0]], [p0[1]], [p0[2]], color=TEAL, s=64, zorder=6)
    ax.scatter([p1[0]], [p1[1]], [p1[2]], color=WAVE, s=64, zorder=6)
    ax.text(*p0, "  P", color=TEAL, fontsize=11)
    ax.text(*p1, "  P′", color=WAVE, fontsize=11)

    p0s = tuple(float(np.round(v, 3)) for v in p0)
    p1s = tuple(float(np.round(v, 4)) for v in p1)
    ax.set_title(
        f"改这里：绕 {axis} 主动转 {MY_ANGLE_DEG:g}°\n"
        f"P={p0s} → P′={p1s}",
        fontsize=11,
    )
    save_fig(fig, "ch02_my_rotate.png")


def self_check():
    """锁住本篇关键约定与几个数值例子。"""
    # 绕 z 转 90°： (1,0,0) → (0,1,0)
    p = rotate_point("z", 90.0, (1.0, 0.0, 0.0))
    assert np.allclose(p, (0.0, 1.0, 0.0), atol=1e-10), p

    # 绕 x 转 90°： (0,1,0) → (0,0,1)
    p = rotate_point("x", 90.0, (0.0, 1.0, 0.0))
    assert np.allclose(p, (0.0, 0.0, 1.0), atol=1e-10), p

    # 绕 y 转 90°： (0,0,1) → (1,0,0)  （右手：拇指 +y，z 转向 x）
    p = rotate_point("y", 90.0, (0.0, 0.0, 1.0))
    assert np.allclose(p, (1.0, 0.0, 0.0), atol=1e-10), p

    # 转 360° 回到原处
    p0 = np.array([0.7, 0.2, -0.4])
    for axis in ("x", "y", "z"):
        p = rotate_point(axis, 360.0, p0)
        assert np.allclose(p, p0, atol=1e-10), (axis, p)

    # 主动旋转矩阵正交且 det = +1
    for axis in ("x", "y", "z"):
        R = rot_about(axis, np.deg2rad(37.0))
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10

    # 「改这里」默认也能算
    assert MY_AXIS.lower() in ("x", "y", "z")
    _ = rotate_point(MY_AXIS, MY_ANGLE_DEG, MY_POINT)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_axes()
    fig_right_hand()
    fig_orbits()
    fig_active()
    fig_my_rotate()
    self_check()


if __name__ == "__main__":
    main()
