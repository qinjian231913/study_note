"""第 6 篇：轴角——一根轴 + 一个角。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch06_axis_angle.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch06_my_axis_angle.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 右手坐标系；正旋转方向按右手定则。
- 主动旋转（转物体 / 转向量）。
- 单位轴 n_hat + 角 theta；Rodrigues；桥接四元数 q=(cos(theta/2), n_hat sin(theta/2))，分量顺序 (w,x,y,z)。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch06_my_axis_angle.png。课文对照图不看这几个数。
MY_NX = 0.0  # 轴方向 x 分量（脚本会自动单位化）
MY_NY = 0.0  # 轴方向 y 分量
MY_NZ = 1.0  # 轴方向 z 分量
MY_THETA_DEG = 70.0  # 绕轴转过的角，度（右手定则）
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
GRID = "#e6dccb"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("轴向量长度不能为 0")
    return v / n


def skew(n):
    """反对称矩阵 [n]_x，使得 [n]_x v = n x v。"""
    x, y, z = n
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rodrigues(n_hat, theta):
    """Rodrigues：绕单位轴 n_hat 主动转 theta（弧度）的 3x3 矩阵。"""
    n = unit(n_hat)
    K = skew(n)
    c, s = np.cos(theta), np.sin(theta)
    return np.eye(3) * c + K * s + np.outer(n, n) * (1.0 - c)


def rotate_vec(n_hat, theta, v):
    """Rodrigues 向量形式：把 v 绕 n_hat 转 theta。"""
    n = unit(n_hat)
    v = np.asarray(v, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    return v * c + np.cross(n, v) * s + n * np.dot(n, v) * (1.0 - c)


def axis_angle_to_quat(n_hat, theta):
    """q = (cos(theta/2), n_hat sin(theta/2))，顺序 (w,x,y,z)。"""
    n = unit(n_hat)
    half = 0.5 * theta
    w = np.cos(half)
    xyz = n * np.sin(half)
    return np.array([w, xyz[0], xyz[1], xyz[2]])


def setup_3d(ax, elev=22, azim=-58, lim=1.35):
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


def draw_world_axes(ax, length=1.05, lw=1.1, alpha=0.3):
    for vec, color in (
        (np.array([length, 0, 0]), WAVE),
        (np.array([0, length, 0]), TEAL),
        (np.array([0, 0, length]), INK),
    ):
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=color, lw=lw, alpha=alpha)


def draw_axis_arrow(ax, direction, color, label, length=1.2, lw=2.6):
    d = unit(direction) * length
    ax.quiver(
        0, 0, 0, *d,
        color=color, arrow_length_ratio=0.12, linewidth=lw, normalize=False,
    )
    ax.text(*(d * 1.12), f" {label}", color=color, fontsize=11, fontweight="bold")


def draw_vector(ax, tip, color, label=None, origin=None, lw=2.2, ls="-"):
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    tip = np.asarray(tip, dtype=float)
    ax.plot(
        [o[0], tip[0]], [o[1], tip[1]], [o[2], tip[2]],
        color=color, lw=lw, ls=ls,
    )
    ax.scatter(*tip, color=color, s=28, depthshade=False)
    if label:
        ax.text(*(tip * 1.08), f" {label}", color=color, fontsize=10)


def perpendicular_basis(n):
    n = unit(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(n, u)
    return u, v


def draw_arc_around_axis(ax, n_hat, start_vec, theta, radius=None, color=TEAL, npts=48):
    """从 start_vec 绕 n_hat 扫过 theta 的一段弧。"""
    n = unit(n_hat)
    v0 = np.asarray(start_vec, dtype=float)
    v_par = n * np.dot(n, v0)
    v_perp = v0 - v_par
    r = np.linalg.norm(v_perp) if radius is None else radius
    if r < 1e-9:
        return
    u = v_perp / np.linalg.norm(v_perp)
    w = np.cross(n, u)
    ts = np.linspace(0, theta, npts)
    pts = v_par + r * (np.outer(np.cos(ts), u) + np.outer(np.sin(ts), w))
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=2.0, alpha=0.9)


def fig_axis_theta():
    """图 6-1：一根单位轴 + 一个角。"""
    n = unit([0.2, 0.3, 1.0])
    theta = np.deg2rad(75)
    v0 = np.array([0.95, 0.15, 0.05])
    v1 = rotate_vec(n, theta, v0)

    fig = plt.figure(figsize=(6.8, 5.9))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-62, lim=1.35)
    draw_world_axes(ax)

    ax.plot(
        [-1.2 * n[0], 1.2 * n[0]],
        [-1.2 * n[1], 1.2 * n[1]],
        [-1.2 * n[2], 1.2 * n[2]],
        color=INK, lw=1.4, ls="--", alpha=0.55,
    )
    draw_axis_arrow(ax, n, WAVE, "单位轴 n", length=1.15, lw=3.0)

    draw_vector(ax, v0, MUTED, "v 转前", lw=2.0, ls="--")
    draw_vector(ax, v1, TEAL, "v' 转后", lw=2.6)

    draw_arc_around_axis(ax, n, v0, theta, color=TEAL)

    u, w = perpendicular_basis(n)
    ring_r = 0.42
    ts = np.linspace(0, 2 * np.pi, 80)
    ring = ring_r * (np.outer(np.cos(ts), u) + np.outer(np.sin(ts), w))
    ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=GRID, lw=1.2, alpha=0.8)

    ax.set_title(
        "轴角：绕单位轴 n 转 theta（右手定则）\n"
        "本图 theta = 75 deg，|n| = 1",
        fontsize=12,
    )
    ax.text2D(
        0.02, 0.02,
        "主动旋转：世界架不动，向量 / 物体绕轴转",
        transform=ax.transAxes, color=MUTED, fontsize=9,
    )
    save_fig(fig, "ch06_axis_theta.png")


def fig_rodrigues():
    """图 6-2：Rodrigues 拆成平行分量不动 + 垂直分量转圈。"""
    n = unit([0.0, 0.0, 1.0])
    theta = np.deg2rad(55)
    v = np.array([0.85, 0.35, 0.55])
    v_par = n * np.dot(n, v)
    v_perp = v - v_par
    v_perp_rot = rotate_vec(n, theta, v_perp)
    v_rot = v_par + v_perp_rot

    fig = plt.figure(figsize=(10.4, 4.8))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax, elev=20, azim=-55, lim=1.25)
    draw_world_axes(ax, length=0.95)
    draw_axis_arrow(ax, n, WAVE, "轴 n", length=1.05, lw=2.6)
    draw_vector(ax, v, INK, "v", lw=2.4)
    draw_vector(ax, v_par, MUTED, "v_par", lw=2.0, ls="--")
    draw_vector(ax, v_perp, TEAL, "v_perp", lw=2.2)
    ax.plot(
        [v_par[0], v[0]], [v_par[1], v[1]], [v_par[2], v[2]],
        color=TEAL, lw=1.4, alpha=0.7,
    )
    ax.set_title("1) 拆成平行 + 垂直\nv_par 贴着轴，v_perp 垂直于轴", fontsize=11)

    ax = fig.add_subplot(1, 2, 2, projection="3d")
    setup_3d(ax, elev=20, azim=-55, lim=1.25)
    draw_world_axes(ax, length=0.95)
    draw_axis_arrow(ax, n, WAVE, "轴 n", length=1.05, lw=2.6)
    draw_vector(ax, v_par, MUTED, "v_par 不动", lw=2.0, ls="--")
    draw_vector(ax, v_perp, TEAL, "v_perp", lw=1.6, ls=":")
    draw_vector(ax, v_perp_rot, TEAL, "v_perp'", lw=2.4)
    draw_vector(ax, v_rot, WAVE, "v' = 拼回", lw=2.6)
    draw_arc_around_axis(ax, n, v_perp, theta, color=TEAL)
    ax.set_title("2) v_perp 绕轴转 theta，再加回 v_par\n这就是 Rodrigues 的人话", fontsize=11)

    fig.suptitle(
        "Rodrigues：平行分量贴轴不动，垂直分量在垂直平面里转",
        color=INK, fontsize=12, y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch06_rodrigues.png")


def fig_sweep():
    """图 6-3：同一根轴、不同角，向量扫出一段圆弧。"""
    n = unit([0.35, 0.2, 1.0])
    v0 = np.array([0.9, 0.1, 0.2])
    angles = [0, 40, 80, 120]

    fig = plt.figure(figsize=(6.8, 5.9))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=22, azim=-50, lim=1.3)
    draw_world_axes(ax)
    draw_axis_arrow(ax, n, WAVE, "轴 n", length=1.15, lw=2.8)

    colors = [MUTED, TEAL, "#0e6b66", WAVE]
    for ang, col in zip(angles, colors):
        vt = rotate_vec(n, np.deg2rad(ang), v0)
        label = f"theta={ang}" if ang in (0, 120) else None
        lw = 2.6 if ang in (0, 120) else 1.8
        draw_vector(ax, vt, col, label, lw=lw, ls="-" if ang else "--")

    draw_arc_around_axis(ax, n, v0, np.deg2rad(120), color=TEAL)

    ax.set_title(
        "同一根轴，角越大扫得越远\n（主动、右手：拇指沿轴，四指弯曲方向为正）",
        fontsize=12,
    )
    save_fig(fig, "ch06_sweep.png")


def fig_to_quat():
    """图 6-4：轴角 → 四元数桥接示意。"""
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    boxes = [
        (0.35, 2.6, 3.5, 3.0, WAVE, "轴角", "单位轴 n\n角 theta\n\n三个自由度\n（轴 2 + 角 1）"),
        (4.25, 2.6, 3.5, 3.0, TEAL, "半角配方", "w = cos(theta/2)\n(x,y,z) = n * sin(theta/2)\n\nq = (w, x, y, z)\n|q| = 1"),
        (8.15, 2.6, 3.5, 3.0, INK, "单位四元数", "下一篇细讲四个数\n\n同一姿态 q 与 -q 等价\n插值更稳、无死锁"),
    ]
    for x, y, w, h, color, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.6, edgecolor=color, facecolor=PAPER,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h - 0.4, title,
            ha="center", va="top", color=color, fontsize=13, fontweight="bold",
        )
        ax.text(
            x + w / 2, y + h / 2 - 0.2, body,
            ha="center", va="center", color=MUTED, fontsize=10,
        )

    for x0, x1 in ((3.85, 4.25), (7.75, 8.15)):
        ax.annotate(
            "",
            xy=(x1, 4.1), xytext=(x0, 4.1),
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.8),
        )

    ax.text(
        6.0, 1.55,
        "q = ( cos(theta/2) ,  n * sin(theta/2) )    标量在前 (w,x,y,z)",
        ha="center", va="center", color=INK, fontsize=12,
    )
    ax.text(
        6.0, 0.55,
        "为什么是半角？转向量时用 q v q^{-1}，角会叠两次——下一篇再展开。本篇先把配方记住。",
        ha="center", color=MUTED, fontsize=10,
    )
    ax.set_title("轴角是通往四元数的桥", fontsize=13, pad=8)
    save_fig(fig, "ch06_to_quat.png")


def fig_my_axis_angle():
    """只跟随「改这里」。"""
    n = unit([MY_NX, MY_NY, MY_NZ])
    theta = np.deg2rad(MY_THETA_DEG)
    R = rodrigues(n, theta)
    q = axis_angle_to_quat(n, theta)
    v0 = np.array([1.0, 0.0, 0.0])
    v1 = R @ v0

    fig = plt.figure(figsize=(6.8, 5.9))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-58, lim=1.35)
    draw_world_axes(ax)
    ax.plot(
        [-1.15 * n[0], 1.15 * n[0]],
        [-1.15 * n[1], 1.15 * n[1]],
        [-1.15 * n[2], 1.15 * n[2]],
        color=INK, lw=1.2, ls="--", alpha=0.5,
    )
    draw_axis_arrow(ax, n, WAVE, "轴 n", length=1.15, lw=2.8)
    draw_vector(ax, v0, MUTED, "e1 转前", lw=2.0, ls="--")
    draw_vector(ax, v1, TEAL, "R e1", lw=2.6)
    draw_arc_around_axis(ax, n, v0, theta, color=TEAL)

    ax.set_title(
        f"改这里：n=({n[0]:.3f},{n[1]:.3f},{n[2]:.3f})，theta={MY_THETA_DEG:g} deg\n"
        f"q~({q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f})",
        fontsize=11,
    )
    save_fig(fig, "ch06_my_axis_angle.png")


def self_check():
    """锁住 Rodrigues、单位轴、半角四元数。"""
    # 绕 z 转 90°：+x → +y（右手、主动）
    R = rodrigues([0, 0, 1], np.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), (0.0, 1.0, 0.0), atol=1e-10)

    # 绕 y 转 90°：+x → −z
    R = rodrigues([0, 1, 0], np.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), (0.0, 0.0, -1.0), atol=1e-10)

    # 绕 x 转 90°：+y → +z
    R = rodrigues([1, 0, 0], np.pi / 2)
    assert np.allclose(R @ np.array([0.0, 1.0, 0.0]), (0.0, 0.0, 1.0), atol=1e-10)

    # theta=0 → 单位阵
    assert np.allclose(rodrigues([1, 2, 3], 0.0), np.eye(3), atol=1e-10)

    # 正交 + det=1
    R = rodrigues(unit([1, -2, 0.5]), np.deg2rad(37))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
    assert abs(np.linalg.det(R) - 1.0) < 1e-10

    # 向量形式与矩阵形式一致
    n = unit([0.2, -0.5, 0.8])
    th = np.deg2rad(63)
    v = np.array([0.3, 0.7, -0.2])
    assert np.allclose(rotate_vec(n, th, v), rodrigues(n, th) @ v, atol=1e-10)

    # 平行分量不动
    v_par = n * 1.7
    assert np.allclose(rotate_vec(n, th, v_par), v_par, atol=1e-10)

    # 四元数：绕 z 转 90° → q = (√2/2, 0, 0, √2/2)
    q = axis_angle_to_quat([0, 0, 1], np.pi / 2)
    assert np.allclose(q, (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)), atol=1e-10)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-10

    # theta=0 → q=(1,0,0,0)
    q0 = axis_angle_to_quat([0, 1, 0], 0.0)
    assert np.allclose(q0, (1.0, 0.0, 0.0, 0.0), atol=1e-10)

    # 「改这里」可算
    n_my = unit([MY_NX, MY_NY, MY_NZ])
    _ = rodrigues(n_my, np.deg2rad(MY_THETA_DEG))
    q_my = axis_angle_to_quat(n_my, np.deg2rad(MY_THETA_DEG))
    assert abs(np.linalg.norm(q_my) - 1.0) < 1e-10

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_axis_theta()
    fig_rodrigues()
    fig_sweep()
    fig_to_quat()
    fig_my_axis_angle()
    self_check()


if __name__ == "__main__":
    main()
