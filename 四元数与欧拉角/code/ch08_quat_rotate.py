"""第 8 篇：用四元数转向量——v' = q v q^{-1}。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch08_quat_rotate.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch08_my_rotate.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 分量顺序 (w, x, y, z)，标量在前。
- 单位四元数；主动旋转、右手系。
- 组合：先 q1 再 q2 → q = q2 ⊗ q1（先做的在右边，与矩阵 R = R2 R1 同侧）。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch08_my_rotate.png。课文对照图不看这几个数。
# 轴角 → 单位四元数；主动绕单位轴转角（度）。
MY_AXIS = (0.0, 0.0, 1.0)  # 旋转轴（不必先单位化，脚本会归一）
MY_ANGLE_DEG = 70.0  # 转角（度），正角按右手定则
MY_POINT = (1.0, 0.2, 0.1)  # 被转的点 / 向量 (x, y, z)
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


# ---------- 四元数基础（(w,x,y,z)） ----------


def q_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-15:
        raise ValueError("零四元数无法归一")
    return q / n


def q_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)


def q_mul(a, b):
    """Hamilton 积 a ⊗ b，分量 (w,x,y,z)。"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=float,
    )


def axis_angle_to_quat(axis, angle_deg):
    """单位轴 + 角（度）→ 单位四元数 (w,x,y,z)。"""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        raise ValueError("旋转轴不能为零向量")
    axis = axis / n
    half = np.deg2rad(angle_deg) * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), *(axis * s)], dtype=float)


def pure_quat(v):
    """三维向量 → 纯虚四元数 (0, x, y, z)。"""
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([0.0, v[0], v[1], v[2]], dtype=float)


def quat_rotate(q, v):
    """主动旋转：v' = q ⊗ v ⊗ q^{-1}（单位 q 时 q^{-1}=共轭）。"""
    q = q_normalize(q)
    vq = pure_quat(v)
    out = q_mul(q_mul(q, vq), q_conj(q))
    return out[1:]


def quat_to_matrix(q):
    """单位四元数 → 3×3 主动旋转矩阵（与 q v q^{-1} 等价）。"""
    q = q_normalize(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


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


def draw_world_axes(ax, length=1.15, lw=1.4, alpha=0.4):
    for vec, color, name in (
        (np.array([length, 0, 0]), WAVE, "x"),
        (np.array([0, length, 0]), TEAL, "y"),
        (np.array([0, 0, length]), INK, "z"),
    ):
        ax.quiver(
            0, 0, 0, *vec,
            color=color,
            arrow_length_ratio=0.12,
            linewidth=lw,
            alpha=alpha,
            normalize=False,
        )
        tip = vec * 1.08
        ax.text(*tip, f" {name}", color=color, fontsize=10, alpha=0.75)


def draw_vector(ax, v, color, label, lw=2.4, alpha=1.0):
    v = np.asarray(v, dtype=float)
    ax.quiver(
        0, 0, 0, *v,
        color=color,
        arrow_length_ratio=0.12,
        linewidth=lw,
        alpha=alpha,
        normalize=False,
    )
    ax.text(*(v * 1.12), f" {label}", color=color, fontsize=11, fontweight="bold")


# ---------- 课文图 ----------


def fig_pure_imag():
    """图 8-1：三维向量写成纯虚四元数。"""
    fig = plt.figure(figsize=(10.4, 4.4))

    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax0, elev=22, azim=-55, lim=1.25)
    draw_world_axes(ax0, length=1.05, alpha=0.35)
    v = np.array([0.9, 0.45, 0.35])
    draw_vector(ax0, v, WAVE, "v", lw=2.6)
    ax0.set_title("空间里的一根箭头 v", fontsize=12, pad=8)

    ax1 = fig.add_subplot(1, 2, 2)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("写成纯虚四元数", fontsize=12, pad=8)

    def box(ax, x, y, w, h, text, fc, ec=INK, fs=12):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.1",
            linewidth=1.5,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    box(ax1, 0.8, 6.4, 8.4, 1.8, "v = (vx, vy, vz)  →  v_q = (0, vx, vy, vz)", PAPER, TEAL, 12)
    box(ax1, 0.8, 4.0, 2.0, 1.5, "w=0", "#f3e2d8", WAVE, 12)
    box(ax1, 3.1, 4.0, 2.0, 1.5, "x=vx", "#d7ebe8", TEAL, 12)
    box(ax1, 5.4, 4.0, 2.0, 1.5, "y=vy", "#d7ebe8", TEAL, 12)
    box(ax1, 7.7, 4.0, 1.5, 1.5, "z=vz", "#d7ebe8", TEAL, 11)
    ax1.text(5.0, 2.6, "标量位故意写成 0：只装「方向与长度」，不装额外扭转角", ha="center", color=MUTED, fontsize=10)
    ax1.text(5.0, 1.4, "约定分量顺序 (w, x, y, z)——标量在前", ha="center", color=MUTED, fontsize=10)
    ax1.text(5.0, 0.5, "转完后取出虚部三元组，就是新向量 v'", ha="center", color=INK, fontsize=10)

    fig.suptitle("第一步：把向量塞进四元数的「虚部三个格子」", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch08_pure_imag.png")


def fig_sandwich():
    """图 8-2：三明治公式 q v q^{-1} 示意。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=INK, fs=13):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=1.6,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")

    box(1.0, 4.2, 2.4, 1.6, "q", "#f3e2d8", WAVE)
    box(4.0, 4.2, 2.4, 1.6, "v_q", PAPER, TEAL)
    box(7.0, 4.2, 2.8, 1.6, "q逆", "#d7ebe8", TEAL)
    ax.annotate("", xy=(3.8, 5.0), xytext=(3.5, 5.0),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.5))
    ax.annotate("", xy=(6.8, 5.0), xytext=(6.5, 5.0),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.5))
    ax.text(6.0, 6.3, "v' = q * v_q * q逆   （单位时 q逆 = 共轭）", ha="center", fontsize=13, color=INK)
    ax.text(6.0, 3.2, "像两片面包夹住馅：左边乘 q，右边乘逆", ha="center", color=MUTED, fontsize=11)

    # 小步骤
    steps = [
        (1.2, 1.2, "1) v_q=(0,v)", PAPER),
        (4.2, 1.2, "2) 左乘 q", "#f3e2d8"),
        (7.4, 1.2, "3) 右乘 q逆", "#d7ebe8"),
    ]
    for x, y, text, fc in steps:
        box(x, y, 2.6, 1.2, text, fc, MUTED, 11)
    ax.text(6.0, 0.35, "取出虚部 → v'；长度不变，只改朝向（主动旋转）", ha="center", color=MUTED, fontsize=10)

    fig.suptitle("三明治公式：用四元数左右夹一下，向量就转了", color=INK, fontsize=13, y=0.98)
    fig.tight_layout()
    save_fig(fig, "ch08_sandwich.png")


def fig_rotate_vec():
    """图 8-3：绕 z 转 70°，箭头从 v 走到 v′。"""
    q = axis_angle_to_quat((0, 0, 1), 70.0)
    v = np.array([1.0, 0.15, 0.2])
    vp = quat_rotate(q, v)
    # 弧
    t = np.linspace(0, np.deg2rad(70.0), 40)
    r_xy = np.linalg.norm(v[:2])
    ang0 = np.arctan2(v[1], v[0])
    arc = np.column_stack(
        [r_xy * np.cos(ang0 + t), r_xy * np.sin(ang0 + t), np.full_like(t, v[2])]
    )

    fig = plt.figure(figsize=(10.2, 4.6))
    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax0, elev=24, azim=-65, lim=1.3)
    draw_world_axes(ax0, length=1.1, alpha=0.35)
    # 轴
    ax0.plot([0, 0], [0, 0], [-1.1, 1.1], color=INK, lw=2.0, ls="--", alpha=0.7)
    ax0.text(0.05, 0.05, 1.15, " 轴 n", color=INK, fontsize=10)
    draw_vector(ax0, v, TEAL, "v", lw=2.4)
    draw_vector(ax0, vp, WAVE, "v'", lw=2.6)
    ax0.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WAVE, lw=1.6, ls=":", alpha=0.9)
    ax0.set_title("绕 +z 主动转 70°", fontsize=12, pad=8)

    ax1 = fig.add_subplot(1, 2, 2)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("数字对照（(w,x,y,z)）", fontsize=12, pad=8)
    lines = [
        f"q = ({q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f})",
        f"|q| = {np.linalg.norm(q):.3f}  (unit)",
        f"v_q = (0, {v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})",
        f"v' ~= ({vp[0]:.3f}, {vp[1]:.3f}, {vp[2]:.3f})",
        f"|v|={np.linalg.norm(v):.3f}, |v'|={np.linalg.norm(vp):.3f}",
    ]
    y = 8.2
    for line in lines:
        ax1.text(0.6, y, line, fontsize=12, color=INK)
        y -= 1.2
    ax1.text(5.0, 1.2, "同一旋转也可写成矩阵：v' = R(q) v", ha="center", color=MUTED, fontsize=11)

    fig.suptitle("现象：夹一下，箭头绕轴走到新位置", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch08_rotate_vec.png")


def fig_compose():
    """图 8-4：组合旋转 = 四元数乘法，与矩阵对照。"""
    q1 = axis_angle_to_quat((0, 0, 1), 50.0)
    q2 = axis_angle_to_quat((1, 0, 0), 60.0)
    q = q_mul(q2, q1)  # 先 q1 再 q2
    R1 = quat_to_matrix(q1)
    R2 = quat_to_matrix(q2)
    R = R2 @ R1
    p0 = np.array([1.0, 0.15, 0.1])
    p_step = quat_rotate(q2, quat_rotate(q1, p0))
    p_once = quat_rotate(q, p0)
    p_mat = R @ p0

    fig = plt.figure(figsize=(11.0, 4.3))

    ax0 = fig.add_subplot(1, 3, 1, projection="3d")
    setup_3d(ax0, elev=20, azim=-65, lim=1.3)
    draw_world_axes(ax0, length=1.05, alpha=0.3)
    p1 = quat_rotate(q1, p0)
    ax0.scatter(*p0, color=TEAL, s=55, zorder=5)
    ax0.scatter(*p1, color=MUTED, s=45, zorder=5)
    ax0.scatter(*p_step, color=WAVE, s=55, zorder=5)
    ax0.text(*p0, "  P", color=TEAL, fontsize=10)
    ax0.text(*p1, "  经 q1", color=MUTED, fontsize=9)
    ax0.text(*p_step, "  经 q2*q1", color=WAVE, fontsize=10)
    ax0.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=TEAL, lw=1.3, ls=":")
    ax0.plot([p1[0], p_step[0]], [p1[1], p_step[1]], [p1[2], p_step[2]], color=WAVE, lw=1.3, ls=":")
    ax0.set_title("分两步：先 q1 再 q2", fontsize=11)

    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    setup_3d(ax1, elev=20, azim=-65, lim=1.3)
    draw_world_axes(ax1, length=1.05, alpha=0.3)
    ax1.scatter(*p0, color=TEAL, s=55)
    ax1.scatter(*p_once, color=WAVE, s=55)
    ax1.text(*p0, "  P", color=TEAL, fontsize=10)
    ax1.text(*p_once, "  P'=q*...", color=WAVE, fontsize=10)
    # 矩阵终点（应重合）
    ax1.scatter(*p_mat, color=INK, s=30, marker="x", linewidths=1.5)
    ax1.text(*(p_mat * 1.05), "  R 同点", color=INK, fontsize=9)
    ax1.set_title("一步：q = q2 * q1", fontsize=11)

    ax2 = fig.add_subplot(1, 3, 3)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("和矩阵同一侧书写", fontsize=11)

    def box(ax, x, y, w, h, text, fc, ec=INK):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.1",
            linewidth=1.5,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12, color=INK)

    box(ax2, 0.5, 7.0, 2.8, 1.4, "q2", "#f3e2d8", WAVE)
    box(ax2, 3.6, 7.0, 2.8, 1.4, "q1", "#d7ebe8", TEAL)
    box(ax2, 6.8, 7.0, 2.4, 1.4, "v_q", PAPER, INK)
    ax2.text(5.0, 5.9, "q = q2 * q1     R = R2 R1", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax2.text(5.0, 4.6, "主动：先做的写在右边", ha="center", color=MUTED, fontsize=11)
    err = np.linalg.norm(p_once - p_mat)
    ax2.text(5.0, 3.2, f"本例 |P'_quat - P'_mat| ≈ {err:.1e}", ha="center", color=TEAL, fontsize=11)
    ax2.text(5.0, 1.8, "q1=绕 z 50°, q2=绕 x 60°", ha="center", color=MUTED, fontsize=10)
    ax2.text(5.0, 0.7, "一般 q2*q1 ≠ q1*q2（不可随便换序）", ha="center", color=MUTED, fontsize=10)

    fig.suptitle("组合旋转 = 四元数乘法（与矩阵对照）", color=INK, fontsize=13, y=1.03)
    fig.tight_layout()
    save_fig(fig, "ch08_compose.png")


def fig_compare():
    """图 8-5：四元数转向量 vs 矩阵乘法对照表图。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def cell(x, y, w, h, text, fc, fs=11, bold=False):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="square,pad=0",
            linewidth=1.2,
            edgecolor=INK,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal",
        )

    headers = [("维度", 0.4), ("旋转矩阵", 3.2), ("单位四元数", 7.6)]
    widths = [2.6, 4.2, 4.2]
    rows = [
        ("转一个点", "v' = R v", "v' = q v_q q逆"),
        ("组合两次", "R = R2 R1", "q = q2 * q1"),
        ("个数", "9（有约束）", "4（单位约束）"),
        ("逆", "R^T", "共轭 q*"),
        ("死锁", "无欧拉奇异", "无欧拉奇异"),
    ]
    # header
    x0 = 0.4
    for (lab, _), w in zip(headers, widths):
        cell(x0, 8.2, w, 1.1, lab, "#f3e2d8" if lab != "维度" else GRID, 12, True)
        x0 += w

    y = 7.0
    for i, (a, b, c) in enumerate(rows):
        fc = PAPER if i % 2 == 0 else "#fff8ef"
        x0 = 0.4
        for text, w in zip((a, b, c), widths):
            cell(x0, y, w, 1.05, text, fc, 11)
            x0 += w
        y -= 1.1

    ax.text(6.0, 0.9, "两边描述同一几何；工程里常「内存存 q，渲染时换成 R」", ha="center", color=MUTED, fontsize=11)
    fig.suptitle("同一套主动旋转：矩阵写法 vs 四元数写法", color=INK, fontsize=13, y=0.98)
    fig.tight_layout()
    save_fig(fig, "ch08_compare.png")


def fig_my_rotate():
    """改这里：自定义轴角转一个点。"""
    q = axis_angle_to_quat(MY_AXIS, MY_ANGLE_DEG)
    v = np.asarray(MY_POINT, dtype=float)
    vp = quat_rotate(q, v)
    Rm = quat_to_matrix(q)
    vp_m = Rm @ v
    axis = np.asarray(MY_AXIS, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-15)

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    setup_3d(ax, elev=22, azim=-58, lim=1.35)
    draw_world_axes(ax, length=1.1, alpha=0.35)
    ax.plot(
        [-axis[0] * 1.2, axis[0] * 1.2],
        [-axis[1] * 1.2, axis[1] * 1.2],
        [-axis[2] * 1.2, axis[2] * 1.2],
        color=INK, lw=1.8, ls="--", alpha=0.65,
    )
    draw_vector(ax, v, TEAL, "v", lw=2.4)
    draw_vector(ax, vp, WAVE, "v'", lw=2.6)
    ax.scatter(*vp_m, color=INK, s=28, marker="x", linewidths=1.4)

    qs = ", ".join(f"{c:.3f}" for c in q)
    vs = tuple(float(np.round(x, 4)) for x in v)
    vps = tuple(float(np.round(x, 4)) for x in vp)
    ax.set_title(
        f"改这里：轴 {tuple(np.round(axis, 3))}，角 {MY_ANGLE_DEG:g}°\n"
        f"q=({qs}), |q|={np.linalg.norm(q):.4f}\n"
        f"v={vs} → v'={vps}  |v'-R v|≈{np.linalg.norm(vp - vp_m):.1e}",
        fontsize=10,
    )
    save_fig(fig, "ch08_my_rotate.png")


def self_check():
    """锁住本篇关键约定与数值例子。"""
    # 绕 z 90°：e1 → e2
    qz = axis_angle_to_quat((0, 0, 1), 90.0)
    assert np.allclose(qz, (np.sqrt(0.5), 0, 0, np.sqrt(0.5)), atol=1e-10)
    e1 = np.array([1.0, 0.0, 0.0])
    assert np.allclose(quat_rotate(qz, e1), (0.0, 1.0, 0.0), atol=1e-10)

    # 单位长度与共轭即逆
    assert abs(np.linalg.norm(qz) - 1.0) < 1e-12
    assert np.allclose(q_mul(qz, q_conj(qz)), (1.0, 0, 0, 0), atol=1e-12)

    # 三明治 ≡ 矩阵
    q = axis_angle_to_quat((1, 1, 0), 37.0)
    R = quat_to_matrix(q)
    rng = np.random.default_rng(8)
    for _ in range(8):
        v = rng.normal(size=3)
        assert np.allclose(quat_rotate(q, v), R @ v, atol=1e-10)

    # 组合：先 q1 再 q2 ≡ q2⊗q1 ≡ R2 R1
    q1 = axis_angle_to_quat((0, 0, 1), 40.0)
    q2 = axis_angle_to_quat((1, 0, 0), 55.0)
    q12 = q_mul(q2, q1)
    R1, R2 = quat_to_matrix(q1), quat_to_matrix(q2)
    p = np.array([0.7, -0.3, 0.4])
    step = quat_rotate(q2, quat_rotate(q1, p))
    once = quat_rotate(q12, p)
    mat = (R2 @ R1) @ p
    assert np.allclose(step, once, atol=1e-10)
    assert np.allclose(once, mat, atol=1e-10)
    # 不可交换（本例）
    assert not np.allclose(q_mul(q1, q2), q12, atol=1e-8)

    # 纯虚：标量位为 0
    vq = pure_quat((1, 2, 3))
    assert vq[0] == 0.0 and np.allclose(vq[1:], (1, 2, 3))

    # 「改这里」
    qm = axis_angle_to_quat(MY_AXIS, MY_ANGLE_DEG)
    assert abs(np.linalg.norm(qm) - 1.0) < 1e-10
    _ = quat_rotate(qm, MY_POINT)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pure_imag()
    fig_sandwich()
    fig_rotate_vec()
    fig_compose()
    fig_compare()
    fig_my_rotate()
    self_check()


if __name__ == "__main__":
    main()
