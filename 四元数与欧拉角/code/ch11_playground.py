"""第 11 篇：自己转——拖姿态看三种写法（收官）。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch11_playground.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch11_my_playground.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 右手系；主动旋转（转物体）。
- 欧拉角默认 ZYX：先 yaw(Z)，再 pitch(Y)，再 roll(X)。
  列向量：p' = Rz(yaw) Ry(pitch) Rx(roll) p（先应用的在右边 = 先 roll）。
- 四元数分量 (w, x, y, z)，标量在前；单位四元数；q 与 -q 同姿态。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch11_my_playground.png。课文对照图不看这几个数。
# 三种写法任选「源」：改 MY_SOURCE 后，只用对应那一组数生成姿态。
MY_SOURCE = "euler"  # "euler" | "axis" | "quat"

# —— 欧拉角（度），ZYX ——
MY_YAW_DEG = 40.0
MY_PITCH_DEG = 25.0
MY_ROLL_DEG = 15.0

# —— 轴角：单位轴 + 角（度）——
MY_AXIS = (0.0, 0.0, 1.0)
MY_ANGLE_DEG = 55.0

# —— 四元数 (w,x,y,z)；脚本会归一化 ——
MY_QUAT = (0.92, 0.1, 0.2, 0.3)
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
GRID = "#e6dccb"
PEACH = "#f3e6d8"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


# ---------- 基础旋转 ----------


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_zyx_matrix(yaw_deg, pitch_deg, roll_deg):
    """ZYX 主动：内旋先 yaw 再 pitch 再 roll。p' = Rz Ry Rx p。"""
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    roll = np.deg2rad(roll_deg)
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def gimbal_axes(yaw_deg, pitch_deg):
    """三根万向节轴在世界系下的方向（与第 5 篇相同）。"""
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    yaw_axis = np.array([0.0, 0.0, 1.0])
    pitch_axis = rot_z(yaw) @ np.array([0.0, 1.0, 0.0])
    roll_axis = rot_z(yaw) @ rot_y(pitch) @ np.array([1.0, 0.0, 0.0])
    return yaw_axis, pitch_axis, roll_axis


def axis_alignment(yaw_deg, pitch_deg):
    yaw_axis, _, roll_axis = gimbal_axes(yaw_deg, pitch_deg)
    return float(np.abs(np.dot(yaw_axis, roll_axis)))


# ---------- 四元数 ----------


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
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        raise ValueError("旋转轴不能为零向量")
    axis = axis / n
    half = np.deg2rad(angle_deg) * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), *(axis * s)], dtype=float)


def quat_to_axis_angle(q):
    """单位四元数 → (单位轴, 角°)。θ∈[0,180]；θ≈0 时轴取 +z。"""
    q = q_normalize(q)
    if q[0] < 0:
        q = -q  # 取 w≥0 那一侧，角落在 [0,180]
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sin(angle * 0.5)
    if s < 1e-8:
        return np.array([0.0, 0.0, 1.0]), 0.0
    axis = q[1:] / s
    return axis, float(np.rad2deg(angle))


def quat_to_matrix(q):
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


def matrix_to_quat(R):
    """正交旋转矩阵 → 单位四元数 (w,x,y,z)，取 w≥0。"""
    R = np.asarray(R, dtype=float)
    t = float(np.trace(R))
    if t > 0.0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = q_normalize([w, x, y, z])
    if q[0] < 0:
        q = -q
    return q


def matrix_to_euler_zyx(R):
    """R = Rz Ry Rx → (yaw°, pitch°, roll°)。靠近 ±90° 俯仰时 yaw/roll 纠缠。"""
    R = np.asarray(R, dtype=float)
    sp = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = np.arcsin(sp)
    cp = np.cos(pitch)
    if abs(cp) > 1e-6:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
    else:
        # 死锁：把自由度塞给 yaw，roll 置 0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
        roll = 0.0
    return float(np.rad2deg(yaw)), float(np.rad2deg(pitch)), float(np.rad2deg(roll))


def euler_to_quat(yaw_deg, pitch_deg, roll_deg):
    return matrix_to_quat(euler_zyx_matrix(yaw_deg, pitch_deg, roll_deg))


def pose_from_source(source, yaw, pitch, roll, axis, angle_deg, quat):
    """按源生成统一姿态：返回 (R, q, axis, angle, yaw, pitch, roll)。"""
    source = source.lower().strip()
    if source == "euler":
        R = euler_zyx_matrix(yaw, pitch, roll)
        q = matrix_to_quat(R)
        ax, ang = quat_to_axis_angle(q)
        y2, p2, r2 = matrix_to_euler_zyx(R)
        return R, q, ax, ang, y2, p2, r2
    if source == "axis":
        q = axis_angle_to_quat(axis, angle_deg)
        R = quat_to_matrix(q)
        ax, ang = quat_to_axis_angle(q)
        y2, p2, r2 = matrix_to_euler_zyx(R)
        return R, q, ax, ang, y2, p2, r2
    if source == "quat":
        q = q_normalize(quat)
        if q[0] < 0:
            q = -q
        R = quat_to_matrix(q)
        ax, ang = quat_to_axis_angle(q)
        y2, p2, r2 = matrix_to_euler_zyx(R)
        return R, q, ax, ang, y2, p2, r2
    raise ValueError(f"未知 MY_SOURCE: {source}")


# ---------- 画图工具 ----------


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


def draw_world_axes(ax, length=1.05, lw=1.2, alpha=0.35):
    for vec, color in (
        (np.array([length, 0, 0]), WAVE),
        (np.array([0, length, 0]), TEAL),
        (np.array([0, 0, length]), INK),
    ):
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=color, lw=lw, alpha=alpha)


def draw_plane_body(ax, R, scale=0.7):
    """简易飞机：机头 / 右翼 / 上，再加三角机翼示意。"""
    nose = R @ np.array([scale, 0.0, 0.0])
    right = R @ np.array([0.0, scale * 0.55, 0.0])
    up = R @ np.array([0.0, 0.0, scale * 0.38])
    ax.quiver(0, 0, 0, *nose, color=WAVE, arrow_length_ratio=0.16, lw=2.4, normalize=False)
    ax.quiver(0, 0, 0, *right, color=TEAL, arrow_length_ratio=0.2, lw=1.8, normalize=False)
    ax.quiver(0, 0, 0, *up, color=INK, arrow_length_ratio=0.22, lw=1.8, normalize=False)
    ax.text(*(nose * 1.12), " 机头", color=WAVE, fontsize=10)

    # 机翼三角（世界系下用机体点）
    wing = np.array(
        [
            [0.15, 0.0, 0.0],
            [-0.25, 0.55, 0.0],
            [-0.25, -0.55, 0.0],
        ]
    )
    wing_w = (R @ wing.T).T
    ax.plot(
        [wing_w[0, 0], wing_w[1, 0], wing_w[2, 0], wing_w[0, 0]],
        [wing_w[0, 1], wing_w[1, 1], wing_w[2, 1], wing_w[0, 1]],
        [wing_w[0, 2], wing_w[1, 2], wing_w[2, 2], wing_w[0, 2]],
        color=WAVE,
        lw=1.6,
        alpha=0.85,
    )


def fmt_q(q):
    return f"({q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f})"


def fmt_axis(ax):
    return f"({ax[0]:+.2f}, {ax[1]:+.2f}, {ax[2]:+.2f})"


# ---------- 课文图 ----------


def fig_three_codes():
    """图 11-1：同一姿态，三扇窗同时读数。"""
    yaw, pitch, roll = 45.0, 30.0, 20.0
    R, q, ax, ang, y2, p2, r2 = pose_from_source(
        "euler", yaw, pitch, roll, (0, 0, 1), 0, (1, 0, 0, 0)
    )

    fig = plt.figure(figsize=(11.2, 4.6))
    # 左：飞机
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax3, elev=24, azim=-55, lim=1.25)
    draw_world_axes(ax3)
    draw_plane_body(ax3, R, scale=0.75)
    ax3.set_title("同一姿态 · 主动 ZYX", fontsize=12, color=INK)

    # 右：三扇窗读数
    axp = fig.add_subplot(1, 2, 2)
    axp.set_xlim(0, 10)
    axp.set_ylim(0, 10)
    axp.axis("off")
    axp.set_facecolor(PAPER)

    panels = [
        (0.4, 6.6, WAVE, "欧拉角 ZYX", f"yaw  {y2:6.1f}°\npitch {p2:6.1f}°\nroll  {r2:6.1f}°"),
        (0.4, 3.5, TEAL, "轴角", f"轴 = {fmt_axis(ax)}\n角 θ = {ang:.1f}°"),
        (0.4, 0.4, INK, "四元数 (w,x,y,z)", f"q = {fmt_q(q)}\n‖q‖ = {np.linalg.norm(q):.4f}"),
    ]
    for x, y, color, title, body in panels:
        box = FancyBboxPatch(
            (x, y), 9.2, 2.7,
            boxstyle="round,pad=0.12,rounding_size=0.25",
            facecolor="#fffdf8",
            edgecolor=color,
            linewidth=2.0,
        )
        axp.add_patch(box)
        axp.text(x + 0.35, y + 2.15, title, color=color, fontsize=12, fontweight="bold")
        axp.text(x + 0.35, y + 0.45, body, color=INK, fontsize=11, va="bottom")

    axp.set_title("三扇窗：写法不同，姿态同一", fontsize=12, color=INK, pad=8)
    fig.suptitle(
        "收官对照：拖任意一扇窗，另外两扇应跟着走（本图为固定姿态快照）",
        fontsize=12,
        color=MUTED,
        y=0.02,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig(fig, "ch11_three_codes.png")


def fig_roadmap():
    """图 11-2：四条主线收成一张图。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    cards = [
        (0.35, 3.7, WAVE, "① 先会转", "第 0–2 篇", "现象 → 二维一角\n→ 三维轴与右手"),
        (3.15, 3.7, TEAL, "② 三种写法", "第 3–5 篇", "矩阵 → 欧拉顺序\n→ 万向节死锁"),
        (5.95, 3.7, INK, "③ 四元数登场", "第 6–8 篇", "轴角桥 → 四个数\n→ 三明治转向量"),
        (8.75, 3.7, WAVE, "④ 互转与动手", "第 9–11 篇", "换算 → SLERP\n→ 本篇拖姿态"),
    ]
    for x, y, color, title, span, body in cards:
        box = FancyBboxPatch(
            (x, y), 2.55, 3.0,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            facecolor="#fffdf8",
            edgecolor=color,
            linewidth=2.2,
        )
        ax.add_patch(box)
        ax.text(x + 1.27, y + 2.45, title, ha="center", color=color, fontsize=12, fontweight="bold")
        ax.text(x + 1.27, y + 1.95, span, ha="center", color=MUTED, fontsize=10)
        ax.text(x + 1.27, y + 0.85, body, ha="center", color=INK, fontsize=11, va="center")

    # 箭头
    for x0 in (2.9, 5.7, 8.5):
        ax.annotate(
            "",
            xy=(x0 + 0.2, 5.2),
            xytext=(x0 - 0.15, 5.2),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
        )

    foot = FancyBboxPatch(
        (0.35, 0.45), 11.3, 2.6,
        boxstyle="round,pad=0.12,rounding_size=0.2",
        facecolor=PEACH,
        edgecolor=WAVE,
        linewidth=1.6,
    )
    ax.add_patch(foot)
    ax.text(
        6.0,
        2.35,
        "收官口诀（可贴显示器边）",
        ha="center",
        color=WAVE,
        fontsize=12,
        fontweight="bold",
    )
    ax.text(
        6.0,
        1.25,
        "右手 · 主动 · ZYX · (w,x,y,z)\n"
        "存姿态用四元数 / 矩阵；给人看、口头说用欧拉；过 ±90°、做插值别硬拧三个角。",
        ha="center",
        color=INK,
        fontsize=11,
        va="center",
    )
    ax.set_title("四条主线 · 本篇落在④的终点", fontsize=13, color=INK, pad=10)
    save_fig(fig, "ch11_roadmap.png")


def fig_near_lock():
    """图 11-3：逼近死锁——欧拉拧不动，四元数 / 轴角仍清楚。"""
    cases = [
        (30.0, 20.0, 10.0, "健康：pitch=20°"),
        (30.0, 70.0, 10.0, "有点挤：pitch=70°"),
        (30.0, 89.0, 10.0, "逼近死锁：pitch=89°"),
    ]
    fig = plt.figure(figsize=(11.4, 4.8))
    for i, (yaw, pitch, roll, title) in enumerate(cases):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=22, azim=-50, lim=1.3)
        R = euler_zyx_matrix(yaw, pitch, roll)
        q = matrix_to_quat(R)
        axv, ang = quat_to_axis_angle(q)
        align = axis_alignment(yaw, pitch)
        yaw_ax, pitch_ax, roll_ax = gimbal_axes(yaw, pitch)

        # 淡环 + 飞机
        for nrm, rad, col, a in (
            (yaw_ax, 1.05, INK, 0.35),
            (pitch_ax, 0.82, TEAL, 0.5),
            (roll_ax, 0.58, WAVE, 0.7),
        ):
            nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
            helper = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u = np.cross(nrm, helper)
            u = u / (np.linalg.norm(u) + 1e-12)
            v = np.cross(nrm, u)
            t = np.linspace(0, 2 * np.pi, 64)
            pts = rad * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=1.4, alpha=a)

        draw_plane_body(ax, R, scale=0.55)
        status = "锁" if align > 0.95 else ("挤" if align > 0.5 else "好")
        ax.set_title(
            f"{title}\n|yaw·roll|≈{align:.2f}（{status}）\nθ≈{ang:.0f}°  q.w≈{q[0]:.2f}",
            fontsize=10,
            color=INK,
        )

    fig.suptitle(
        "逼近 ±90° 俯仰：欧拉两轴粘住；轴角 / 四元数仍是一根轴 + 一个角 / 四个数",
        fontsize=12,
        color=MUTED,
        y=0.02,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig(fig, "ch11_near_lock.png")


def fig_sync_panel():
    """图 11-4：三种写法同步面板示意（脚本侧对照）。"""
    yaw, pitch, roll = 55.0, -35.0, 25.0
    R, q, axv, ang, y2, p2, r2 = pose_from_source(
        "euler", yaw, pitch, roll, (0, 0, 1), 0, (1, 0, 0, 0)
    )
    # 从四元数反推应回到同一 R
    R_from_q = quat_to_matrix(q)
    R_from_aa = quat_to_matrix(axis_angle_to_quat(axv, ang))
    err_q = float(np.linalg.norm(R - R_from_q))
    err_aa = float(np.linalg.norm(R - R_from_aa))

    fig = plt.figure(figsize=(10.8, 5.0))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax3, elev=20, azim=-65, lim=1.25)
    draw_world_axes(ax3)
    draw_plane_body(ax3, R, scale=0.72)
    # 画轴角轴
    tip = axv * 1.15
    ax3.quiver(0, 0, 0, *tip, color=TEAL, arrow_length_ratio=0.12, lw=2.0, normalize=False)
    ax3.text(*(tip * 1.08), " 轴", color=TEAL, fontsize=11)
    ax3.set_title(f"机体 + 轴角轴  θ={ang:.1f}°", fontsize=12)

    axp = fig.add_subplot(1, 2, 2)
    axp.set_xlim(0, 10)
    axp.set_ylim(0, 10)
    axp.axis("off")
    rows = [
        ("欧拉 → 矩阵 → 四元数", f"yaw/pitch/roll = {y2:.1f}° / {p2:.1f}° / {r2:.1f}°"),
        ("四元数 → 矩阵", f"‖R − R(q)‖ ≈ {err_q:.2e}"),
        ("轴角 → 四元数 → 矩阵", f"‖R − R(轴,θ)‖ ≈ {err_aa:.2e}"),
        ("单位约束", f"‖q‖ = {np.linalg.norm(q):.6f}"),
        ("死锁指标", f"|yaw·roll| ≈ {axis_alignment(y2, p2):.3f}"),
    ]
    y = 8.6
    axp.text(5, 9.4, "同步自检（应接近 0 误差）", ha="center", color=INK, fontsize=13, fontweight="bold")
    for title, body in rows:
        axp.add_patch(
            Rectangle((0.5, y - 0.15), 9.0, 1.35, facecolor="#fffdf8", edgecolor=GRID, lw=1.4)
        )
        axp.text(0.8, y + 0.85, title, color=TEAL, fontsize=11, fontweight="bold")
        axp.text(0.8, y + 0.25, body, color=INK, fontsize=11)
        y -= 1.55
    save_fig(fig, "ch11_sync_panel.png")


def fig_my_playground():
    """图 11-5：改这里——按 MY_SOURCE 生成姿态。"""
    R, q, axv, ang, y2, p2, r2 = pose_from_source(
        MY_SOURCE,
        MY_YAW_DEG,
        MY_PITCH_DEG,
        MY_ROLL_DEG,
        MY_AXIS,
        MY_ANGLE_DEG,
        MY_QUAT,
    )
    align = axis_alignment(y2, p2)

    fig = plt.figure(figsize=(10.6, 4.8))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax3, elev=24, azim=-55, lim=1.3)
    draw_world_axes(ax3)
    draw_plane_body(ax3, R, scale=0.72)
    tip = axv * 1.1
    ax3.quiver(0, 0, 0, *tip, color=TEAL, arrow_length_ratio=0.12, lw=1.8, alpha=0.85, normalize=False)
    ax3.set_title(f"改这里 · 源={MY_SOURCE}", fontsize=12)

    axp = fig.add_subplot(1, 2, 2)
    axp.set_xlim(0, 10)
    axp.set_ylim(0, 10)
    axp.axis("off")
    body = (
        f"源：{MY_SOURCE}\n\n"
        f"欧拉 ZYX\n  yaw={y2:.2f}°  pitch={p2:.2f}°  roll={r2:.2f}°\n\n"
        f"轴角\n  轴={fmt_axis(axv)}\n  θ={ang:.2f}°\n\n"
        f"四元数\n  q={fmt_q(q)}\n\n"
        f"|yaw·roll|≈{align:.3f}"
    )
    axp.text(0.4, 9.4, "三种写法读数", color=WAVE, fontsize=13, fontweight="bold")
    axp.text(0.4, 0.6, body, color=INK, fontsize=11, va="bottom")
    save_fig(fig, "ch11_my_playground.png")


def self_check():
    # 单位元
    R0 = euler_zyx_matrix(0, 0, 0)
    assert np.allclose(R0, np.eye(3), atol=1e-12)
    q0 = euler_to_quat(0, 0, 0)
    assert np.allclose(q0, [1, 0, 0, 0], atol=1e-12)

    # 只 yaw 90°：+x → +y
    R = euler_zyx_matrix(90, 0, 0)
    assert np.allclose(R @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-10)

    # 只 pitch 90°：+x → -z？（绕 +y：拇指 +y，x 旋向 -z）
    R = euler_zyx_matrix(0, 90, 0)
    assert np.allclose(R @ np.array([1.0, 0, 0]), [0, 0, -1], atol=1e-10)

    # 欧拉 ↔ 四元数 ↔ 轴角 往返（远离死锁）
    yaw, pitch, roll = 37.0, -22.0, 48.0
    R = euler_zyx_matrix(yaw, pitch, roll)
    q = matrix_to_quat(R)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-10
    assert np.allclose(quat_to_matrix(q), R, atol=1e-10)
    ax, ang = quat_to_axis_angle(q)
    assert np.allclose(quat_to_matrix(axis_angle_to_quat(ax, ang)), R, atol=1e-10)
    y2, p2, r2 = matrix_to_euler_zyx(R)
    assert np.allclose(euler_zyx_matrix(y2, p2, r2), R, atol=1e-10)

    # q 与 -q 同矩阵
    assert np.allclose(quat_to_matrix(q), quat_to_matrix(-q), atol=1e-12)

    # 死锁：pitch=90 → |yaw·roll|≈1
    assert axis_alignment(12.0, 90.0) > 0.999
    assert axis_alignment(12.0, 0.0) < 0.05

    # 改这里源能跑通
    pose_from_source(
        MY_SOURCE,
        MY_YAW_DEG,
        MY_PITCH_DEG,
        MY_ROLL_DEG,
        MY_AXIS,
        MY_ANGLE_DEG,
        MY_QUAT,
    )

    print("自检通过")


def main():
    use_style()
    fig_three_codes()
    fig_roadmap()
    fig_near_lock()
    fig_sync_panel()
    fig_my_playground()
    self_check()


if __name__ == "__main__":
    main()
