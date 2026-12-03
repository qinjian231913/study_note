"""第 9 篇：互转——欧拉 ↔ 四元数 ↔ 矩阵。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch09_conversions.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch09_my_convert.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 右手系；主动旋转。
- 欧拉默认 ZYX：先 yaw(Z)，再 pitch(Y)，再 roll(X)；R = Rz Ry Rx。
- 四元数分量 (w, x, y, z)，标量在前；单位四元数。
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch09_my_convert.png。课文对照图不看这几个数。
# 角度单位：度。顺序固定 ZYX（先 yaw，再 pitch，再 roll）。
MY_YAW_DEG = 40.0
MY_PITCH_DEG = 25.0
MY_ROLL_DEG = 15.0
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


def euler_to_matrix(yaw_deg, pitch_deg, roll_deg):
    """ZYX 主动：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。角度为度。"""
    y = np.deg2rad(yaw_deg)
    p = np.deg2rad(pitch_deg)
    r = np.deg2rad(roll_deg)
    return rot_z(y) @ rot_y(p) @ rot_x(r)


# ---------- 四元数 ----------


def q_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-15:
        raise ValueError("零四元数无法归一")
    return q / n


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


def q_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)


def axis_angle_to_quat(axis, angle_deg):
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        raise ValueError("旋转轴不能为零向量")
    axis = axis / n
    half = np.deg2rad(angle_deg) * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), *(axis * s)], dtype=float)


def euler_to_quat(yaw_deg, pitch_deg, roll_deg):
    """ZYX：q = qz(yaw) ⊗ qy(pitch) ⊗ qx(roll)。返回单位 (w,x,y,z)。"""
    hy = np.deg2rad(yaw_deg) * 0.5
    hp = np.deg2rad(pitch_deg) * 0.5
    hr = np.deg2rad(roll_deg) * 0.5
    cy, sy = np.cos(hy), np.sin(hy)
    cp, sp = np.cos(hp), np.sin(hp)
    cr, sr = np.cos(hr), np.sin(hr)
    # 闭式（与三轴半角四元数相乘一致）
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return q_normalize(np.array([w, x, y, z], dtype=float))


def quat_to_matrix(q):
    """单位四元数 → 3×3 主动旋转矩阵。"""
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
    """正交旋转矩阵 → 单位四元数 (w,x,y,z)。用稳健的 Shepperd 分支。"""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = q_normalize(np.array([w, x, y, z], dtype=float))
    # 约定：优先 w ≥ 0，减少与「正半角」配方对不上的符号跳
    if q[0] < 0:
        q = -q
    return q


def matrix_to_euler(R, singular_eps=1e-6):
    """从 R = Rz Ry Rx 提取 (yaw, pitch, roll)，单位度。

    pitch = asin(-R[2,0])。当 |cos(pitch)| 极小时进入奇异：
    只保留 yaw+roll 之和/差，本实现把 roll 置 0，把剩余角塞进 yaw。
    返回 (yaw, pitch, roll, is_singular)。
    """
    R = np.asarray(R, dtype=float)
    sp = -R[2, 0]
    sp = float(np.clip(sp, -1.0, 1.0))
    pitch = np.arcsin(sp)
    cp = np.cos(pitch)
    if abs(cp) > singular_eps:
        yaw = np.arctan2(R[1, 0], R[0, 0])
        roll = np.arctan2(R[2, 1], R[2, 2])
        return np.rad2deg(yaw), np.rad2deg(pitch), np.rad2deg(roll), False
    # 奇异：pitch ≈ ±90°。此时 yaw 与 roll 缠在一起。
    # 取 roll = 0，yaw = atan2(-R[0,1], R[1,1])（符号随 pitch 一侧）。
    roll = 0.0
    yaw = np.arctan2(-R[0, 1], R[1, 1])
    return np.rad2deg(yaw), np.rad2deg(pitch), np.rad2deg(roll), True


def quat_to_euler(q):
    """单位四元数 → ZYX 欧拉角（度）。经矩阵路径。"""
    return matrix_to_euler(quat_to_matrix(q))


def quat_rotate(q, v):
    q = q_normalize(q)
    v = np.asarray(v, dtype=float).reshape(3)
    vq = np.array([0.0, v[0], v[1], v[2]])
    out = q_mul(q_mul(q, vq), q_conj(q))
    return out[1:]


# ---------- 画图辅助 ----------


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
    ax.grid(True, alpha=0.3)


def draw_world_axes(ax, length=1.1, lw=1.4, alpha=0.4):
    for vec, color, name in (
        (np.array([length, 0, 0]), WAVE, "X"),
        (np.array([0, length, 0]), TEAL, "Y"),
        (np.array([0, 0, length]), INK, "Z"),
    ):
        ax.quiver(
            0, 0, 0, *vec,
            color=color, arrow_length_ratio=0.1, linewidth=lw, alpha=alpha,
        )
        ax.text(*(vec * 1.08), f" {name}", color=color, fontsize=10, alpha=0.75)


def plane_mesh(R, size=0.55):
    hx, hy = size, size * 0.35
    corners = np.array(
        [[hx, hy, 0], [-hx, hy, 0], [-hx, -hy, 0], [hx, -hy, 0]],
        dtype=float,
    )
    nose = np.array([[hx + 0.28, 0, 0]], dtype=float)
    verts = np.vstack([corners, nose])
    world = (R @ verts.T).T
    body = [world[0], world[1], world[2], world[3]]
    nose_poly = [world[0], world[3], world[4]]
    return body, nose_poly


def add_craft(ax, R, alpha=0.55):
    body, nose = plane_mesh(R)
    for poly, fc in ((body, TEAL), (nose, WAVE)):
        coll = Poly3DCollection(
            [poly], facecolors=fc, edgecolors=INK, linewidths=1.0, alpha=alpha
        )
        ax.add_collection3d(coll)


def fmt_q(q, digits=3):
    return "(" + ", ".join(f"{float(c):.{digits}f}" for c in q) + ")"


def fmt_ang(y, p, r):
    return f"yaw={y:.1f}°  pitch={p:.1f}°  roll={r:.1f}°"


# ---------- 课文图 ----------


def fig_triangle():
    """图 9-1：三种表示互转三角。"""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    nodes = {
        "E": (5.0, 5.1, "欧拉角\n(yaw, pitch, roll)\nZYX", "#f3e2d8"),
        "Q": (1.8, 1.4, "单位四元数\nq=(w,x,y,z)\n4 个数", "#dceeea"),
        "R": (8.2, 1.4, "旋转矩阵\n3×3\n9 个数", "#efe8dc"),
    }
    for key, (x, y, text, fc) in nodes.items():
        box = FancyBboxPatch(
            (x - 1.35, y - 0.85),
            2.7,
            1.7,
            boxstyle="round,pad=0.08,rounding_size=0.2",
            linewidth=1.6,
            edgecolor=INK,
            facecolor=fc,
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=11, color=INK)

    # 三条粗双向线
    pairs = [
        ((3.7, 4.35), (2.7, 2.45), WAVE, "欧拉 <-> q"),
        ((6.3, 4.35), (7.3, 2.45), TEAL, "欧拉 <-> R"),
        ((3.3, 1.15), (6.7, 1.15), INK, "q <-> R"),
    ]
    for (a, b, color, lab) in pairs:
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(arrowstyle="<->", color=color, lw=2.2, mutation_scale=14),
        )
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax.text(mx, my + 0.22, lab, ha="center", va="bottom", fontsize=10, color=color, fontweight="bold")

    ax.text(
        5.0,
        0.35,
        "同一姿态 · 三种文件格式；换算要钉死顺序与分量约定",
        ha="center",
        color=MUTED,
        fontsize=11,
    )
    fig.suptitle("互转三角：欧拉角 · 四元数 · 旋转矩阵", color=INK, fontsize=14, y=0.98)
    fig.tight_layout()
    save_fig(fig, "ch09_triangle.png")


def fig_recipes():
    """图 9-2：常用换算配方一览。"""
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def cell(x, y, w, h, text, fc, fs=10.5, bold=False, color=INK):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="square,pad=0",
            linewidth=1.1,
            edgecolor=INK,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal",
        )

    headers = ["方向", "口诀 / 关键式", "注意"]
    widths = [2.4, 5.8, 3.0]
    rows = [
        ("欧拉 → q", "q = qz(yaw) * qy(pitch) * qx(roll)\n半角：w=cr cp cy + ...", "ZYX；度→弧度再半角"),
        ("q → 矩阵", "Rij 用 w,x,y,z 的二次式\n与三明治 q v q逆 同几何", "先单位化 |q|=1"),
        ("矩阵 → q", "Shepperd：看 trace / 对角\n再开方取四个分量", "选 w≥0 减符号跳"),
        ("矩阵 → 欧拉", "pitch=asin(-R20)\nyaw/roll 用 atan2", "pitch≈±90° 奇异"),
        ("欧拉 → 矩阵", "R = Rz Ry Rx", "与第 4 篇一致"),
    ]
    x0 = 0.4
    y = 7.0
    for lab, w in zip(headers, widths):
        cell(x0, y, w, 0.7, lab, "#f3e2d8", 12, True)
        x0 += w
    y = 6.15
    for i, (a, b, c) in enumerate(rows):
        fc = PAPER if i % 2 == 0 else "#fff8ef"
        x0 = 0.4
        for text, w in zip((a, b, c), widths):
            cell(x0, y - 0.95, w, 1.05, text, fc, 10)
            x0 += w
        y -= 1.12

    ax.text(
        6.0,
        0.35,
        "本专题：主动 · 右手 · ZYX · (w,x,y,z)。对接别的库时先对「单位姿态表」。",
        ha="center",
        color=MUTED,
        fontsize=11,
    )
    fig.suptitle("常用换算配方（教学默认）", color=INK, fontsize=14, y=0.98)
    fig.tight_layout()
    save_fig(fig, "ch09_recipes.png")


def fig_roundtrip():
    """图 9-3：同姿态三条路，机头应重合。"""
    yaw, pitch, roll = 35.0, 20.0, 12.0
    R_e = euler_to_matrix(yaw, pitch, roll)
    q = euler_to_quat(yaw, pitch, roll)
    R_q = quat_to_matrix(q)
    q2 = matrix_to_quat(R_e)
    R_back = quat_to_matrix(q2)
    nose = np.array([1.0, 0.0, 0.0])
    n1, n2, n3 = R_e @ nose, R_q @ nose, R_back @ nose

    fig = plt.figure(figsize=(11.0, 4.2))
    titles = (
        f"① 欧拉→R\n{fmt_ang(yaw, pitch, roll)}",
        f"② 欧拉→q→R\nq={fmt_q(q)}",
        f"③ R→q→R\nq'={fmt_q(q2)}",
    )
    mats = (R_e, R_q, R_back)
    for i, (title, R) in enumerate(zip(titles, mats)):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=20, azim=-55, lim=1.25)
        draw_world_axes(ax, length=1.0, alpha=0.3)
        add_craft(ax, R, alpha=0.7)
        tip = R @ nose * 1.05
        ax.quiver(0, 0, 0, *tip, color=WAVE, arrow_length_ratio=0.12, linewidth=2.2)
        ax.set_title(title, fontsize=10)
    err12 = np.linalg.norm(n1 - n2)
    err13 = np.linalg.norm(n1 - n3)
    fig.suptitle(
        f"同一姿态三条路：机头终点应重合  |n1−n2|≈{err12:.1e}  |n1−n3|≈{err13:.1e}",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch09_roundtrip.png")


def fig_singularity():
    """图 9-4：俯仰 ±90° 附近欧拉奇异。"""
    # 非奇异：pitch=30°；近奇异：pitch=89.5°；奇异：pitch=90°
    cases = (
        ("远离奇异\npitch=30°", 20.0, 30.0, 10.0),
        ("逼近奇异\npitch=89°", 20.0, 89.0, 10.0),
        ("奇异点\npitch=90°", 20.0, 90.0, 10.0),
    )
    fig = plt.figure(figsize=(11.2, 4.4))
    for i, (title, yaw, pitch, roll) in enumerate(cases):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=18, azim=-50, lim=1.25)
        draw_world_axes(ax, length=1.0, alpha=0.28)
        R = euler_to_matrix(yaw, pitch, roll)
        add_craft(ax, R, alpha=0.75)
        y2, p2, r2, sing = matrix_to_euler(R)
        # 再合成：奇异时 roll 被置 0，yaw 吃掉耦合
        R2 = euler_to_matrix(y2, p2, r2)
        nose_err = np.linalg.norm(R @ np.array([1.0, 0, 0]) - R2 @ np.array([1.0, 0, 0]))
        note = "奇异：yaw 与 roll 缠在一起" if sing else "反解欧拉稳定"
        color = WAVE if sing or pitch > 80 else TEAL
        ax.set_title(title, fontsize=11, color=color)
        ax.text2D(
            0.02,
            0.02,
            f"反解 {fmt_ang(y2, p2, r2)}\n{note}\n姿态误差≈{nose_err:.1e}",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=8.5,
        )
    fig.suptitle(
        "ZYX 下 pitch→±90°：矩阵/四元数仍好，欧拉反解会「炸」或丢一自由度",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch09_singularity.png")


def fig_memory_ui():
    """图 9-5：工程分工——内存存四元数，UI 看欧拉。"""
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    boxes = [
        (0.5, 2.6, 2.8, 2.0, "传感器 / 积分\n跟踪姿态", "#efe8dc"),
        (3.7, 2.6, 2.8, 2.0, "内存：单位 q\n(w,x,y,z)\n插值、组合都稳", "#dceeea"),
        (6.9, 3.5, 2.6, 1.5, "渲染 / 物理\n需要时 → R", "#efe8dc"),
        (6.9, 1.4, 2.6, 1.5, "调试面板 UI\n显示 yaw/pitch/roll", "#f3e2d8"),
    ]
    for x, y, w, h, text, fc in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.06,rounding_size=0.18",
                linewidth=1.5,
                edgecolor=INK,
                facecolor=fc,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    ax.annotate("", xy=(3.65, 3.6), xytext=(3.35, 3.6),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.2))
    ax.annotate("", xy=(6.85, 4.15), xytext=(6.55, 3.9),
                arrowprops=dict(arrowstyle="->", color=INK, lw=2.0))
    ax.annotate("", xy=(6.85, 2.15), xytext=(6.55, 3.2),
                arrowprops=dict(arrowstyle="->", color=WAVE, lw=2.0))

    ax.text(5.0, 0.55, "人读三个角；机器存四个数。奇异区 UI 角会跳，内部 q 仍连续。",
            ha="center", color=MUTED, fontsize=11)
    ax.text(5.0, 0.15, "下一篇：插值为什么更该在四元数球面上做（SLERP）",
            ha="center", color=TEAL, fontsize=10)
    fig.suptitle("工程习惯：内存存四元数，界面给人看欧拉", color=INK, fontsize=14, y=0.98)
    fig.tight_layout()
    save_fig(fig, "ch09_memory_ui.png")


def fig_my_convert():
    """改这里：自定义欧拉角，画出三种写法。"""
    yaw, pitch, roll = MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG
    q = euler_to_quat(yaw, pitch, roll)
    R = euler_to_matrix(yaw, pitch, roll)
    Rq = quat_to_matrix(q)
    y2, p2, r2, sing = matrix_to_euler(R)
    err = np.linalg.norm(R - Rq)

    fig = plt.figure(figsize=(10.5, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax, elev=22, azim=-58, lim=1.3)
    draw_world_axes(ax, length=1.05, alpha=0.35)
    add_craft(ax, R, alpha=0.75)
    tip = R @ np.array([1.05, 0, 0])
    ax.quiver(0, 0, 0, *tip, color=WAVE, arrow_length_ratio=0.12, linewidth=2.4)
    ax.set_title("姿态（欧拉→R）", fontsize=12)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    lines = [
        (f"改这里：{fmt_ang(yaw, pitch, roll)}", WAVE, False),
        ("顺序：ZYX（主动）", INK, False),
        (f"q = {fmt_q(q, 4)}", INK, True),
        (f"|q| = {np.linalg.norm(q):.6f}", INK, True),
        (f"|R - R(q)|_F ≈ {err:.1e}", INK, True),
        (f"反解欧拉：{fmt_ang(y2, p2, r2)}", INK, False),
        (f"奇异标志：{'是' if sing else '否'}", INK, False),
        ("", INK, False),
        ("R ≈", INK, False),
        (f"  [[{R[0,0]: .3f} {R[0,1]: .3f} {R[0,2]: .3f}]", INK, True),
        (f"   [{R[1,0]: .3f} {R[1,1]: .3f} {R[1,2]: .3f}]", INK, True),
        (f"   [{R[2,0]: .3f} {R[2,1]: .3f} {R[2,2]: .3f}]]", INK, True),
    ]
    y = 0.96
    for i, (line, color, mono) in enumerate(lines):
        ax2.text(
            0.02, y, line,
            fontsize=11, color=color,
            family="monospace" if mono else None,
            transform=ax2.transAxes, va="top",
        )
        y -= 0.072
    fig.suptitle("改这里：欧拉 → 四元数 / 矩阵，再反解对照", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch09_my_convert.png")


def self_check():
    """锁住互转约定与数值。"""
    # 1) 单位姿态
    q0 = euler_to_quat(0, 0, 0)
    assert np.allclose(q0, (1, 0, 0, 0), atol=1e-12)
    assert np.allclose(euler_to_matrix(0, 0, 0), np.eye(3), atol=1e-12)

    # 2) 只 yaw=90°：机头 (1,0,0) → (0,1,0)
    R = euler_to_matrix(90, 0, 0)
    assert np.allclose(R @ np.array([1.0, 0, 0]), (0, 1, 0), atol=1e-10)
    q = euler_to_quat(90, 0, 0)
    assert np.allclose(quat_to_matrix(q), R, atol=1e-10)

    # 3) 欧拉→q→R 与 欧拉→R 一致；R→q→R 闭环
    rng = np.random.default_rng(9)
    for _ in range(12):
        yaw = float(rng.uniform(-160, 160))
        pitch = float(rng.uniform(-70, 70))  # 避开奇异带做闭环
        roll = float(rng.uniform(-160, 160))
        Re = euler_to_matrix(yaw, pitch, roll)
        qe = euler_to_quat(yaw, pitch, roll)
        assert abs(np.linalg.norm(qe) - 1.0) < 1e-10
        assert np.allclose(quat_to_matrix(qe), Re, atol=1e-9)
        qm = matrix_to_quat(Re)
        # q 与 -q 等价
        assert np.allclose(quat_to_matrix(qm), Re, atol=1e-9)
        y2, p2, r2, sing = matrix_to_euler(Re)
        assert not sing
        R2 = euler_to_matrix(y2, p2, r2)
        assert np.allclose(R2, Re, atol=1e-8)

    # 4) 与半角相乘配方一致
    yaw, pitch, roll = 33.0, -17.0, 41.0
    qx = axis_angle_to_quat((1, 0, 0), roll)
    qy = axis_angle_to_quat((0, 1, 0), pitch)
    qz = axis_angle_to_quat((0, 0, 1), yaw)
    q_mul_path = q_mul(q_mul(qz, qy), qx)
    q_closed = euler_to_quat(yaw, pitch, roll)
    # 允许整体符号差
    assert np.allclose(q_mul_path, q_closed, atol=1e-10) or np.allclose(
        q_mul_path, -q_closed, atol=1e-10
    )

    # 5) 奇异：pitch=90°，反解标记奇异；矩阵仍正交
    Rsing = euler_to_matrix(25.0, 90.0, 40.0)
    assert abs(np.linalg.det(Rsing) - 1.0) < 1e-10
    assert np.allclose(Rsing.T @ Rsing, np.eye(3), atol=1e-9)
    _, _, _, is_sing = matrix_to_euler(Rsing)
    assert is_sing

    # 6) 改这里可跑
    qm = euler_to_quat(MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG)
    assert abs(np.linalg.norm(qm) - 1.0) < 1e-10
    _ = quat_to_matrix(qm)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_triangle()
    fig_recipes()
    fig_roundtrip()
    fig_singularity()
    fig_memory_ui()
    fig_my_convert()
    self_check()


if __name__ == "__main__":
    main()
