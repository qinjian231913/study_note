"""第 4 篇：欧拉角——三个角，顺序要命。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch04_euler_angles.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch04_my_euler.png；课文对照图按固定参数重画。

约定（与专题锁定一致）：
- 右手系；主动旋转（转物体）。
- 默认欧拉顺序 ZYX：先 yaw 绕 Z，再 pitch 绕 Y，再 roll 绕 X（内旋解读）。
- 合成矩阵 R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch04_my_euler.png。课文对照图不看这几个数。
# 角度单位：度。默认顺序 ZYX（内旋：先 yaw，再 pitch，再 roll）。
MY_YAW_DEG = 40.0  # 偏航：绕 Z
MY_PITCH_DEG = 25.0  # 俯仰：绕 Y
MY_ROLL_DEG = 15.0  # 滚转：绕 X
MY_ORDER = "ZYX"  # 可选 "ZYX"（默认）或 "XYZ"（对照：换序结果不同）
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


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_matrix(yaw_deg, pitch_deg, roll_deg, order="ZYX"):
    """主动旋转合成矩阵。角度为度。

    ZYX（默认，内旋）：先 yaw(Z)，再 pitch(Y)，再 roll(X)
        → R = Rz @ Ry @ Rx
    XYZ（对照）：先 roll(X)，再 pitch(Y)，再 yaw(Z)
        → R = Rx @ Ry @ Rz
    注意：同三个数、不同顺序，R 一般不相等。
    """
    y = np.deg2rad(yaw_deg)
    p = np.deg2rad(pitch_deg)
    r = np.deg2rad(roll_deg)
    Rx, Ry, Rz = rot_x(r), rot_y(p), rot_z(y)
    order = order.upper().strip()
    if order == "ZYX":
        return Rz @ Ry @ Rx
    if order == "XYZ":
        return Rx @ Ry @ Rz
    raise ValueError(f"本课只演示 ZYX / XYZ，收到: {order}")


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


def draw_world_axes(ax, length=1.15, lw=1.6, alpha=0.55):
    """固定世界系：淡一点，强调「钉在墙上」。"""
    for vec, color, name in (
        (np.array([length, 0, 0]), WAVE, "X"),
        (np.array([0, length, 0]), TEAL, "Y"),
        (np.array([0, 0, length]), INK, "Z"),
    ):
        ax.quiver(
            0, 0, 0, *vec,
            color=color, arrow_length_ratio=0.1, linewidth=lw, alpha=alpha,
        )
        ax.text(*(vec * 1.08), f" {name}", color=color, fontsize=10, alpha=0.8)


def draw_body_frame(ax, R, length=0.95, lw=2.4, labels=True):
    """物体坐标系：三根轴被 R 转到当前朝向。"""
    colors = (WAVE, TEAL, INK)
    names = ("x′", "y′", "z′")
    for i, (color, name) in enumerate(zip(colors, names)):
        tip = R @ (np.eye(3)[i] * length)
        ax.quiver(
            0, 0, 0, *tip,
            color=color, arrow_length_ratio=0.12, linewidth=lw,
        )
        if labels:
            ax.text(*(tip * 1.1), f" {name}", color=color, fontsize=11, fontweight="bold")


def plane_mesh(R, size=0.55, thick=0.06):
    """小「机身」薄片：本地 xy 平面上的矩形，经 R 转到世界。"""
    hx, hy = size, size * 0.35
    corners_local = np.array(
        [
            [hx, hy, 0],
            [-hx, hy, 0],
            [-hx, -hy, 0],
            [hx, -hy, 0],
        ],
        dtype=float,
    )
    # 机头尖一点
    nose = np.array([[hx + 0.28, 0, 0]], dtype=float)
    verts = np.vstack([corners_local, nose])
    world = (R @ verts.T).T
    # 多边形：机身矩形 + 机头三角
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


def fig_yaw_pitch_roll():
    """图 4-1：yaw / pitch / roll 各管什么。"""
    fig = plt.figure(figsize=(11.2, 4.0))
    specs = (
        ("yaw 偏航", "绕 Z（上下轴）", euler_matrix(55, 0, 0), "摇头：水平面里改朝向"),
        ("pitch 俯仰", "绕 Y（左右轴）", euler_matrix(0, 40, 0), "点头：抬头 / 低头"),
        ("roll 滚转", "绕 X（前后轴）", euler_matrix(0, 0, 50), "侧倾：机身往一边倒"),
    )
    for i, (title, axis_txt, R, tip) in enumerate(specs):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=20, azim=-55, lim=1.25)
        draw_world_axes(ax, length=1.05, lw=1.3, alpha=0.35)
        # 未转参考（淡灰）
        R0 = np.eye(3)
        body0, _ = plane_mesh(R0, size=0.5)
        ax.add_collection3d(
            Poly3DCollection([body0], facecolors="#e6dccb", edgecolors=MUTED, alpha=0.25, linewidths=0.8)
        )
        add_craft(ax, R, alpha=0.7)
        draw_body_frame(ax, R, length=0.85, lw=2.0)
        ax.set_title(f"{title}\n{axis_txt}", fontsize=12)
        ax.text2D(0.02, 0.02, tip, transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.suptitle(
        "三个角各管一种「拧法」（灰片=未转，彩片=只拧这一种）",
        color=INK,
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch04_yaw_pitch_roll.png")


def fig_zyx_steps():
    """图 4-2：ZYX 内旋三步——先 yaw，再 pitch，再 roll。"""
    yaw, pitch, roll = 45.0, 30.0, 25.0
    stages = (
        ("① 先 yaw", "绕物体当前 Z 转偏航", euler_matrix(yaw, 0, 0)),
        ("② 再 pitch", "绕更新后的 Y 转俯仰", euler_matrix(yaw, pitch, 0)),
        ("③ 再 roll", "绕更新后的 X 转滚转", euler_matrix(yaw, pitch, roll)),
    )
    fig = plt.figure(figsize=(11.2, 4.1))
    for i, (title, sub, R) in enumerate(stages):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=22, azim=-62, lim=1.3)
        draw_world_axes(ax, length=1.1, lw=1.2, alpha=0.3)
        add_craft(ax, R, alpha=0.65)
        draw_body_frame(ax, R, length=0.9, lw=2.2)
        ax.set_title(f"{title}\n{sub}", fontsize=11)
    fig.suptitle(
        f"默认 ZYX 内旋：yaw={yaw:.0f}° → pitch={pitch:.0f}° → roll={roll:.0f}°"
        f"（R = Rz Ry Rx）",
        color=INK,
        fontsize=12,
        y=1.03,
    )
    fig.tight_layout()
    save_fig(fig, "ch04_zyx_steps.png")


def fig_order_matter():
    """图 4-3：同三个角，ZYX vs XYZ，姿态不同。"""
    yaw, pitch, roll = 50.0, 35.0, 20.0
    R_zyx = euler_matrix(yaw, pitch, roll, "ZYX")
    R_xyz = euler_matrix(yaw, pitch, roll, "XYZ")
    # 同一根「机头」向量，看终点差多少
    nose = np.array([1.0, 0.0, 0.0])
    n_zyx = R_zyx @ nose
    n_xyz = R_xyz @ nose

    fig = plt.figure(figsize=(10.4, 4.6))
    for i, (name, R, tip_color) in enumerate(
        (("ZYX（默认）", R_zyx, WAVE), ("XYZ（换序对照）", R_xyz, TEAL))
    ):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        setup_3d(ax, elev=18, azim=-50, lim=1.3)
        draw_world_axes(ax, length=1.1, lw=1.2, alpha=0.3)
        add_craft(ax, R, alpha=0.6)
        draw_body_frame(ax, R, length=0.95, lw=2.2)
        tip = R @ nose * 1.05
        ax.quiver(0, 0, 0, *tip, color=tip_color, arrow_length_ratio=0.1, lw=2.5)
        ax.set_title(name, fontsize=13)

    # 差值标注
    diff = np.linalg.norm(n_zyx - n_xyz)
    fig.suptitle(
        f"同样 yaw={yaw:.0f}°、pitch={pitch:.0f}°、roll={roll:.0f}°，"
        f"换顺序 → 机头终点相差 {diff:.2f}（不是同一姿态）",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch04_order_matter.png")


def fig_intrinsic_extrinsic():
    """图 4-4：内旋 / 外旋白话对照（二维示意 + 一句等价）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # 左：内旋——轴跟着物体走
    ax = axes[0]
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.2, 1.4)
    ax.set_aspect("equal")
    ax.set_facecolor("#fffdf8")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    # 物体矩形旋转示意
    ang = np.deg2rad(35)
    c, s = np.cos(ang), np.sin(ang)
    rect = np.array([[0.7, 0.25], [-0.5, 0.25], [-0.5, -0.25], [0.7, -0.25], [0.7, 0.25]])
    rot = np.array([[c, -s], [s, c]])
    rect_r = rect @ rot.T
    ax.plot(rect[:, 0], rect[:, 1], color="#e6dccb", lw=1.5, ls="--")
    ax.plot(rect_r[:, 0], rect_r[:, 1], color=WAVE, lw=2.4)
    # 物体轴
    ax.annotate(
        "",
        xy=(0.95 * c, 0.95 * s),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=2),
    )
    ax.annotate(
        "",
        xy=(-0.95 * s, 0.95 * c),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=2),
    )
    ax.text(1.0 * c, 1.0 * s, "物体 x′", color=WAVE, fontsize=11)
    ax.text(-1.05 * s, 1.05 * c, "物体 y′", color=TEAL, fontsize=11)
    ax.set_title("内旋：轴跟着物体走", fontsize=13)
    ax.text(
        0.5,
        -0.08,
        "先绕「自己此刻的 Z」，再绕「转完后的 Y」……\n轴每转一步都更新。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=MUTED,
        fontsize=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#d8cfc0")

    # 右：外旋——轴钉在世界
    ax = axes[1]
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.2, 1.4)
    ax.set_aspect("equal")
    ax.set_facecolor("#fffdf8")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.annotate("", xy=(1.15, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=WAVE, lw=2.2))
    ax.annotate("", xy=(0, 1.15), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.2))
    ax.text(1.18, 0.06, "世界 X（钉死）", color=WAVE, fontsize=11)
    ax.text(0.06, 1.18, "世界 Y（钉死）", color=TEAL, fontsize=11)
    ax.plot(rect_r[:, 0], rect_r[:, 1], color=INK, lw=2.2)
    ax.set_title("外旋：轴钉在世界上", fontsize=13)
    ax.text(
        0.5,
        -0.08,
        "每次都绕同一套固定轴拧。\n要得到和内旋 ZYX 相同的姿态，\n固定轴上的先后顺序会反过来。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=MUTED,
        fontsize=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#d8cfc0")

    fig.suptitle(
        "内旋 / 外旋：轴动不动，是读法；同一姿态可用两种说法描述",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch04_intrinsic_extrinsic.png")


def fig_my_euler():
    """只跟随「改这里」。"""
    R = euler_matrix(MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG, MY_ORDER)
    nose = R @ np.array([1.0, 0.0, 0.0])

    fig = plt.figure(figsize=(6.6, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=22, azim=-58, lim=1.35)
    draw_world_axes(ax, length=1.15, lw=1.4, alpha=0.35)
    # 未转参考
    body0, _ = plane_mesh(np.eye(3), size=0.5)
    ax.add_collection3d(
        Poly3DCollection([body0], facecolors="#e6dccb", edgecolors=MUTED, alpha=0.2, linewidths=0.8)
    )
    add_craft(ax, R, alpha=0.7)
    draw_body_frame(ax, R, length=1.0, lw=2.4)
    ax.quiver(0, 0, 0, *nose, color=WAVE, arrow_length_ratio=0.1, lw=2.2, alpha=0.85)

    order = MY_ORDER.upper().strip()
    ax.set_title(
        f"改这里 · 顺序 {order}\n"
        f"yaw={MY_YAW_DEG:g}°  pitch={MY_PITCH_DEG:g}°  roll={MY_ROLL_DEG:g}°\n"
        f"机头 → ({nose[0]:.3f}, {nose[1]:.3f}, {nose[2]:.3f})",
        fontsize=11,
    )
    ax.text2D(
        0.02,
        0.02,
        "灰片=未转；彩片=按「改这里」转完。ZYX：R=Rz Ry Rx。",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    save_fig(fig, "ch04_my_euler.png")


def self_check():
    """锁住本篇关键约定与数值例子。"""
    # 单位阵
    R0 = euler_matrix(0, 0, 0, "ZYX")
    assert np.allclose(R0, np.eye(3), atol=1e-12)

    # 只 yaw 90°：机头 +x → +y（绕 Z）
    R = euler_matrix(90, 0, 0, "ZYX")
    assert np.allclose(R @ np.array([1.0, 0, 0]), (0.0, 1.0, 0.0), atol=1e-10)

    # 只 pitch 90°：机头 +x → −z？（绕 Y：拇指 +y，x 转向 −z？）
    # Ry(90): (1,0,0) → (0,0,-1)  because [[0,0,1],[0,1,0],[-1,0,0]] @ (1,0,0) = (0,0,-1)
    R = euler_matrix(0, 90, 0, "ZYX")
    assert np.allclose(R @ np.array([1.0, 0, 0]), (0.0, 0.0, -1.0), atol=1e-10)

    # 只 roll 90°：+y → +z
    R = euler_matrix(0, 0, 90, "ZYX")
    assert np.allclose(R @ np.array([0.0, 1.0, 0]), (0.0, 0.0, 1.0), atol=1e-10)

    # ZYX 合成 = Rz Ry Rx
    y, p, r = 33.0, -21.0, 17.0
    R = euler_matrix(y, p, r, "ZYX")
    R_ref = rot_z(np.deg2rad(y)) @ rot_y(np.deg2rad(p)) @ rot_x(np.deg2rad(r))
    assert np.allclose(R, R_ref, atol=1e-12)

    # 换序结果不同（一般情形）
    R_zyx = euler_matrix(40, 25, 15, "ZYX")
    R_xyz = euler_matrix(40, 25, 15, "XYZ")
    assert not np.allclose(R_zyx, R_xyz, atol=1e-8)

    # 正交 + det = +1
    for order in ("ZYX", "XYZ"):
        Rm = euler_matrix(12, -34, 56, order)
        assert np.allclose(Rm.T @ Rm, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(Rm) - 1.0) < 1e-10

    # 内旋 ZYX 与「固定轴外旋 XYZ（先 roll 再 pitch 再 yaw）」同矩阵
    # 外旋固定轴：先 Rx(roll)，再 Ry(pitch)，再 Rz(yaw) → R = Rz Ry Rx —— 与内旋 ZYX 相同
    R_intr = euler_matrix(40, 25, 15, "ZYX")
    R_extr_xyz = rot_z(np.deg2rad(40)) @ rot_y(np.deg2rad(25)) @ rot_x(np.deg2rad(15))
    assert np.allclose(R_intr, R_extr_xyz, atol=1e-12)

    assert MY_ORDER.upper().strip() in ("ZYX", "XYZ")
    _ = euler_matrix(MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG, MY_ORDER)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_yaw_pitch_roll()
    fig_zyx_steps()
    fig_order_matter()
    fig_intrinsic_extrinsic()
    fig_my_euler()
    self_check()


if __name__ == "__main__":
    main()
