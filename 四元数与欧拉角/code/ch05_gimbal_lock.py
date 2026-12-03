"""第 5 篇：万向节死锁——俯仰一竖，少了一度。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch05_gimbal_lock.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch05_my_gimbal.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 欧拉角默认 ZYX：先绕 Z（yaw 偏航），再绕 Y（pitch 俯仰），再绕 X（roll 滚转）。
- 主动旋转、右手系。列向量左乘时：p' = Rx Ry Rz p（先应用的在右边）。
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
# 只影响 ch05_my_gimbal.png。课文对照图不看这几个数。
MY_YAW_DEG = 30.0  # 偏航 yaw（绕 Z），度
MY_PITCH_DEG = 75.0  # 俯仰 pitch（绕 Y），度。拖近 ±90° 看死锁
MY_ROLL_DEG = 20.0  # 滚转 roll（绕 X），度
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


def euler_zyx_matrix(yaw_deg, pitch_deg, roll_deg):
    """ZYX 主动：先 yaw(Z)，再 pitch(Y)，再 roll(X)。p' = Rx Ry Rz p。"""
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    roll = np.deg2rad(roll_deg)
    return rot_x(roll) @ rot_y(pitch) @ rot_z(yaw)


def gimbal_axes(yaw_deg, pitch_deg):
    """返回三根「万向节轴」在世界系下的单位方向。

    - yaw 轴：始终是世界 +Z（外环）
    - pitch 轴：绕 Z 转过 yaw 之后的 +Y（中环）
    - roll 轴：再绕该 pitch 轴转过 pitch 之后的 +X（内环）

    pitch → ±90° 时，roll 轴与 yaw 轴重合（或反向），自由度丢掉一条。
    """
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    yaw_axis = np.array([0.0, 0.0, 1.0])
    # 中环：先被外环带着转
    pitch_axis = rot_z(yaw) @ np.array([0.0, 1.0, 0.0])
    # 内环：再被中环带着抬起
    roll_axis = rot_z(yaw) @ rot_y(pitch) @ np.array([1.0, 0.0, 0.0])
    return yaw_axis, pitch_axis, roll_axis


def axis_alignment(yaw_deg, pitch_deg):
    """|yaw·roll|：1 = 完全重合（死锁），0 = 互相垂直（最舒服）。"""
    yaw_axis, _, roll_axis = gimbal_axes(yaw_deg, pitch_deg)
    return float(np.abs(np.dot(yaw_axis, roll_axis)))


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
    """淡淡的世界坐标架，方便对照。"""
    for vec, color in (
        (np.array([length, 0, 0]), WAVE),
        (np.array([0, length, 0]), TEAL),
        (np.array([0, 0, length]), INK),
    ):
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=color, lw=lw, alpha=alpha)


def draw_axis_arrow(ax, direction, color, label, length=1.15, lw=2.6):
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return
    d = d / n * length
    ax.quiver(
        0,
        0,
        0,
        *d,
        color=color,
        arrow_length_ratio=0.12,
        linewidth=lw,
        normalize=False,
    )
    tip = d * 1.1
    ax.text(*tip, f" {label}", color=color, fontsize=11, fontweight="bold")


def draw_ring(ax, normal, radius, color, lw=1.8, n=72, alpha=0.85):
    """画一个垂直于 normal 的圆环（万向节环的简化）。"""
    nrm = np.asarray(normal, dtype=float)
    nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
    # 找两个与 normal 垂直的基
    helper = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(nrm, helper)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(nrm, u)
    t = np.linspace(0, 2 * np.pi, n)
    pts = radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=lw, alpha=alpha)


def draw_plane_body(ax, R, scale=0.55):
    """用三条短轴表示「飞机机身」朝向：机头 / 右翼 / 上。"""
    nose = R @ np.array([scale, 0.0, 0.0])
    right = R @ np.array([0.0, scale * 0.55, 0.0])
    up = R @ np.array([0.0, 0.0, scale * 0.4])
    ax.quiver(0, 0, 0, *nose, color=WAVE, arrow_length_ratio=0.18, lw=2.2, normalize=False)
    ax.quiver(0, 0, 0, *right, color=TEAL, arrow_length_ratio=0.22, lw=1.6, normalize=False)
    ax.quiver(0, 0, 0, *up, color=INK, arrow_length_ratio=0.25, lw=1.6, normalize=False)
    ax.text(*(nose * 1.12), " 机头", color=WAVE, fontsize=10)


def fig_normal():
    """图 5-1：俯仰不大时，三根万向节轴彼此分开。"""
    yaw, pitch, roll = 35.0, 25.0, 15.0
    yaw_ax, pitch_ax, roll_ax = gimbal_axes(yaw, pitch)
    R = euler_zyx_matrix(yaw, pitch, roll)

    fig = plt.figure(figsize=(6.6, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-55, lim=1.4)
    draw_world_axes(ax)

    draw_ring(ax, yaw_ax, 1.05, INK, lw=1.6, alpha=0.55)
    draw_ring(ax, pitch_ax, 0.82, TEAL, lw=1.8, alpha=0.7)
    draw_ring(ax, roll_ax, 0.58, WAVE, lw=2.0, alpha=0.85)

    draw_axis_arrow(ax, yaw_ax, INK, "yaw 轴 (Z)", length=1.2, lw=2.4)
    draw_axis_arrow(ax, pitch_ax, TEAL, "pitch 轴", length=1.05, lw=2.4)
    draw_axis_arrow(ax, roll_ax, WAVE, "roll 轴", length=0.95, lw=2.6)

    draw_plane_body(ax, R, scale=0.5)

    align = axis_alignment(yaw, pitch)
    ax.set_title(
        f"正常：pitch={pitch:.0f}°，三轴分开\n"
        f"|yaw·roll|≈{align:.2f}（越接近 1 越锁死）",
        fontsize=12,
    )
    ax.text2D(
        0.02,
        0.02,
        "ZYX：先偏航(Z) → 再俯仰(Y) → 再滚转(X)",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    save_fig(fig, "ch05_axes_normal.png")


def fig_lock():
    """图 5-2：俯仰 ≈ 90°，yaw 轴与 roll 轴重合。"""
    yaw, pitch, roll = 35.0, 90.0, 15.0
    yaw_ax, pitch_ax, roll_ax = gimbal_axes(yaw, pitch)
    R = euler_zyx_matrix(yaw, pitch, roll)

    fig = plt.figure(figsize=(6.6, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=18, azim=-48, lim=1.4)
    draw_world_axes(ax)

    draw_ring(ax, yaw_ax, 1.05, INK, lw=1.6, alpha=0.45)
    draw_ring(ax, pitch_ax, 0.82, TEAL, lw=1.8, alpha=0.7)
    # 死锁时内环与外环几乎共面/共轴，用虚线强调重合
    draw_ring(ax, roll_ax, 0.62, WAVE, lw=2.4, alpha=0.95)

    draw_axis_arrow(ax, yaw_ax, INK, "yaw 轴", length=1.25, lw=2.8)
    draw_axis_arrow(ax, pitch_ax, TEAL, "pitch 轴", length=1.05, lw=2.2)
    # roll 与 yaw 同向：画短一点并标注「重合」
    draw_axis_arrow(ax, roll_ax, WAVE, "roll≈yaw！", length=0.85, lw=3.0)

    draw_plane_body(ax, R, scale=0.5)

    align = axis_alignment(yaw, pitch)
    ax.set_title(
        f"死锁：pitch={pitch:.0f}°，机头朝天\n"
        f"|yaw·roll|≈{align:.2f}（≈1 → 两轴重合，少了一度）",
        fontsize=12,
        color=WAVE,
    )
    ax.text2D(
        0.02,
        0.02,
        "拧 yaw 和拧 roll，机身转的几乎是同一根轴——少了一个独立旋钮。",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    save_fig(fig, "ch05_axes_lock.png")


def fig_compare():
    """图 5-3：左右对照——俯仰小 vs 俯仰竖。"""
    cases = [
        (20.0, 20.0, "俯仰小：三轴分开"),
        (20.0, 88.0, "俯仰≈90°：两轴重合"),
    ]
    fig = plt.figure(figsize=(10.4, 4.6))
    for i, (yaw, pitch, title) in enumerate(cases):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        setup_3d(ax, elev=22, azim=-60, lim=1.35)
        yaw_ax, pitch_ax, roll_ax = gimbal_axes(yaw, pitch)
        draw_ring(ax, yaw_ax, 1.0, INK, lw=1.4, alpha=0.45)
        draw_ring(ax, pitch_ax, 0.78, TEAL, lw=1.6, alpha=0.65)
        draw_ring(ax, roll_ax, 0.55, WAVE, lw=2.0, alpha=0.9)
        draw_axis_arrow(ax, yaw_ax, INK, "yaw", length=1.15, lw=2.2)
        draw_axis_arrow(ax, pitch_ax, TEAL, "pitch", length=1.0, lw=2.2)
        draw_axis_arrow(ax, roll_ax, WAVE, "roll", length=0.9, lw=2.4)
        R = euler_zyx_matrix(yaw, pitch, 0.0)
        draw_plane_body(ax, R, scale=0.45)
        align = axis_alignment(yaw, pitch)
        ax.set_title(f"{title}\n|yaw·roll|≈{align:.2f}", fontsize=11)
    fig.suptitle(
        "同一偏航，只把俯仰抬高——看 roll 轴如何扑向 yaw 轴",
        color=INK,
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "ch05_compare.png")


def fig_dof_loss():
    """图 5-4：自由度丢失的示意（平面图，好懂）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # 左：三个独立旋钮
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("俯仰不大：3 个独立旋钮", fontsize=12)
    knobs = [
        (2.0, 3.2, INK, "偏航\nyaw"),
        (5.0, 3.2, TEAL, "俯仰\npitch"),
        (8.0, 3.2, WAVE, "滚转\nroll"),
    ]
    for x, y, color, label in knobs:
        circ = plt.Circle((x, y), 0.85, fill=False, ec=color, lw=2.4)
        ax.add_patch(circ)
        ax.plot([x, x + 0.55], [y, y + 0.55], color=color, lw=2.2)
        ax.text(x, y - 1.35, label, ha="center", va="top", color=color, fontsize=11)
    ax.text(5.0, 5.4, "各管一根轴 → 三个自由度", ha="center", color=MUTED, fontsize=10)

    # 右：两个旋钮粘在一起
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("俯仰 ≈ ±90°：少了一个自由度", fontsize=12, color=WAVE)
    # 粘住的 yaw+roll
    circ = plt.Circle((3.2, 3.2), 1.05, fill=False, ec=INK, lw=2.6)
    ax.add_patch(circ)
    circ2 = plt.Circle((3.2, 3.2), 0.72, fill=False, ec=WAVE, lw=2.6, ls="--")
    ax.add_patch(circ2)
    ax.plot([3.2, 3.2 + 0.7], [3.2, 3.2 + 0.45], color=WAVE, lw=2.2)
    ax.text(3.2, 1.55, "yaw ≈ roll\n拧哪个都像同一下", ha="center", color=WAVE, fontsize=10)
    # 还活着的 pitch
    circ3 = plt.Circle((7.5, 3.2), 0.85, fill=False, ec=TEAL, lw=2.4)
    ax.add_patch(circ3)
    ax.plot([7.5, 7.5 + 0.55], [3.2, 3.2 + 0.55], color=TEAL, lw=2.2)
    ax.text(7.5, 1.7, "俯仰\n还独立", ha="center", color=TEAL, fontsize=11)
    ax.text(5.0, 5.4, "两轴重合 → 只剩约 2 个自由度", ha="center", color=MUTED, fontsize=10)

    fig.suptitle("万向节死锁 = 不是机器坏了，是三个角的编码在奇异点「少编了一度」", fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch05_dof_loss.png")


def fig_why_fear():
    """图 5-5：为什么飞行 / 动画怕它。"""
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    boxes = [
        (0.4, 3.2, 3.4, 2.4, WAVE, "飞行 / 无人机", "机头接近竖直\n偏航与滚转抢同一轴\n自动驾驶指令会拧巴"),
        (4.3, 3.2, 3.4, 2.4, TEAL, "三维动画 / 游戏", "镜头猛抬头到顶\n插值欧拉角会抽搐\n角色脖子突然翻面"),
        (8.2, 3.2, 3.4, 2.4, INK, "欧拉角的硬伤", "人话好说、UI 好拧\n但奇异点躲不掉\n工程常改存四元数"),
    ]
    for x, y, w, h, color, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.6,
            edgecolor=color,
            facecolor="#fffdf8",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="top", color=color, fontsize=12, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.15, body, ha="center", va="center", color=MUTED, fontsize=10)

    ax.text(
        6.0,
        1.6,
        "不是「永远不能用欧拉角」，而是：存姿态、做插值、过 ±90° 俯仰时，别只靠三个角硬扛。",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
        wrap=True,
    )
    ax.text(
        6.0,
        0.55,
        "本专题默认 ZYX。其他顺序也会有死锁，只是「危险俯仰」换成别的奇异角。",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    ax.set_title("为什么飞行与动画怕万向节死锁", fontsize=13, pad=8)
    save_fig(fig, "ch05_why_fear.png")


def fig_my_gimbal():
    """只跟随「改这里」。"""
    yaw, pitch, roll = MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG
    yaw_ax, pitch_ax, roll_ax = gimbal_axes(yaw, pitch)
    R = euler_zyx_matrix(yaw, pitch, roll)
    align = axis_alignment(yaw, pitch)

    fig = plt.figure(figsize=(6.6, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-55, lim=1.4)
    draw_world_axes(ax)
    draw_ring(ax, yaw_ax, 1.05, INK, lw=1.5, alpha=0.5)
    draw_ring(ax, pitch_ax, 0.82, TEAL, lw=1.7, alpha=0.7)
    draw_ring(ax, roll_ax, 0.58, WAVE, lw=2.1, alpha=0.9)
    draw_axis_arrow(ax, yaw_ax, INK, "yaw", length=1.2, lw=2.4)
    draw_axis_arrow(ax, pitch_ax, TEAL, "pitch", length=1.05, lw=2.4)
    draw_axis_arrow(ax, roll_ax, WAVE, "roll", length=0.95, lw=2.6)
    draw_plane_body(ax, R, scale=0.5)

    status = "接近死锁" if align > 0.85 else ("有点挤" if align > 0.5 else "还算健康")
    ax.set_title(
        f"改这里：yaw={yaw:g}°  pitch={pitch:g}°  roll={roll:g}°\n"
        f"|yaw·roll|≈{align:.3f} → {status}",
        fontsize=11,
    )
    save_fig(fig, "ch05_my_gimbal.png")


def self_check():
    """锁住 ZYX 约定与死锁几何事实。"""
    # 单位阵：全 0
    R0 = euler_zyx_matrix(0, 0, 0)
    assert np.allclose(R0, np.eye(3), atol=1e-10), R0

    # 只偏航 90°：把 +x 转到 +y
    R = euler_zyx_matrix(90, 0, 0)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), (0.0, 1.0, 0.0), atol=1e-10)

    # 只俯仰 90°：把 +x 转到 -z（右手绕 Y：拇指 +y，x 转向 -z）
    R = euler_zyx_matrix(0, 90, 0)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), (0.0, 0.0, -1.0), atol=1e-10), R @ np.array([1, 0, 0])

    # 俯仰 0：yaw 与 roll 轴应垂直
    assert axis_alignment(40, 0) < 1e-10

    # 俯仰 ±90：yaw 与 roll 轴重合（|点积|=1）
    assert abs(axis_alignment(40, 90) - 1.0) < 1e-10
    assert abs(axis_alignment(-15, -90) - 1.0) < 1e-10

    # 死锁时：改变 yaw 与改变 roll，机头方向应几乎一样（对 pitch=90）
    # pitch=90 时，Rz(yaw) 与 Rx(roll) 对「机头」的效果纠缠；
    # 更直接：roll 轴方向 == ± yaw 轴方向
    yaw_ax, _, roll_ax = gimbal_axes(12.0, 90.0)
    assert np.allclose(np.abs(np.dot(yaw_ax, roll_ax)), 1.0, atol=1e-10)

    # 正交 + det=1
    R = euler_zyx_matrix(33, -40, 25)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
    assert abs(np.linalg.det(R) - 1.0) < 1e-10

    # 「改这里」可算
    _ = euler_zyx_matrix(MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG)
    _ = axis_alignment(MY_YAW_DEG, MY_PITCH_DEG)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_normal()
    fig_lock()
    fig_compare()
    fig_dof_loss()
    fig_why_fear()
    fig_my_gimbal()
    self_check()


if __name__ == "__main__":
    main()
