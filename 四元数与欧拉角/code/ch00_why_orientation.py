"""第 0 篇：转一下，数字怎么记？姿态要编码。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch00_why_orientation.py

课文对照图按固定场景重画。顶部「改这里」只影响 ch00_my_encoding.png。
本篇几乎不算公式；图只帮助建立「同一朝向，多种数字写法」的直觉。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch00_my_encoding.png。课文图始终用固定示例。
# 三个角：偏航 / 俯仰 / 滚转，单位是度。本篇先当「三个旋钮」看，顺序细节第 4 篇再钉。
MY_YAW_DEG = 35.0
MY_PITCH_DEG = 15.0
MY_ROLL_DEG = -20.0
# 选一个生活场景标签：phone / vr / camera（大小写不敏感）
MY_SCENE = "phone"
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

PAPER_FACE = "#fffdf8"
PEACH = "#fde8df"
TEAL_SOFT = "#e5f3f1"
INK_SOFT = "#efeae2"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def deg2rad(d):
    return float(d) * np.pi / 180.0


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_zyx_matrix(yaw_deg, pitch_deg, roll_deg):
    """主动旋转、ZYX：先偏航(Z)、再俯仰(Y)、再滚转(X)。本篇只用来画图。"""
    return (
        rot_z(deg2rad(yaw_deg))
        @ rot_y(deg2rad(pitch_deg))
        @ rot_x(deg2rad(roll_deg))
    )


def matrix_to_quat_wxyz(R):
    """3×3 旋转矩阵 → 单位四元数 (w,x,y,z)。教学用稳定配方。"""
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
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
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if q[0] < 0.0:
        q = -q
    return q / n


def scene_label(name):
    key = str(name).strip().lower()
    aliases = {
        "phone": "手机翻面",
        "手机": "手机翻面",
        "vr": "VR 抬头",
        "headset": "VR 抬头",
        "camera": "相机防抖",
        "cam": "相机防抖",
        "相机": "相机防抖",
    }
    if key not in aliases:
        raise SystemExit(f"MY_SCENE={name!r} 无法识别。请用 phone / vr / camera。")
    return aliases[key]


def draw_phone_face(ax, cx, cy, yaw, pitch, roll, scale=1.0):
    """用简化「手机矩形 + 屏幕点」暗示朝向，不追求透视精确。"""
    R = euler_zyx_matrix(yaw, pitch, roll)
    # 手机局部：长边沿 y，短边沿 x，厚度沿 z（朝外正面）
    corners = np.array(
        [
            [-0.55, -1.0, 0.06],
            [0.55, -1.0, 0.06],
            [0.55, 1.0, 0.06],
            [-0.55, 1.0, 0.06],
        ],
        dtype=np.float64,
    )
    pts = (corners @ R.T) * scale
    xs = pts[:, 0] + cx
    ys = pts[:, 1] + cy
    # 把 z 略微压进 2D：z 大一点的边画得略往上，制造一点「翻面」感
    xs = xs + 0.18 * pts[:, 2]
    ys = ys + 0.32 * pts[:, 2]
    face = np.column_stack([xs, ys])
    ax.fill(face[:, 0], face[:, 1], facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.6, zorder=3)
    # 屏幕一块
    screen = corners * np.array([0.72, 0.78, 1.0])
    sp = (screen @ R.T) * scale
    sx = sp[:, 0] + cx + 0.18 * sp[:, 2]
    sy = sp[:, 1] + cy + 0.32 * sp[:, 2]
    ax.fill(sx, sy, facecolor=PAPER_FACE, edgecolor=INK, lw=1.0, zorder=4)
    # 摄像头小点
    cam = np.array([0.0, 0.72, 0.07]) @ R.T * scale
    ax.add_patch(
        Circle(
            (cx + cam[0] + 0.18 * cam[2], cy + cam[1] + 0.32 * cam[2]),
            0.05 * scale,
            facecolor=WAVE,
            edgecolor=WAVE,
            zorder=5,
        )
    )
    # 机身朝前的小箭头
    tip = np.array([0.0, 0.0, 0.9]) @ R.T * scale
    ax.annotate(
        "",
        xy=(cx + tip[0] * 0.55 + 0.18 * tip[2] * 0.55, cy + tip[1] * 0.55 + 0.32 * tip[2] * 0.55),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=1.4),
        zorder=6,
    )


def draw_axes_triad(ax, origin, R, scale=1.0, labels=("x", "y", "z")):
    colors = (WAVE, TEAL, INK)
    for i, (lab, col) in enumerate(zip(labels, colors)):
        tip = origin + R[:, i] * scale
        ax.plot(
            [origin[0], tip[0]],
            [origin[1], tip[1]],
            [origin[2], tip[2]],
            color=col,
            lw=2.0,
        )
        ax.text(tip[0], tip[1], tip[2], f" {lab}", color=col, fontsize=10)


def plot_daily_scenes():
    """三件生活小事：都需要记住「朝哪」。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), layout="constrained")
    titles = ("手机横竖屏", "VR 抬头看天花板", "相机防抖稳住画面")
    yprs = ((0, 0, 90), (0, 40, 0), (12, -8, 18))
    notes = (
        "竖着握 → 横着握\n朝向变了，界面跟着转",
        "头一抬，世界坐标不变\n头盔记的是「你朝哪」",
        "手抖了一下，镜头要\n反向补一点旋转",
    )
    for ax, title, ypr, note in zip(axes, titles, yprs, notes):
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.4, 2.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, color=INK, fontsize=12, pad=4)
        draw_phone_face(ax, 0.0, 0.15, *ypr, scale=0.95)
        ax.text(0, -2.05, note, ha="center", va="center", color=MUTED, fontsize=10)
    fig.suptitle("同一类问题：物体/头/镜头「朝哪」——姿态要被记住", color=INK, fontsize=13)
    save_fig(fig, "ch00_daily_scenes.png")


def plot_same_pose_three_codes():
    """同一朝向，三种数字写法并排。"""
    yaw, pitch, roll = 40.0, 20.0, -15.0
    R = euler_zyx_matrix(yaw, pitch, roll)
    q = matrix_to_quat_wxyz(R)

    fig = plt.figure(figsize=(11.4, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.16)

    # 上：同一姿态示意图
    ax0 = fig.add_subplot(grid[0, :])
    ax0.set_xlim(-6.5, 6.5)
    ax0.set_ylim(-2.2, 2.6)
    ax0.axis("off")
    ax0.set_title("同一朝向，可以写成三种「编码」", color=INK, fontsize=13, pad=6)
    draw_phone_face(ax0, -3.6, 0.1, yaw, pitch, roll, scale=1.05)
    ax0.text(-3.6, -1.85, "这一台手机的朝向\n（视觉上只有一种）", ha="center", va="center", color=INK, fontsize=11)

    ax0.add_patch(
        FancyArrowPatch(
            (-1.8, 0.2),
            (-0.35, 0.2),
            arrowstyle="-|>",
            mutation_scale=12,
            color=MUTED,
            lw=1.2,
        )
    )
    ax0.text(-1.05, 0.55, "编码", ha="center", color=MUTED, fontsize=11)

    boxes = (
        (1.35, PEACH, WAVE, "欧拉角\n3 个数", f"偏航 {yaw:.0f}°\n俯仰 {pitch:.0f}°\n滚转 {roll:.0f}°"),
        (3.55, TEAL_SOFT, TEAL, "旋转矩阵\n9 个数", "3×3 表格\n把点乘过去\n就转到新位置"),
        (5.75, INK_SOFT, INK, "四元数\n4 个数", f"w={q[0]:.2f}\nx={q[1]:.2f}\ny={q[2]:.2f}\nz={q[3]:.2f}"),
    )
    for x, face, edge, title, body in boxes:
        ax0.add_patch(
            FancyBboxPatch(
                (x - 0.95, -1.55),
                1.9,
                3.2,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                lw=1.5,
            )
        )
        ax0.text(x, 1.15, title, ha="center", va="center", color=edge, fontsize=11, fontweight="600")
        ax0.text(x, -0.35, body, ha="center", va="center", color=INK, fontsize=10)

    # 下：三种写法的「纸面样子」
    ax_e = fig.add_subplot(grid[1, 0])
    ax_e.axis("off")
    ax_e.set_title("写法 A · 三个角", color=WAVE, fontsize=12)
    ax_e.set_xlim(0, 10)
    ax_e.set_ylim(0, 10)
    rows = (("偏航 yaw", f"{yaw:.0f}°"), ("俯仰 pitch", f"{pitch:.0f}°"), ("滚转 roll", f"{roll:.0f}°"))
    for i, (name, val) in enumerate(rows):
        y = 7.4 - i * 2.2
        ax_e.add_patch(Rectangle((1.0, y), 8.0, 1.7, facecolor=PEACH, edgecolor=WAVE, lw=1.3))
        ax_e.text(2.2, y + 0.85, name, ha="left", va="center", color=INK, fontsize=11)
        ax_e.text(7.6, y + 0.85, val, ha="right", va="center", color=WAVE, fontsize=12, fontweight="600")
    ax_e.text(5, 0.7, "人话好懂；顺序和死锁后面再讲", ha="center", color=MUTED, fontsize=9)

    ax_m = fig.add_subplot(grid[1, 1])
    ax_m.axis("off")
    ax_m.set_title("写法 B · 九个数", color=TEAL, fontsize=12)
    ax_m.set_xlim(0, 10)
    ax_m.set_ylim(0, 10)
    cell = 2.1
    x0, y0 = 1.7, 2.0
    for r in range(3):
        for c in range(3):
            val = R[r, c]
            ax_m.add_patch(
                Rectangle(
                    (x0 + c * cell, y0 + (2 - r) * cell),
                    cell * 0.92,
                    cell * 0.92,
                    facecolor=TEAL_SOFT if abs(val) > 0.35 else PAPER_FACE,
                    edgecolor=TEAL,
                    lw=1.1,
                )
            )
            ax_m.text(
                x0 + c * cell + cell * 0.46,
                y0 + (2 - r) * cell + cell * 0.46,
                f"{val:+.2f}",
                ha="center",
                va="center",
                color=INK,
                fontsize=10,
            )
    ax_m.text(5, 0.7, "稳、好乘；但占地方，还要保持「像旋转」", ha="center", color=MUTED, fontsize=9)

    ax_q = fig.add_subplot(grid[1, 2])
    ax_q.axis("off")
    ax_q.set_title("写法 C · 四个数", color=INK, fontsize=12)
    ax_q.set_xlim(0, 10)
    ax_q.set_ylim(0, 10)
    labels = ("w", "x", "y", "z")
    for i, (lab, val) in enumerate(zip(labels, q)):
        y = 7.6 - i * 1.7
        ax_q.add_patch(Rectangle((1.2, y), 7.6, 1.4, facecolor=INK_SOFT, edgecolor=INK, lw=1.2))
        ax_q.text(2.2, y + 0.7, lab, ha="left", va="center", color=MUTED, fontsize=12)
        ax_q.text(7.8, y + 0.7, f"{val:+.3f}", ha="right", va="center", color=INK, fontsize=12)
    ax_q.text(5, 0.7, "紧凑；插值也顺。本专题后半会把它拆开", ha="center", color=MUTED, fontsize=9)

    save_fig(fig, "ch00_same_pose_three_codes.png")


def plot_three_roads():
    """预告后面三条主路。"""
    fig, ax = plt.subplots(figsize=(10.6, 4.8), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")
    ax.set_title("后面会走三条路（先认门牌，不急着算）", color=INK, fontsize=13, pad=8)

    roads = (
        (12, WAVE, PEACH, "路 1 · 欧拉角", "3 个角\n好说话\n怕顺序 / 死锁", "第 4–5 篇"),
        (50, TEAL, TEAL_SOFT, "路 2 · 旋转矩阵", "3×3 共 9 个数\n乘一下就组合\n要守正交规矩", "第 3 篇"),
        (88, INK, INK_SOFT, "路 3 · 四元数", "4 个数\n无欧拉那种死锁\n插值平滑", "第 6–8 篇"),
    )
    for x, edge, face, title, body, chap in roads:
        ax.add_patch(
            FancyBboxPatch(
                (x - 14, 8),
                28,
                26,
                boxstyle="round,pad=0.02,rounding_size=0.4",
                facecolor=face,
                edgecolor=edge,
                lw=1.7,
            )
        )
        ax.text(x, 28.5, title, ha="center", va="center", color=edge, fontsize=13, fontweight="600")
        ax.text(x, 19.5, body, ha="center", va="center", color=INK, fontsize=11)
        ax.text(x, 11.2, chap, ha="center", va="center", color=MUTED, fontsize=10)

    ax.text(
        50,
        3.2,
        "第 0 篇只立问题：姿态是一种要编码的信息。二维一角从下一篇开始练手。",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=11,
    )
    save_fig(fig, "ch00_three_roads.png")


def plot_mine():
    yaw, pitch, roll = float(MY_YAW_DEG), float(MY_PITCH_DEG), float(MY_ROLL_DEG)
    label = scene_label(MY_SCENE)
    R = euler_zyx_matrix(yaw, pitch, roll)
    q = matrix_to_quat_wxyz(R)

    fig = plt.figure(figsize=(10.8, 5.8), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15])

    ax3 = fig.add_subplot(grid[0, 0], projection="3d")
    ax3.set_title(f"我的场景：{label}", color=INK, fontsize=12)
    # 画一个被旋转的坐标架 + 一根「机头」箭头
    draw_axes_triad(ax3, np.zeros(3), R, scale=1.15, labels=("x'", "y'", "z'"))
    tip = R @ np.array([0.0, 0.0, 1.35])
    ax3.quiver(0, 0, 0, tip[0], tip[1], tip[2], color=WAVE, arrow_length_ratio=0.12, lw=2.0)
    ax3.text(tip[0], tip[1], tip[2], " 朝前", color=WAVE, fontsize=10)
    # 世界轴淡一点
    for i, (lab, col) in enumerate(zip(("X", "Y", "Z"), (MUTED, MUTED, MUTED))):
        e = np.zeros(3)
        e[i] = 1.6
        ax3.plot([0, e[0]], [0, e[1]], [0, e[2]], color=col, lw=1.0, ls="--")
        ax3.text(e[0], e[1], e[2], f" {lab}", color=MUTED, fontsize=9)
    ax3.set_xlim(-1.7, 1.7)
    ax3.set_ylim(-1.7, 1.7)
    ax3.set_zlim(-1.7, 1.7)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.set_zticks([])
    ax3.set_facecolor(PAPER_FACE)

    ax = fig.add_subplot(grid[0, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.set_title("三种编码对照（受「改这里」影响）", color=INK, fontsize=12)

    ax.add_patch(FancyBboxPatch((0.4, 8.2), 9.2, 3.2, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=PEACH, edgecolor=WAVE, lw=1.4))
    ax.text(5, 10.7, "欧拉角（度）", ha="center", color=WAVE, fontsize=12, fontweight="600")
    ax.text(5, 9.3, f"yaw={yaw:.1f}°   pitch={pitch:.1f}°   roll={roll:.1f}°", ha="center", color=INK, fontsize=12)

    ax.add_patch(FancyBboxPatch((0.4, 4.2), 9.2, 3.5, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.4))
    ax.text(5, 7.2, "旋转矩阵 3×3（摘录）", ha="center", color=TEAL, fontsize=12, fontweight="600")
    ax.text(
        5,
        5.7,
        f"[{R[0, 0]:+.2f} {R[0, 1]:+.2f} {R[0, 2]:+.2f}]\n"
        f"[{R[1, 0]:+.2f} {R[1, 1]:+.2f} {R[1, 2]:+.2f}]\n"
        f"[{R[2, 0]:+.2f} {R[2, 1]:+.2f} {R[2, 2]:+.2f}]",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
        family="monospace",
    )

    ax.add_patch(FancyBboxPatch((0.4, 0.5), 9.2, 3.2, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=INK_SOFT, edgecolor=INK, lw=1.4))
    ax.text(5, 3.0, "四元数 (w, x, y, z)", ha="center", color=INK, fontsize=12, fontweight="600")
    ax.text(
        5,
        1.6,
        f"({q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f})",
        ha="center",
        color=INK,
        fontsize=12,
        family="monospace",
    )

    fig.suptitle("改三个角，看同一种朝向的三种写法", color=INK, fontsize=13)
    save_fig(fig, "ch00_my_encoding.png")


def self_check():
    R0 = euler_zyx_matrix(0, 0, 0)
    assert np.allclose(R0, np.eye(3)), "零姿态矩阵应为单位阵"
    q0 = matrix_to_quat_wxyz(R0)
    assert np.allclose(q0, [1, 0, 0, 0], atol=1e-6), "零姿态四元数应为 (1,0,0,0)"

    R = euler_zyx_matrix(40, 20, -15)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8), "旋转矩阵应近似正交"
    assert abs(np.linalg.det(R) - 1.0) < 1e-6, "旋转矩阵行列式应为 1"
    q = matrix_to_quat_wxyz(R)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6, "四元数应单位长度"

    # 「改这里」参数可解析
    _ = scene_label(MY_SCENE)
    _ = euler_zyx_matrix(MY_YAW_DEG, MY_PITCH_DEG, MY_ROLL_DEG)

    needed = [
        "ch00_daily_scenes.png",
        "ch00_same_pose_three_codes.png",
        "ch00_three_roads.png",
        "ch00_my_encoding.png",
    ]
    for name in needed:
        path = FIG / name
        assert path.exists() and path.stat().st_size > 1000, f"缺少或过小：{path}"

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    plot_daily_scenes()
    plot_same_pose_three_codes()
    plot_three_roads()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
