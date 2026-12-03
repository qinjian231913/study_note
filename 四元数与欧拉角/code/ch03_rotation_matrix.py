"""第 3 篇：旋转矩阵——九点装一次转向。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch03_rotation_matrix.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch03_my_compose.png；课文对照图按固定参数重画。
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
# 只影响 ch03_my_compose.png。课文对照图不看这几个数。
# 组合约定（主动旋转）：先做第一次，再做第二次 → R = R2 @ R1
MY_FIRST_AXIS = "z"  # 第一次绕哪根轴：x / y / z
MY_FIRST_DEG = 40.0  # 第一次转角（度），正角按右手定则
MY_SECOND_AXIS = "x"  # 第二次绕哪根轴
MY_SECOND_DEG = 55.0  # 第二次转角（度）
MY_POINT = (1.0, 0.0, 0.0)  # 被转的点 (x, y, z)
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


def rot_about(axis, theta):
    axis = axis.lower()
    if axis == "x":
        return rot_x(theta)
    if axis == "y":
        return rot_y(theta)
    if axis == "z":
        return rot_z(theta)
    raise ValueError(f"未知轴: {axis}")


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


def draw_world_axes(ax, length=1.15, lw=1.6, alpha=0.55):
    """世界坐标架（固定）：淡色短轴。"""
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
        ax.text(*tip, f" {name}", color=color, fontsize=10, alpha=0.7)


def draw_frame_from_R(ax, R, length=1.05, lw=2.4, labels=("x′", "y′", "z′")):
    """把旋转矩阵的三列画成新坐标架的三根轴。"""
    colors = (WAVE, TEAL, INK)
    for i, (color, lab) in enumerate(zip(colors, labels)):
        col = R[:, i] * length
        ax.quiver(
            0, 0, 0, *col,
            color=color,
            arrow_length_ratio=0.12,
            linewidth=lw,
            normalize=False,
        )
        tip = col * 1.12
        ax.text(*tip, f" {lab}", color=color, fontsize=12, fontweight="bold")


def fig_nine_pack():
    """图 3-1：3×3 九个数装一次转向，旁边画坐标架。"""
    theta = np.deg2rad(55.0)
    R = rot_z(theta)

    fig = plt.figure(figsize=(10.4, 4.6))

    # 左：矩阵格子
    ax0 = fig.add_subplot(1, 2, 1)
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title("九个数：一张 3×3 表", fontsize=12, pad=8)

    cell = 1.55
    ox, oy = 2.2, 2.4
    for i in range(3):
        for j in range(3):
            x = ox + j * cell
            y = oy + (2 - i) * cell
            rect = FancyBboxPatch(
                (x, y),
                cell * 0.92,
                cell * 0.92,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=1.4,
                edgecolor=INK,
                facecolor="#fffdf8",
            )
            ax0.add_patch(rect)
            val = R[i, j]
            ax0.text(
                x + cell * 0.46,
                y + cell * 0.46,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                color=INK,
                fontweight="bold",
            )

    # 列标签
    for j, (lab, color) in enumerate(
        (("第 1 列", WAVE), ("第 2 列", TEAL), ("第 3 列", INK))
    ):
        ax0.text(
            ox + j * cell + cell * 0.46,
            oy + 3 * cell + 0.15,
            lab,
            ha="center",
            va="bottom",
            fontsize=10,
            color=color,
            fontweight="bold",
        )

    ax0.text(
        5.0,
        1.35,
        "主动 · 右手 · 绕 z 转 55° 的例子",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    ax0.text(
        5.0,
        0.55,
        "p′ = R p　　（列向量从右边乘进来）",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    # 右：世界架 + 新架
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    setup_3d(ax1, elev=24, azim=-58, lim=1.3)
    draw_world_axes(ax1, length=1.1, lw=1.4, alpha=0.35)
    draw_frame_from_R(ax1, R, length=1.05)
    ax1.set_title("同一转向画成坐标架", fontsize=12, pad=8)
    ax1.text2D(
        0.02,
        0.02,
        "淡色 = 世界轴；粗箭头 = 矩阵三列",
        transform=ax1.transAxes,
        color=MUTED,
        fontsize=9,
    )

    fig.suptitle("旋转矩阵：九点装一次转向", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch03_nine_pack.png")


def fig_columns():
    """图 3-2：三列 = 世界基向量 e1,e2,e3 转过去之后的像。"""
    theta = np.deg2rad(70.0)
    R = rot_z(theta)
    e1, e2, e3 = np.eye(3)

    fig = plt.figure(figsize=(10.6, 4.2))
    titles = (
        "第 1 列 = R e1（原 +x 转到哪）",
        "第 2 列 = R e2（原 +y 转到哪）",
        "第 3 列 = R e3（原 +z 转到哪）",
    )
    bases = (e1, e2, e3)
    colors = (WAVE, TEAL, INK)

    for i in range(3):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        setup_3d(ax, elev=22, azim=-55, lim=1.25)
        draw_world_axes(ax, length=1.05, lw=1.2, alpha=0.3)
        before = bases[i]
        after = R @ before
        ax.quiver(0, 0, 0, *before, color=MUTED, arrow_length_ratio=0.12, lw=1.6, alpha=0.7)
        ax.quiver(0, 0, 0, *after, color=colors[i], arrow_length_ratio=0.12, lw=2.6)
        ax.text(*(before * 1.1), " 转前", color=MUTED, fontsize=9)
        ax.text(*(after * 1.12), f" 列{i+1}", color=colors[i], fontsize=11, fontweight="bold")
        # 弧
        if i < 2:
            t = np.linspace(0, theta, 30)
            arc = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
            if i == 1:
                # +y 绕 z：从 (0,1,0) 走向 (-sin, cos, 0)
                arc = np.column_stack([-np.sin(t), np.cos(t), np.zeros_like(t)])
            ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], color=WAVE, lw=1.6, ls="--", alpha=0.8)
        ax.set_title(titles[i], fontsize=10)

    fig.suptitle(
        "口诀：矩阵的第 k 列 = 世界第 k 根轴被主动转走后的方向",
        color=INK,
        fontsize=12,
        y=1.04,
    )
    fig.tight_layout()
    save_fig(fig, "ch03_columns.png")


def fig_compose():
    """图 3-3：两次旋转 = 矩阵相乘。先 R1 再 R2 → R = R2 @ R1。"""
    R1 = rot_z(np.deg2rad(50.0))
    R2 = rot_x(np.deg2rad(60.0))
    R = R2 @ R1
    p0 = np.array([1.0, 0.15, 0.1])
    p1 = R1 @ p0
    p2 = R @ p0

    fig = plt.figure(figsize=(11.0, 4.2))

    # 左：逐步
    ax0 = fig.add_subplot(1, 3, 1, projection="3d")
    setup_3d(ax0, elev=20, azim=-65, lim=1.3)
    draw_world_axes(ax0, length=1.05, alpha=0.3)
    ax0.scatter(*p0, color=TEAL, s=55, zorder=5)
    ax0.scatter(*p1, color=MUTED, s=45, zorder=5)
    ax0.scatter(*p2, color=WAVE, s=55, zorder=5)
    ax0.text(*p0, "  P", color=TEAL, fontsize=10)
    ax0.text(*p1, "  经 R1", color=MUTED, fontsize=9)
    ax0.text(*p2, "  经 R2 R1", color=WAVE, fontsize=10)
    ax0.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=TEAL, lw=1.4, ls=":")
    ax0.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=WAVE, lw=1.4, ls=":")
    ax0.set_title("分两步：先 R1 再 R2", fontsize=11)

    # 中：一次乘完
    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    setup_3d(ax1, elev=20, azim=-65, lim=1.3)
    draw_world_axes(ax1, length=1.05, alpha=0.3)
    draw_frame_from_R(ax1, R, length=0.95, labels=("x′", "y′", "z′"))
    ax1.scatter(*p0, color=TEAL, s=55)
    ax1.scatter(*p2, color=WAVE, s=55)
    ax1.text(*p0, "  P", color=TEAL, fontsize=10)
    ax1.text(*p2, "  P′=R P", color=WAVE, fontsize=10)
    ax1.set_title("一步：R = R2 R1", fontsize=11)

    # 右：乘法示意（平面文字图）
    ax2 = fig.add_subplot(1, 3, 3)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("书写顺序（主动）", fontsize=11)

    def box(ax, x, y, w, h, text, fc, ec=INK):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.1",
            linewidth=1.5,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    box(ax2, 0.6, 6.2, 2.6, 1.6, "R2", "#f3e2d8", WAVE)
    box(ax2, 3.7, 6.2, 2.6, 1.6, "R1", "#d7ebe8", TEAL)
    box(ax2, 6.8, 6.2, 2.4, 1.6, "P", PAPER, INK)
    ax2.text(5.0, 5.2, "先作用靠近 P 的 R1，再作用 R2", ha="center", color=MUTED, fontsize=10)
    ax2.text(5.0, 3.8, "R = R2 R1", ha="center", fontsize=16, fontweight="bold", color=INK)
    ax2.text(5.0, 2.6, "（从右往左读：先 1 后 2）", ha="center", color=MUTED, fontsize=10)
    ax2.text(
        5.0,
        1.2,
        "本例：R1=绕 z 50°，R2=绕 x 60°",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("组合旋转 = 矩阵相乘", color=INK, fontsize=13, y=1.03)
    fig.tight_layout()
    save_fig(fig, "ch03_compose.png")


def fig_orthogonal():
    """图 3-4：正交 + det=+1 的约束示意。"""
    R = rot_y(np.deg2rad(40.0)) @ rot_z(np.deg2rad(35.0))
    cols = [R[:, i] for i in range(3)]

    fig = plt.figure(figsize=(10.4, 4.6))

    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax0, elev=24, azim=-50, lim=1.3)
    draw_frame_from_R(ax0, R, length=1.1)
    # 单位球暗示长度
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    xs = 0.35 * np.outer(np.cos(u), np.sin(v))
    ys = 0.35 * np.outer(np.sin(u), np.sin(v))
    zs = 0.35 * np.outer(np.ones_like(u), np.cos(v))
    ax0.plot_surface(xs, ys, zs, color=GRID, alpha=0.35, linewidth=0)
    ax0.set_title("三列：单位长、两两垂直", fontsize=12, pad=8)
    dots = [
        f"|列1|={np.linalg.norm(cols[0]):.3f}",
        f"列1·列2={np.dot(cols[0], cols[1]):.3f}",
        f"det(R)={np.linalg.det(R):.3f}",
    ]
    ax0.text2D(0.02, 0.02, "\n".join(dots), transform=ax0.transAxes, color=MUTED, fontsize=9)

    ax1 = fig.add_subplot(1, 2, 2)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("SO(3) 白话清单", fontsize=12, pad=8)

    items = [
        ("R^T R = I", "三列两两垂直，且每列长度 1\n（等价：R 的逆就是转置）"),
        ("det(R) = +1", "右手系保住；若 = -1 则掺了镜像\n（那不叫纯旋转）"),
        ("||R p|| = ||p||", "只改朝向，不拉长、不压扁"),
    ]
    y = 8.2
    for title, body in items:
        ax1.add_patch(
            FancyBboxPatch(
                (0.6, y - 1.7),
                8.8,
                2.0,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                linewidth=1.3,
                edgecolor=TEAL if "det" not in title else WAVE,
                facecolor="#fffdf8",
            )
        )
        ax1.text(1.0, y - 0.35, title, fontsize=13, fontweight="bold", color=INK, va="top")
        ax1.text(1.0, y - 1.0, body, fontsize=10, color=MUTED, va="top")
        y -= 2.5

    fig.suptitle("纯旋转矩阵必须：正交 + 行列式 = +1", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch03_orthogonal.png")


def fig_pros_cons():
    """图 3-5：优缺点对照示意（配合正文表格）。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("旋转矩阵这一路：好在哪 / 要小心什么", fontsize=13, pad=10)

    # 左：优点
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 0.6), 5.3, 6.6,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.6,
            edgecolor=TEAL,
            facecolor="#eef7f5",
        )
    )
    ax.text(3.05, 6.7, "优点", ha="center", fontsize=14, fontweight="bold", color=TEAL)
    pros = [
        "转一个点：一次矩阵×向量",
        "组合多次：矩阵连乘即可",
        "公式推导友好、几何清楚",
        "列向量直接就是新坐标轴",
        "没有欧拉那种万向节死锁",
    ]
    for i, t in enumerate(pros):
        ax.text(0.85, 5.7 - i * 0.95, f"· {t}", fontsize=11, color=INK, va="center")

    # 右：缺点
    ax.add_patch(
        FancyBboxPatch(
            (6.3, 0.6), 5.3, 6.6,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            linewidth=1.6,
            edgecolor=WAVE,
            facecolor="#fbf0ea",
        )
    )
    ax.text(8.95, 6.7, "要小心", ha="center", fontsize=14, fontweight="bold", color=WAVE)
    cons = [
        "占 9 个数（姿态本质约 3 自由度）",
        "浮点误差会慢慢破坏正交",
        "插值不能直接对 9 个数 lerp",
        "对人不够「口语」——难拧旋钮",
        "存姿态常改用四元数更紧凑",
    ]
    for i, t in enumerate(cons):
        ax.text(6.75, 5.7 - i * 0.95, f"· {t}", fontsize=11, color=INK, va="center")

    save_fig(fig, "ch03_pros_cons.png")


def fig_my_compose():
    """只跟随「改这里」。"""
    a1 = MY_FIRST_AXIS.lower().strip()
    a2 = MY_SECOND_AXIS.lower().strip()
    R1 = rot_about(a1, np.deg2rad(MY_FIRST_DEG))
    R2 = rot_about(a2, np.deg2rad(MY_SECOND_DEG))
    R = R2 @ R1
    p0 = np.asarray(MY_POINT, dtype=float)
    p1 = R1 @ p0
    p2 = R @ p0

    fig = plt.figure(figsize=(6.6, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    setup_3d(ax, elev=24, azim=-58, lim=1.4)
    draw_world_axes(ax, length=1.15, lw=1.5, alpha=0.35)
    draw_frame_from_R(ax, R, length=1.0)

    ax.scatter(*p0, color=TEAL, s=70, zorder=6)
    ax.scatter(*p1, color=MUTED, s=50, zorder=5)
    ax.scatter(*p2, color=WAVE, s=70, zorder=6)
    ax.text(*p0, "  P", color=TEAL, fontsize=11)
    ax.text(*p1, "  中途", color=MUTED, fontsize=9)
    ax.text(*p2, "  P′", color=WAVE, fontsize=11)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=TEAL, lw=1.5, ls="--")
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=WAVE, lw=1.8)

    det = float(np.linalg.det(R))
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3)))
    p0s = tuple(float(np.round(v, 3)) for v in p0)
    p2s = tuple(float(np.round(v, 4)) for v in p2)
    ax.set_title(
        f"改这里：先绕 {a1} 转 {MY_FIRST_DEG:g}°，再绕 {a2} 转 {MY_SECOND_DEG:g}°\n"
        f"R=R2 R1，det={det:.3f}，|R^T R - I|≈{ortho_err:.1e}\n"
        f"P={p0s} → P′={p2s}",
        fontsize=10,
    )
    save_fig(fig, "ch03_my_compose.png")


def self_check():
    """锁住本篇关键约定与数值例子。"""
    # 绕 z 90°：列1 应是 (0,1,0)
    Rz = rot_z(np.deg2rad(90.0))
    assert np.allclose(Rz[:, 0], (0.0, 1.0, 0.0), atol=1e-10), Rz[:, 0]
    assert np.allclose(Rz @ np.array([1.0, 0.0, 0.0]), (0.0, 1.0, 0.0), atol=1e-10)

    # 列 = 基向量的像
    R = rot_x(0.3) @ rot_y(-0.4) @ rot_z(0.5)
    for k in range(3):
        e = np.eye(3)[:, k]
        assert np.allclose(R[:, k], R @ e, atol=1e-12)

    # 组合：先 R1 再 R2
    R1 = rot_z(np.deg2rad(40.0))
    R2 = rot_x(np.deg2rad(55.0))
    p = np.array([0.8, -0.2, 0.3])
    step = R2 @ (R1 @ p)
    once = (R2 @ R1) @ p
    assert np.allclose(step, once, atol=1e-12)

    # 正交 + det = +1
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
    assert abs(np.linalg.det(R) - 1.0) < 1e-10
    # 反射不是纯旋转
    F = np.diag([1.0, 1.0, -1.0])
    assert abs(np.linalg.det(F) + 1.0) < 1e-12

    # 「改这里」
    assert MY_FIRST_AXIS.lower() in ("x", "y", "z")
    assert MY_SECOND_AXIS.lower() in ("x", "y", "z")
    Rm = rot_about(MY_SECOND_AXIS, np.deg2rad(MY_SECOND_DEG)) @ rot_about(
        MY_FIRST_AXIS, np.deg2rad(MY_FIRST_DEG)
    )
    assert abs(np.linalg.det(Rm) - 1.0) < 1e-10
    _ = Rm @ np.asarray(MY_POINT, dtype=float)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_nine_pack()
    fig_columns()
    fig_compose()
    fig_orthogonal()
    fig_pros_cons()
    fig_my_compose()
    self_check()


if __name__ == "__main__":
    main()
