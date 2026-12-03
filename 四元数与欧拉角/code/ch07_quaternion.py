"""第 7 篇：四元数——四个数表示旋转。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch07_quaternion.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch07_my_quat.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 分量顺序 (w, x, y, z)，标量在前。
- 单位四元数 ||q||=1；q 与 -q 表示同一姿态。
- 与轴角：q = (cos(θ/2), n̂ sin(θ/2))，n̂ 为单位轴，θ 为转角。
- 主动旋转、右手系。本篇只讲「编码」，不展开 q v q^{-1}（留给第 8 篇）。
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
# 只影响 ch07_my_quat.png。课文对照图不看这几个数。
# 轴会自动归一化成单位向量；角用度。
MY_AXIS = (0.0, 0.0, 1.0)  # 旋转轴（不必事先单位化）
MY_ANGLE_DEG = 90.0  # 绕该轴转多少度（主动、右手）
MY_FLIP_SIGN = False  # True 时存 -q，姿态应与 +q 相同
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


def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("轴向量长度不能为 0")
    return v / n


def quat_from_axis_angle(axis, angle_deg):
    """轴角 → 单位四元数 (w,x,y,z)。右手、主动。"""
    n = normalize(axis)
    half = np.deg2rad(angle_deg) / 2.0
    s = np.sin(half)
    w = float(np.cos(half))
    x, y, z = (n * s).tolist()
    return np.array([w, x, y, z], dtype=float)


def quat_norm(q):
    return float(np.linalg.norm(q))


def axis_angle_from_quat(q):
    """单位四元数 → (单位轴, 角·度)。取 θ∈[0,180]，轴方向对应非负角。"""
    q = np.asarray(q, dtype=float)
    q = q / (np.linalg.norm(q) + 1e-15)
    # 选 w≥0 的代表，便于读角
    if q[0] < 0:
        q = -q
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sin(angle / 2.0)
    if abs(s) < 1e-10:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = q[1:] / s
        axis = normalize(axis)
    return axis, float(np.rad2deg(angle))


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


def draw_axis_arrow(ax, direction, color, label, length=1.15, lw=2.4):
    d = normalize(direction) * length
    ax.plot([0, d[0]], [0, d[1]], [0, d[2]], color=color, lw=lw)
    ax.scatter([d[0]], [d[1]], [d[2]], color=color, s=28, depthshade=False)
    ax.text(d[0] * 1.08, d[1] * 1.08, d[2] * 1.08, label, color=color, fontsize=11)


def orthonormal_basis(n):
    n = normalize(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = normalize(np.cross(n, helper))
    v = np.cross(n, u)
    return u, v


def draw_angle_arc(ax, n, angle_deg, radius=0.72, color=WAVE, n_pts=48):
    """在垂直于 n 的平面上画一段从 0 到 angle 的弧，示意转角。"""
    u, v = orthonormal_basis(n)
    ang = np.deg2rad(angle_deg)
    # 限制画弧范围，避免乱绕
    ang_draw = np.clip(ang, -2 * np.pi, 2 * np.pi)
    ts = np.linspace(0.0, ang_draw, n_pts)
    pts = (np.cos(ts)[:, None] * u + np.sin(ts)[:, None] * v) * radius
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=2.2)
    if len(pts) >= 2:
        tip = pts[-1]
        prev = pts[-2]
        tang = tip - prev
        ax.plot([prev[0], tip[0]], [prev[1], tip[1]], [prev[2], tip[2]], color=color, lw=2.2)
        ax.scatter([tip[0]], [tip[1]], [tip[2]], color=color, s=22, depthshade=False)


def draw_body_triad(ax, axis, angle_deg, scale=0.55):
    """用简化坐标架表示「转过之后」的物体轴（Rodrigues，仅作示意）。"""
    n = normalize(axis)
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)

    def rodrigues(v):
        v = np.asarray(v, dtype=float)
        return v * c + np.cross(n, v) * s + n * np.dot(n, v) * (1 - c)

    ox = rodrigues([scale, 0, 0])
    oy = rodrigues([0, scale, 0])
    oz = rodrigues([0, 0, scale])
    for vec, color, label in (
        (ox, WAVE, "x'"),
        (oy, TEAL, "y'"),
        (oz, INK, "z'"),
    ):
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=color, lw=2.0)
        ax.text(vec[0] * 1.1, vec[1] * 1.1, vec[2] * 1.1, label, color=color, fontsize=10)


def fig_four_slots():
    """四个格子：w 是「半角余弦」，(x,y,z) 顺着轴、带半角正弦。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    ax.text(6.0, 5.55, "四元数先当「四个格子的编码」", ha="center", fontsize=14, color=INK, fontweight="bold")
    ax.text(6.0, 5.05, "教学默认顺序 (w, x, y, z)——标量在前", ha="center", fontsize=11, color=MUTED)

    boxes = [
        (1.0, 2.2, 2.2, 2.2, "w", "半角余弦\ncos(θ/2)", WAVE),
        (3.6, 2.2, 2.2, 2.2, "x", "轴 · x\nnx * sin(θ/2)", TEAL),
        (6.2, 2.2, 2.2, 2.2, "y", "轴 · y\nny * sin(θ/2)", TEAL),
        (8.8, 2.2, 2.2, 2.2, "z", "轴 · z\nnz * sin(θ/2)", TEAL),
    ]
    for x, y, w, h, title, body, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor="#fffdf8",
            edgecolor=color,
            linewidth=2.2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="top", color=color, fontsize=22, fontweight="bold")
        ax.text(x + w / 2, y + 0.85, body, ha="center", va="center", color=MUTED, fontsize=10)

    ax.text(
        6.0,
        1.35,
        "例子：绕 z 轴转 90° → q = (cos45°, 0, 0, sin45°) ≈ (0.707, 0, 0, 0.707)",
        ha="center",
        fontsize=11,
        color=INK,
    )
    ax.text(
        6.0,
        0.55,
        "先别管「四元数乘法」长什么样——本篇只认格子含义。怎么用它转向量，留给第 8 篇。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    ax.set_title("图示：四个数各管什么", fontsize=13, pad=6)
    save_fig(fig, "ch07_four_slots.png")


def fig_unit_constraint():
    """单位长度：w²+x²+y²+z²=1，像「半径为 1 的约束」。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    fig.patch.set_facecolor(PAPER)

    # 左：二维切片示意（固定 y=z=0，只看 w-x 圆）
    ax = axes[0]
    ax.set_facecolor("#fffdf8")
    th = np.linspace(0, 2 * np.pi, 256)
    ax.plot(np.cos(th), np.sin(th), color=TEAL, lw=2.2)
    # 标几个姿态点
    samples = [
        (1.0, 0.0, "单位元\n(1,0,0,0)\n不转"),
        (np.cos(np.pi / 4), np.sin(np.pi / 4), "绕某轴\n转 90°"),
        (0.0, 1.0, "绕该轴\n转 180°"),
        (-1.0, 0.0, "转 360°\n又回单位元"),
    ]
    for w, x, lab in samples:
        ax.scatter([w], [x], color=WAVE, s=55, zorder=3)
        ax.annotate(
            lab,
            (w, x),
            textcoords="offset points",
            xytext=(8, 8) if w >= 0 else (-48, 8),
            fontsize=9,
            color=INK,
        )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_xlabel("w", color=INK)
    ax.set_ylabel("x（切片：y=z=0）", color=INK)
    ax.set_title("单位约束的一张切片", fontsize=12)
    ax.grid(True, alpha=0.35)

    # 右：公式白话卡片
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_facecolor("#fffdf8")
    cards = [
        (0.4, 6.6, 9.2, 2.8, "单位四元数", "w² + x² + y² + z² = 1\n白话：四个数的「长度」必须是 1，才表示纯旋转。\n偏长了像掺了缩放；偏短了也不再是干净的旋转编码。", TEAL),
        (0.4, 3.4, 9.2, 2.8, "为什么要单位？", "三维旋转只有三个自由度。四个数多出一个，\n用「长度=1」把多出来的那一维钉死。\n工程里常每隔一段时间重新归一化，防止误差飘走。", WAVE),
        (0.4, 0.4, 9.2, 2.6, "读写习惯", "看见一组四元数，先瞄一眼范数是否接近 1。\n差很多 → 多半不是姿态，或数据坏了。", INK),
    ]
    for x, y, w, h, title, body, color in cards:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            facecolor="#fffdf8",
            edgecolor=color,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + 0.35, y + h - 0.45, title, ha="left", va="top", color=color, fontsize=12, fontweight="bold")
        ax.text(x + 0.35, y + h / 2 - 0.35, body, ha="left", va="center", color=MUTED, fontsize=10)

    fig.suptitle("单位四元数：四个数必须落在「半径 1」上", fontsize=13, color=INK, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch07_unit.png")


def fig_q_neg_q():
    """q 与 -q：数字相反，姿态相同。"""
    axis = (0.0, 0.0, 1.0)
    angle = 90.0
    q = quat_from_axis_angle(axis, angle)
    mq = -q

    fig = plt.figure(figsize=(9.4, 4.8))
    fig.patch.set_facecolor(PAPER)

    for i, (qq, title, edge) in enumerate(
        (
            (q, f"+q = ({q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f})", TEAL),
            (mq, f"−q = ({mq[0]:.3f}, {mq[1]:.3f}, {mq[2]:.3f}, {mq[3]:.3f})", WAVE),
        )
    ):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        setup_3d(ax, elev=24, azim=-60, lim=1.25)
        draw_world_axes(ax)
        # 两边都画同一轴角姿态（绕 z 转 90°）
        draw_axis_arrow(ax, axis, INK, "轴 n", length=1.15, lw=2.2)
        draw_angle_arc(ax, axis, angle, radius=0.7, color=edge)
        draw_body_triad(ax, axis, angle, scale=0.6)
        ax.set_title(title + "\n姿态：同一（绕 z 转 90°）", fontsize=11, color=edge, pad=8)

    fig.suptitle("q 与 −q：四个数差一个总号，朝向却一样", fontsize=13, color=INK, y=0.98)
    fig.text(
        0.5,
        0.02,
        "像同一扇门：「推开 90°」和「反着记成 −q」描述的是同一扇门的开合。插值 / 跟踪时要处理符号连续（第 10 篇）。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    save_fig(fig, "ch07_q_neg_q.png")


def fig_axis_angle_bridge():
    """轴角 ↔ 四元数对照。"""
    axis = normalize((1.0, 1.0, 0.0))
    angle = 120.0
    q = quat_from_axis_angle(axis, angle)

    fig = plt.figure(figsize=(9.6, 5.0))
    fig.patch.set_facecolor(PAPER)

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax, elev=20, azim=-45, lim=1.3)
    draw_world_axes(ax)
    draw_axis_arrow(ax, axis, WAVE, "轴 n", length=1.2, lw=2.6)
    draw_angle_arc(ax, axis, angle, radius=0.75, color=TEAL)
    draw_body_triad(ax, axis, angle, scale=0.5)
    ax.set_title(
        f"轴角：n≈({axis[0]:.2f},{axis[1]:.2f},{axis[2]:.2f})\nθ = {angle:g}°",
        fontsize=11,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_facecolor("#fffdf8")

    ax2.text(5.0, 9.3, "翻译公式（记半角！）", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax2.text(
        5.0,
        8.35,
        r"$q = (\cos(\theta/2),\ \hat{n}\sin(\theta/2))$",
        ha="center",
        fontsize=14,
        color=WAVE,
    )

    rows = [
        (7.2, "w", f"cos(θ/2) = cos(60°) ≈ {q[0]:.3f}"),
        (5.7, "x", f"nx * sin(θ/2) ≈ {q[1]:.3f}"),
        (4.2, "y", f"ny * sin(θ/2) ≈ {q[2]:.3f}"),
        (2.7, "z", f"nz * sin(θ/2) ≈ {q[3]:.3f}"),
    ]
    for y, name, text in rows:
        ax2.add_patch(
            FancyBboxPatch(
                (1.0, y - 0.55),
                8.0,
                1.15,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor="#fffdf8",
                edgecolor=TEAL if name != "w" else WAVE,
                linewidth=1.6,
            )
        )
        ax2.text(1.55, y, name, ha="left", va="center", fontsize=16, color=WAVE if name == "w" else TEAL, fontweight="bold")
        ax2.text(3.0, y, text, ha="left", va="center", fontsize=11, color=INK)

    ax2.text(
        5.0,
        1.1,
        "白话：角先砍成一半塞进余弦 / 正弦；\n正弦再乘到单位轴的三个分量上。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )

    fig.suptitle("轴角是桥：一根轴 + 一个角 <-> 四个数", fontsize=13, color=INK, y=0.98)
    fig.tight_layout(rect=[0, 0.0, 1, 0.95])
    save_fig(fig, "ch07_axis_angle_bridge.png")


def fig_encoding_first():
    """别当神秘代数：先当编码。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    ax.text(6.0, 6.4, "先当编码，别当「神秘代数」", ha="center", fontsize=14, color=INK, fontweight="bold")

    items = [
        (0.5, 3.5, 3.4, 2.4, "本篇要会的", "四个格子含义\n单位长度\nq 与 −q 同姿态\n和轴角互译", TEAL),
        (4.3, 3.5, 3.4, 2.4, "先别深挖的", "四元数乘法表\ni²=j²=k²=ijk=−1\n完整代数公理", MUTED),
        (8.1, 3.5, 3.4, 2.4, "下一篇才做的", "用 q v q^(-1)\n转一个向量\n和矩阵对照", WAVE),
    ]
    for x, y, w, h, title, body, color in items:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor="#fffdf8",
            edgecolor=color,
            linewidth=2.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.4, title, ha="center", va="top", color=color, fontsize=12, fontweight="bold")
        ax.text(x + w / 2, y + 0.95, body, ha="center", va="center", color=INK, fontsize=11)

    ax.text(
        6.0,
        2.4,
        "类比：你用邮政编码找地方，不必先把抽象代数读完。\n四元数在工程里首先是一种「姿态文件格式」。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    ax.text(
        6.0,
        0.9,
        "库差异提醒：有的 API 用 (x,y,z,w) 标量在后。读文档时先确认分量顺序；本专题正文一律 (w,x,y,z)。",
        ha="center",
        fontsize=10,
        color=INK,
        wrap=True,
    )
    ax.set_title("学习顺序：编码 → 用法 →（可选）代数", fontsize=13, pad=8)
    save_fig(fig, "ch07_encoding_first.png")


def fig_my_quat():
    """只跟随「改这里」。"""
    axis = normalize(MY_AXIS)
    angle = float(MY_ANGLE_DEG)
    q = quat_from_axis_angle(axis, angle)
    if MY_FLIP_SIGN:
        q = -q
    nrm = quat_norm(q)
    axis_back, angle_back = axis_angle_from_quat(q)

    fig = plt.figure(figsize=(9.2, 4.8))
    fig.patch.set_facecolor(PAPER)

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax, elev=22, azim=-55, lim=1.3)
    draw_world_axes(ax)
    draw_axis_arrow(ax, axis, WAVE, "轴 n", length=1.18, lw=2.5)
    # 画图用原始角（翻转符号不改姿态）
    draw_angle_arc(ax, axis, angle, radius=0.72, color=TEAL)
    draw_body_triad(ax, axis, angle, scale=0.55)
    sign_note = "（已取 -q）" if MY_FLIP_SIGN else ""
    axis_txt = "(" + ", ".join(f"{c:.3f}" for c in axis) + ")"
    ax.set_title(
        f"改这里：轴={axis_txt}  θ={angle:g}°{sign_note}",
        fontsize=11,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_facecolor("#fffdf8")
    ax2.text(5.0, 9.2, "编码读数", ha="center", fontsize=13, color=INK, fontweight="bold")
    lines = [
        f"q = ({q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, {q[3]:+.4f})",
        f"‖q‖ ≈ {nrm:.6f}　（应为 1）",
        f"反解轴角：n≈({axis_back[0]:.3f},{axis_back[1]:.3f},{axis_back[2]:.3f})",
        f"反解角 ≈ {angle_back:.2f}°",
        "翻转 MY_FLIP_SIGN 只改数字符号，不改左边姿态。",
    ]
    y = 7.6
    for line in lines:
        ax2.text(0.6, y, line, ha="left", va="center", fontsize=11, color=INK if "‖" not in line else TEAL)
        y -= 1.15

    fig.suptitle("改这里 · 你的轴角 <-> 四元数", fontsize=13, color=INK, y=0.98)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    save_fig(fig, "ch07_my_quat.png")


def self_check():
    """锁住 (w,x,y,z)、单位范数、q~-q、轴角互译。"""
    # 单位元
    q0 = quat_from_axis_angle((0, 0, 1), 0.0)
    assert np.allclose(q0, (1.0, 0.0, 0.0, 0.0), atol=1e-10), q0
    assert abs(quat_norm(q0) - 1.0) < 1e-10

    # 绕 z 转 90°
    q = quat_from_axis_angle((0, 0, 1), 90.0)
    s2 = np.sqrt(2) / 2
    assert np.allclose(q, (s2, 0.0, 0.0, s2), atol=1e-10), q
    assert abs(quat_norm(q) - 1.0) < 1e-10

    # q 与 -q：反解轴角应一致（axis_angle_from_quat 会选 w≥0）
    axis_a, ang_a = axis_angle_from_quat(q)
    axis_b, ang_b = axis_angle_from_quat(-q)
    assert np.allclose(axis_a, axis_b, atol=1e-10)
    assert abs(ang_a - ang_b) < 1e-8
    assert abs(ang_a - 90.0) < 1e-6

    # 绕 x 转 180°：q = (0, 1, 0, 0)
    qx = quat_from_axis_angle((1, 0, 0), 180.0)
    assert np.allclose(qx, (0.0, 1.0, 0.0, 0.0), atol=1e-10), qx

    # 任意轴应单位、往返
    axis = normalize((1.0, 2.0, -3.0))
    q2 = quat_from_axis_angle(axis, 37.5)
    assert abs(quat_norm(q2) - 1.0) < 1e-10
    axis_r, ang_r = axis_angle_from_quat(q2)
    assert np.allclose(axis_r, axis, atol=1e-8)
    assert abs(ang_r - 37.5) < 1e-6

    # 「改这里」可算
    q_my = quat_from_axis_angle(MY_AXIS, MY_ANGLE_DEG)
    if MY_FLIP_SIGN:
        q_my = -q_my
    assert abs(quat_norm(q_my) - 1.0) < 1e-10
    _ = axis_angle_from_quat(q_my)

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_four_slots()
    fig_unit_constraint()
    fig_q_neg_q()
    fig_axis_angle_bridge()
    fig_encoding_first()
    fig_my_quat()
    self_check()


if __name__ == "__main__":
    main()
