"""第 10 篇：插值与连续——SLERP 与符号。

在「四元数与欧拉角」文件夹里运行：

    .venv\\Scripts\\python code\\ch10_slerp.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch10_my_slerp.png；课文对照图按固定参数重画。

约定（与全专题一致）：
- 分量顺序 (w, x, y, z)，标量在前。
- 单位四元数；主动旋转、右手系。
- q 与 -q 同姿态；插值前若点积 < 0，先翻目标符号走短弧。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch10_my_slerp.png。课文对照图不看这几个数。
# 两端用轴角指定；t 是插值参数（0=起点，1=终点）。
MY_AXIS_A = (0.0, 0.0, 1.0)
MY_ANGLE_A_DEG = 0.0
MY_AXIS_B = (0.0, 0.0, 1.0)
MY_ANGLE_B_DEG = 120.0
MY_T = 0.4  # 在 0～1 之间看中间姿态
MY_FLIP_B = False  # True：故意把终点写成 -q，看符号处理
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


def q_dot(a, b):
    return float(np.dot(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def axis_angle_to_quat(axis, angle_deg):
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15:
        raise ValueError("旋转轴不能为零向量")
    axis = axis / n
    half = np.deg2rad(angle_deg) * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), *(axis * s)], dtype=float)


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


def ensure_short_arc(q0, q1):
    """若点积 < 0，翻 q1 符号，保证走短弧。返回 (q1_adj, flipped)。"""
    q0 = q_normalize(q0)
    q1 = q_normalize(q1)
    if q_dot(q0, q1) < 0.0:
        return -q1, True
    return q1, False


def slerp(q0, q1, t, fix_sign=True):
    """球面线性插值。t∈[0,1]。默认先做短弧符号修正。"""
    q0 = q_normalize(q0)
    q1 = q_normalize(q1)
    if fix_sign:
        q1, _ = ensure_short_arc(q0, q1)
    dot = np.clip(q_dot(q0, q1), -1.0, 1.0)
    if dot > 0.9995:
        # 几乎同向：退化为归一化线性插值，避免 sinΩ≈0
        out = q0 + t * (q1 - q0)
        return q_normalize(out)
    omega = np.arccos(dot)
    so = np.sin(omega)
    a = np.sin((1.0 - t) * omega) / so
    b = np.sin(t * omega) / so
    return a * q0 + b * q1


def nlerp(q0, q1, t, fix_sign=True):
    """线性插值后再归一（弦上走，再拉回球面）。"""
    q0 = q_normalize(q0)
    q1 = q_normalize(q1)
    if fix_sign:
        q1, _ = ensure_short_arc(q0, q1)
    return q_normalize(q0 + t * (q1 - q0))


def euler_zyx_to_matrix(yaw_deg, pitch_deg, roll_deg):
    """ZYX：先 yaw(Z)，再 pitch(Y)，再 roll(X)。主动旋转。"""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    return Rx @ Ry @ Rz


def lerp3(a, b, t):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (1.0 - t) * a + t * b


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


def draw_frame(ax, R, scale=0.85, alpha=1.0, labels=True):
    """画姿态坐标架：列是体轴。"""
    colors = (WAVE, TEAL, INK)
    names = ("X", "Y", "Z")
    for i in range(3):
        v = R[:, i] * scale
        ax.quiver(
            0, 0, 0, *v,
            color=colors[i],
            arrow_length_ratio=0.14,
            linewidth=2.2,
            alpha=alpha,
            normalize=False,
        )
        if labels:
            ax.text(*(v * 1.12), f" {names[i]}", color=colors[i], fontsize=10)


# ---------- 课文图 ----------


def fig_euler_lerp_bad():
    """图 10-1：直接 lerp 三个欧拉角，中间姿态走歪。"""
    e0 = np.array([0.0, 0.0, 0.0])  # yaw, pitch, roll
    e1 = np.array([120.0, 0.0, 0.0])
    # 另一组：含俯仰，更难看
    e0b = np.array([0.0, 10.0, 0.0])
    e1b = np.array([0.0, 80.0, 170.0])

    ts = np.linspace(0, 1, 9)
    fig = plt.figure(figsize=(10.4, 4.8))

    # 左：纯 yaw 的 lerp 其实还行，但旁注「只是碰巧」
    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    setup_3d(ax0, elev=24, azim=-55, lim=1.25)
    draw_world_axes(ax0, length=1.05, alpha=0.3)
    tip_path = []
    for t in ts:
        e = lerp3(e0, e1, t)
        R = euler_zyx_to_matrix(*e)
        tip = R @ np.array([1.0, 0.0, 0.0])
        tip_path.append(tip)
        a = 0.25 + 0.75 * t
        draw_frame(ax0, R, scale=0.55, alpha=a, labels=(t in (0.0, 1.0)))
    tip_path = np.array(tip_path)
    ax0.plot(tip_path[:, 0], tip_path[:, 1], tip_path[:, 2], color=WAVE, lw=2.0)
    ax0.set_title("纯偏航 0°→120°：lerp 碰巧还像圆弧", fontsize=11, pad=8)

    # 右：俯仰+滚转，lerp 路径发飘
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    setup_3d(ax1, elev=18, azim=-40, lim=1.25)
    draw_world_axes(ax1, length=1.05, alpha=0.3)
    tip_bad = []
    tip_good = []
    for t in ts:
        e = lerp3(e0b, e1b, t)
        R = euler_zyx_to_matrix(*e)
        tip_bad.append(R @ np.array([1.0, 0.0, 0.0]))
        a = 0.2 + 0.8 * t
        ax1.quiver(
            0, 0, 0, *(R[:, 0] * 0.7),
            color=WAVE, arrow_length_ratio=0.12, linewidth=1.6, alpha=a, normalize=False,
        )
    # 对照：两端姿态用「轴角绕固定轴」的均匀扫过（示意「匀速转」）
    # 取起点、终点矩阵对应的体 x 轴，在球面上画大圆弧作「想要的」短路径直觉
    R0 = euler_zyx_to_matrix(*e0b)
    R1 = euler_zyx_to_matrix(*e1b)
    v0 = R0 @ np.array([1.0, 0.0, 0.0])
    v1 = R1 @ np.array([1.0, 0.0, 0.0])
    v0n, v1n = v0 / np.linalg.norm(v0), v1 / np.linalg.norm(v1)
    # 球面短弧
    d = np.clip(np.dot(v0n, v1n), -1, 1)
    om = np.arccos(d)
    for t in ts:
        if om < 1e-8:
            v = v0n
        else:
            v = (np.sin((1 - t) * om) * v0n + np.sin(t * om) * v1n) / np.sin(om)
        tip_good.append(v)
    tip_bad = np.array(tip_bad)
    tip_good = np.array(tip_good)
    ax1.plot(tip_bad[:, 0], tip_bad[:, 1], tip_bad[:, 2], color=WAVE, lw=2.2, label="欧拉 lerp")
    ax1.plot(
        tip_good[:, 0], tip_good[:, 1], tip_good[:, 2],
        color=TEAL, lw=2.2, ls="--", label="球面上短弧直觉",
    )
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title("俯仰+滚转混着 lerp：体轴尖端走歪", fontsize=11, pad=8)

    fig.suptitle("不要直接对三个欧拉角做线性插值", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch10_euler_lerp.png")


def fig_sphere_arc():
    """图 10-2：球面短弧 vs 弦（二维示意）。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6))

    # 左：单位圆上两点，大圆弧 vs 弦
    ax = axes[0]
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    circ = Circle((0, 0), 1.0, fill=False, edgecolor=INK, lw=1.6)
    ax.add_patch(circ)
    ang0, ang1 = np.deg2rad(20), np.deg2rad(130)
    p0 = np.array([np.cos(ang0), np.sin(ang0)])
    p1 = np.array([np.cos(ang1), np.sin(ang1)])
    # 圆弧
    arc_a = np.linspace(ang0, ang1, 60)
    ax.plot(np.cos(arc_a), np.sin(arc_a), color=TEAL, lw=2.8, label="大圆弧 = 匀速转向")
    # 弦
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=WAVE, lw=2.2, ls="--", label="弦 = 直接 lerp")
    # 弦上中点再归一
    mid = 0.5 * (p0 + p1)
    mid_n = mid / np.linalg.norm(mid)
    ax.scatter(*p0, color=TEAL, s=60, zorder=5)
    ax.scatter(*p1, color=WAVE, s=60, zorder=5)
    ax.scatter(*mid, color=WAVE, s=40, marker="x", zorder=5)
    ax.scatter(*mid_n, color=INK, s=40, zorder=5)
    ax.annotate("弦中点", xy=mid, xytext=(-0.2, -0.55),
                fontsize=9, color=WAVE,
                arrowprops=dict(arrowstyle="->", color=WAVE, lw=1))
    ax.annotate("拉回球面", xy=mid_n, xytext=(0.35, -0.85),
                fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.text(*p0 * 1.18, "q0", color=TEAL, fontsize=12, fontweight="bold", ha="center")
    ax.text(*p1 * 1.18, "q1", color=WAVE, fontsize=12, fontweight="bold", ha="center")
    ax.axhline(0, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("二维类比：球面上的最短路", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # 右：说明卡片
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")

    def box(x, y, w, h, text, fc, fs=11):
        r = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.1",
            linewidth=1.4, edgecolor=INK, facecolor=fc,
        )
        ax2.add_patch(r)
        ax2.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                 fontsize=fs, color=INK)

    box(0.5, 7.6, 9.0, 1.6, "单位四元数住在 4D 单位球面上", "#d7ebe8", 13)
    box(0.5, 5.4, 9.0, 1.6, "SLERP = 沿大圆弧匀速走（角速率恒定）", "#f3e2d8", 12)
    box(0.5, 3.2, 9.0, 1.6, "直接 lerp 四个分量 = 穿弦；长度会变短", PAPER, 12)
    box(0.5, 1.0, 9.0, 1.6, "NLERP = 弦上走再归一：近似，两端附近够用", PAPER, 12)
    ax2.set_title("记住：插值要在「球」上滑，别穿球心", fontsize=12, pad=8)

    fig.suptitle("球面线性插值的几何直觉", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch10_sphere_arc.png")


def fig_slerp_vs_lerp():
    """图 10-3：SLERP 与未归一 lerp、NLERP 的角速度对比。"""
    q0 = axis_angle_to_quat((0, 0, 1), 0.0)
    q1 = axis_angle_to_quat((0, 0, 1), 140.0)

    ts = np.linspace(0, 1, 21)
    # 绕 z 的姿态可用 w,z 平面投影成 2D
    def to_wz(q):
        return np.array([q[0], q[3]])

    slerp_pts = np.array([to_wz(slerp(q0, q1, t)) for t in ts])
    # 未归一线性
    raw = []
    for t in ts:
        q = (1 - t) * q0 + t * q1
        raw.append([q[0], q[3], np.linalg.norm(q)])
    raw = np.array(raw)
    nlerp_pts = np.array([to_wz(nlerp(q0, q1, t)) for t in ts])

    # 角速率：相邻姿态点积 → Δθ
    def ang_speed(qs):
        speeds = []
        for i in range(len(qs) - 1):
            d = np.clip(abs(q_dot(qs[i], qs[i + 1])), 0, 1)
            speeds.append(2 * np.arccos(d))  # 姿态角差（弧度）
        return np.array(speeds)

    qs_s = [slerp(q0, q1, t) for t in ts]
    qs_n = [nlerp(q0, q1, t) for t in ts]
    # 错误的：不翻号的远路（把 q1 取反后仍强制 fix_sign=False）
    q1_far = -q1
    qs_far = [slerp(q0, q1_far, t, fix_sign=False) for t in ts]

    fig = plt.figure(figsize=(10.4, 4.8))

    ax0 = fig.add_subplot(1, 2, 1)
    ax0.set_aspect("equal")
    ax0.set_xlim(-1.25, 1.25)
    ax0.set_ylim(-1.25, 1.25)
    circ = Circle((0, 0), 1.0, fill=False, edgecolor=INK, lw=1.4)
    ax0.add_patch(circ)
    ax0.plot(slerp_pts[:, 0], slerp_pts[:, 1], color=TEAL, lw=2.6, label="SLERP（弧）")
    ax0.plot(raw[:, 0], raw[:, 1], color=WAVE, lw=2.0, ls="--", label="lerp（弦，未归一）")
    ax0.plot(nlerp_pts[:, 0], nlerp_pts[:, 1], color=INK, lw=1.6, ls=":", label="NLERP（弦→归一）")
    ax0.scatter(*to_wz(q0), color=TEAL, s=70, zorder=5)
    ax0.scatter(*to_wz(q1), color=WAVE, s=70, zorder=5)
    ax0.text(to_wz(q0)[0] + 0.08, to_wz(q0)[1] + 0.08, "q0", color=TEAL, fontsize=11)
    ax0.text(to_wz(q1)[0] - 0.25, to_wz(q1)[1] + 0.08, "q1", color=WAVE, fontsize=11)
    ax0.set_xlabel("w")
    ax0.set_ylabel("z")
    ax0.set_title("绕 z 族：在 (w,z) 平面上看路径", fontsize=11)
    ax0.legend(loc="lower left", fontsize=9)
    ax0.grid(True, alpha=0.35)
    ax0.axhline(0, color=MUTED, lw=0.6)
    ax0.axvline(0, color=MUTED, lw=0.6)

    ax1 = fig.add_subplot(1, 2, 2)
    mid_t = 0.5 * (ts[:-1] + ts[1:])
    ax1.plot(mid_t, ang_speed(qs_s), color=TEAL, lw=2.4, label="SLERP 角步长")
    ax1.plot(mid_t, ang_speed(qs_n), color=INK, lw=1.8, ls="--", label="NLERP 角步长")
    ax1.plot(mid_t, ang_speed(qs_far), color=WAVE, lw=1.8, ls=":", label="未修符号的长弧")
    ax1.set_xlabel("插值参数 t")
    ax1.set_ylabel("相邻姿态角差（rad）")
    ax1.set_title("匀速吗？SLERP 最平；漏翻号会绕远", fontsize=11)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.35)

    fig.suptitle("SLERP：球面上匀速；漏翻符号会走长弧", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch10_slerp_vs_lerp.png")


def fig_sign_continuity():
    """图 10-4：跟踪时 q 翻号——不修 vs 先翻再插。"""
    # 模拟传感器：姿态几乎不变，但某一帧突然输出 -q
    q_true = axis_angle_to_quat((0.2, 0.5, 0.8), 55.0)
    frames = []
    signs = [1, 1, 1, -1, -1, 1, 1]  # 中间翻号
    for i, s in enumerate(signs):
        # 轻微漂移
        jitter = axis_angle_to_quat((0, 0, 1), 2.0 * i)
        # 简单组合：小偏航叠在真姿态上（仅示意）
        from_w = q_true.copy()
        # 用 slerp 从 identity 微移
        q_i = slerp(np.array([1.0, 0, 0, 0]), q_true, 0.85 + 0.02 * i)
        frames.append(s * q_i)

    fig = plt.figure(figsize=(10.4, 4.6))

    # 左：分量时间线（不修）
    ax0 = fig.add_subplot(1, 2, 1)
    xs = np.arange(len(frames))
    comps = np.array(frames)
    for i, name, c in zip(range(4), ("w", "x", "y", "z"), (WAVE, TEAL, INK, MUTED)):
        ax0.plot(xs, comps[:, i], "o-", color=c, lw=1.8, label=name)
    ax0.axvspan(2.5, 4.5, color=WAVE, alpha=0.12)
    ax0.set_xlabel("帧号")
    ax0.set_ylabel("分量值")
    ax0.set_title("原始日志：中间几帧整体翻号", fontsize=11)
    ax0.legend(ncol=4, fontsize=9, loc="lower right")
    ax0.grid(True, alpha=0.35)
    ax0.annotate(
        "看起来跳变很大\n其实是同一姿态的 −q",
        xy=(3, comps[3, 0]),
        xytext=(0.8, 0.55),
        fontsize=9,
        color=WAVE,
        arrowprops=dict(arrowstyle="->", color=WAVE),
    )

    # 右：修符号后 + 与前一帧点积
    ax1 = fig.add_subplot(1, 2, 2)
    fixed = [frames[0].copy()]
    for i in range(1, len(frames)):
        q_prev = fixed[-1]
        q_cur = frames[i].copy()
        if q_dot(q_prev, q_cur) < 0:
            q_cur = -q_cur
        fixed.append(q_cur)
    fixed = np.array(fixed)
    dots_raw = [1.0] + [q_dot(frames[i - 1], frames[i]) for i in range(1, len(frames))]
    dots_fix = [1.0] + [q_dot(fixed[i - 1], fixed[i]) for i in range(1, len(fixed))]
    ax1.plot(xs, dots_raw, "o--", color=WAVE, lw=2.0, label="未修：q_{k-1}·q_k")
    ax1.plot(xs, dots_fix, "s-", color=TEAL, lw=2.0, label="修后：短弧点积")
    ax1.axhline(0, color=MUTED, lw=1.0)
    ax1.set_xlabel("帧号")
    ax1.set_ylabel("与上一帧点积")
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_title("规则：点积 < 0 就乘 −1 再接着用", fontsize=11)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(True, alpha=0.35)
    ax1.text(
        0.5, -0.95,
        "点积接近 −1 = 数字上「对着干」，姿态却几乎一样",
        fontsize=9, color=MUTED,
    )

    fig.suptitle("跟踪连续：先接符号，再谈插值", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch10_sign_continuity.png")


def fig_my_slerp():
    """改这里：两端姿态 SLERP，画中间坐标架。"""
    q0 = axis_angle_to_quat(MY_AXIS_A, MY_ANGLE_A_DEG)
    q1 = axis_angle_to_quat(MY_AXIS_B, MY_ANGLE_B_DEG)
    if MY_FLIP_B:
        q1 = -q1
    q1_adj, flipped = ensure_short_arc(q0, q1)
    t = float(np.clip(MY_T, 0.0, 1.0))
    qt = slerp(q0, q1, t, fix_sign=True)
    R0, Rt, R1 = quat_to_matrix(q0), quat_to_matrix(qt), quat_to_matrix(q1_adj)

    fig = plt.figure(figsize=(7.4, 5.8))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    setup_3d(ax, elev=22, azim=-58, lim=1.35)
    draw_world_axes(ax, length=1.1, alpha=0.3)
    draw_frame(ax, R0, scale=0.7, alpha=0.45, labels=True)
    draw_frame(ax, Rt, scale=0.95, alpha=1.0, labels=True)
    draw_frame(ax, R1, scale=0.7, alpha=0.45, labels=False)

    # 体 x 轴尖端轨迹
    tips = []
    for u in np.linspace(0, 1, 25):
        Ru = quat_to_matrix(slerp(q0, q1, u, fix_sign=True))
        tips.append(Ru @ np.array([1.0, 0, 0]) * 0.95)
    tips = np.array(tips)
    ax.plot(tips[:, 0], tips[:, 1], tips[:, 2], color=WAVE, lw=2.0, ls=":")

    qs0 = ", ".join(f"{c:.3f}" for c in q0)
    qs1 = ", ".join(f"{c:.3f}" for c in q1)
    qst = ", ".join(f"{c:.3f}" for c in qt)
    flip_txt = "是" if flipped else "否"
    ax.set_title(
        f"改这里：t={t:g}  SLERP 短弧修正={flip_txt}\n"
        f"q0=({qs0})\nq1=({qs1}) → q(t)=({qst})",
        fontsize=10,
    )
    save_fig(fig, "ch10_my_slerp.png")


def self_check():
    """锁住本篇关键约定与数值例子。"""
    # 恒等
    q_id = np.array([1.0, 0, 0, 0])
    qz90 = axis_angle_to_quat((0, 0, 1), 90.0)
    assert np.allclose(slerp(q_id, qz90, 0.0), q_id, atol=1e-10)
    assert np.allclose(slerp(q_id, qz90, 1.0), qz90, atol=1e-10)

    # 半程：绕 z 转 45°
    q_mid = slerp(q_id, qz90, 0.5)
    q_expect = axis_angle_to_quat((0, 0, 1), 45.0)
    assert np.allclose(q_mid, q_expect, atol=1e-8) or np.allclose(q_mid, -q_expect, atol=1e-8)

    # 单位长度全程
    for t in np.linspace(0, 1, 11):
        q = slerp(q_id, qz90, t)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-10

    # 符号：q1 = -qz90 时，短弧修正后应与正号同一路径
    q_neg = -qz90
    q_pos_path = slerp(q_id, qz90, 0.3, fix_sign=True)
    q_neg_path = slerp(q_id, q_neg, 0.3, fix_sign=True)
    assert np.allclose(q_pos_path, q_neg_path, atol=1e-10)

    # 不修符号会走长弧：中间姿态与短弧差得很远
    q_long = slerp(q_id, q_neg, 0.5, fix_sign=False)
    q_short = slerp(q_id, q_neg, 0.5, fix_sign=True)
    assert abs(q_dot(q_long, q_short)) < 0.3  # 几乎反向 / 远离

    # 跟踪规则：点积 < 0 翻号
    a = qz90
    b = -qz90
    b2, flipped = ensure_short_arc(a, b)
    assert flipped and np.allclose(b2, a, atol=1e-10)

    # 「改这里」可跑
    qa = axis_angle_to_quat(MY_AXIS_A, MY_ANGLE_A_DEG)
    qb = axis_angle_to_quat(MY_AXIS_B, MY_ANGLE_B_DEG)
    if MY_FLIP_B:
        qb = -qb
    qt = slerp(qa, qb, float(np.clip(MY_T, 0, 1)), fix_sign=True)
    assert abs(np.linalg.norm(qt) - 1.0) < 1e-10

    print("自检通过")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_euler_lerp_bad()
    fig_sphere_arc()
    fig_slerp_vs_lerp()
    fig_sign_continuity()
    fig_my_slerp()
    self_check()


if __name__ == "__main__":
    main()
