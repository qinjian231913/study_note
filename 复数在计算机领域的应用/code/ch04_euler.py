"""第 4 篇：欧拉公式 —— e^{iθ} 就是转圈。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch04_euler.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch04_euler.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch04_my_euler.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch04_my_euler.png
MY_THETA_DEG = 60.0  # 角度（度）。公式里 θ 用弧度，图上按这个度画。
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=1.75):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实轴（横）")
    ax.set_ylabel("虚轴（纵）")


def draw_axes_labels(ax, lim=1.55):
    ax.text(lim * 0.92, 0.06, "Re", color=MUTED, fontsize=11)
    ax.text(0.06, lim * 0.92, "Im", color=MUTED, fontsize=11)


def draw_unit_circle(ax, color=MUTED, lw=1.4, ls=(0, (4, 3)), zorder=2):
    ax.add_patch(
        Circle(
            (0, 0),
            1.0,
            fill=False,
            edgecolor=color,
            lw=lw,
            ls=ls,
            zorder=zorder,
        )
    )


def euler(theta_rad: float) -> complex:
    return complex(np.cos(theta_rad), np.sin(theta_rad))


def plot_unit_circle():
    """图 4-1：单位圆上的 e^{iθ}，标出 θ=60° 的点。"""
    theta_deg = 60.0
    theta = np.deg2rad(theta_deg)
    z = euler(theta)

    fig, ax = plt.subplots(figsize=(7.2, 7.0), layout="constrained")
    setup_plane(ax, lim=1.85)
    draw_axes_labels(ax, lim=1.7)
    draw_unit_circle(ax)

    # 半径箭头
    ax.annotate(
        "",
        xy=(z.real, z.imag),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.4, mutation_scale=14),
        zorder=5,
    )
    ax.scatter(
        [z.real],
        [z.imag],
        s=70,
        color=WAVE,
        zorder=6,
        edgecolors="white",
        linewidths=0.9,
    )
    ax.text(
        z.real + 0.08,
        z.imag + 0.08,
        f"e^{{iθ}}\n≈ {z.real:.2f}{z.imag:+.2f}i",
        color=WAVE,
        fontsize=11,
        zorder=7,
    )

    # 角弧
    ax.add_patch(
        Arc(
            (0, 0),
            0.7,
            0.7,
            angle=0,
            theta1=0,
            theta2=theta_deg,
            color=TEAL,
            lw=2.0,
            zorder=4,
        )
    )
    mid = theta / 2
    ax.text(
        0.48 * np.cos(mid),
        0.48 * np.sin(mid),
        f"θ = {theta_deg:.0f}°",
        color=TEAL,
        fontsize=12,
    )

    # 标注单位长度
    ax.plot([1.0], [0.0], "o", color=TEAL, ms=6, zorder=5)
    ax.text(1.05, -0.18, "1", color=TEAL, fontsize=12)
    ax.text(
        -1.7,
        -1.65,
        "圆上每一点到原点距离 = 1\n所以叫「单位圆」",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("e^{iθ}：单位圆上、从正实轴逆时针转 θ 的那一点")
    save(fig, "ch04_unit_circle.png")


def plot_cos_sin():
    """图 4-2：e^{iθ} = cosθ + i sinθ，投影成实部 / 虚部。"""
    theta_deg = 50.0
    theta = np.deg2rad(theta_deg)
    z = euler(theta)
    c, s = z.real, z.imag

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=1.9)
    draw_axes_labels(ax, lim=1.75)
    draw_unit_circle(ax)

    # 半径
    ax.annotate(
        "",
        xy=(c, s),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.5, mutation_scale=14),
        zorder=5,
    )
    ax.scatter([c], [s], s=64, color=WAVE, zorder=6, edgecolors="white", linewidths=0.8)

    # 投影到实轴、虚轴
    ax.plot([c, c], [0, s], color=MUTED, lw=1.3, ls=(0, (3, 2)), zorder=3)
    ax.plot([0, c], [s, s], color=MUTED, lw=1.3, ls=(0, (3, 2)), zorder=3)
    ax.annotate(
        "",
        xy=(c, 0),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.0, mutation_scale=12),
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(0, s),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color="#8a5520", lw=2.0, mutation_scale=12),
        zorder=4,
    )
    ax.scatter([c], [0], s=36, color=TEAL, zorder=5, edgecolors="white", linewidths=0.6)
    ax.scatter([0], [s], s=36, color="#8a5520", zorder=5, edgecolors="white", linewidths=0.6)

    ax.text(c / 2, -0.22, "cos θ（实部）", color=TEAL, fontsize=11, ha="center")
    ax.text(-0.55, s / 2, "sin θ\n（虚部）", color="#8a5520", fontsize=11, va="center")
    ax.text(c + 0.06, s + 0.08, "e^{iθ}", color=WAVE, fontsize=13)

    ax.add_patch(
        Arc((0, 0), 0.62, 0.62, angle=0, theta1=0, theta2=theta_deg, color=TEAL, lw=1.8)
    )
    ax.text(0.42 * np.cos(theta / 2), 0.42 * np.sin(theta / 2), f"{theta_deg:.0f}°", color=TEAL, fontsize=11)

    ax.text(
        -1.75,
        -1.7,
        "横着走 cosθ，竖着走 sinθ\n合起来就是圆上那一点",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("欧拉公式：e^{iθ} = cos θ + i sin θ")
    save(fig, "ch04_cos_sin.png")


def plot_special_angles():
    """图 4-3：几个好记的特殊角。"""
    angles = [
        (0, "e^{i·0} = 1", (1.12, -0.12)),
        (90, "e^{iπ/2} = i", (0.08, 1.12)),
        (180, "e^{iπ} = −1", (-1.55, -0.12)),
        (270, "e^{i 3π/2} = −i", (0.08, -1.35)),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=1.95)
    draw_axes_labels(ax, lim=1.8)
    draw_unit_circle(ax, lw=1.6)

    colors = [WAVE, TEAL, "#8a5520", MUTED]
    for (deg, label, offset), color in zip(angles, colors):
        th = np.deg2rad(deg)
        z = euler(th)
        ax.annotate(
            "",
            xy=(z.real, z.imag),
            xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.1, mutation_scale=13),
            zorder=4,
        )
        ax.scatter(
            [z.real],
            [z.imag],
            s=58,
            color=color,
            zorder=5,
            edgecolors="white",
            linewidths=0.7,
        )
        ax.text(offset[0], offset[1], label, color=color, fontsize=11)

    # 角弧示意：0 → 90
    ax.add_patch(
        Arc((0, 0), 0.55, 0.55, angle=0, theta1=0, theta2=90, color=TEAL, lw=1.5, ls=(0, (3, 2)))
    )
    ax.text(0.28, 0.28, "+90°", color=TEAL, fontsize=10)

    ax.text(
        -1.8,
        -1.8,
        "转半圈（180° = π 弧度）落到 −1\n这就是常说的 e^{iπ} + 1 = 0 的几何意思",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("四个好记的位置：1、i、−1、−i")
    save(fig, "ch04_special_angles.png")


def plot_as_button():
    """图 4-4：e^{iθ} 当旋转按钮——乘到任意点 z 上就转 θ。"""
    theta_deg = 45.0
    theta = np.deg2rad(theta_deg)
    z = 1.4 + 0.5j
    rot = euler(theta)
    zp = rot * z

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    lim = 2.6
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)
    draw_unit_circle(ax, color="#c9bba6", lw=1.2)

    # 单位旋转因子
    ax.annotate(
        "",
        xy=(rot.real, rot.imag),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.0, mutation_scale=12),
        zorder=4,
    )
    ax.scatter([rot.real], [rot.imag], s=42, color=TEAL, zorder=5, edgecolors="white", linewidths=0.6)
    ax.text(rot.real + 0.08, rot.imag + 0.08, "按钮 e^{iθ}\n（模长=1）", color=TEAL, fontsize=11)

    # z 与 z'
    ax.annotate(
        "",
        xy=(z.real, z.imag),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2.0, mutation_scale=13),
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(zp.real, zp.imag),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.5, mutation_scale=14),
        zorder=5,
    )
    ax.scatter([z.real], [z.imag], s=48, color=MUTED, zorder=6, edgecolors="white", linewidths=0.6)
    ax.scatter([zp.real], [zp.imag], s=56, color=WAVE, zorder=6, edgecolors="white", linewidths=0.7)
    ax.text(z.real + 0.08, z.imag - 0.22, "原来的 z", color=MUTED, fontsize=11)
    ax.text(zp.real + 0.08, zp.imag + 0.08, "z′ = e^{iθ} · z", color=WAVE, fontsize=12)

    # 旋转弧：从 arg(z) 到 arg(z')
    r_arc = 0.95
    a0 = np.rad2deg(np.angle(z))
    a1 = np.rad2deg(np.angle(zp))
    if a1 < a0:
        a1 += 360.0
    ax.add_patch(
        Arc(
            (0, 0),
            2 * r_arc,
            2 * r_arc,
            angle=0,
            theta1=a0,
            theta2=a1,
            color=WAVE,
            lw=1.8,
            ls=(0, (4, 2)),
            zorder=3,
        )
    )
    mid = np.deg2rad((a0 + a1) / 2)
    ax.text(
        r_arc * np.cos(mid) * 1.12,
        r_arc * np.sin(mid) * 1.12,
        f"+{theta_deg:.0f}°",
        color=WAVE,
        fontsize=12,
    )

    ax.text(
        -2.4,
        -2.4,
        "按钮自己在单位圆上；乘到 z 上\n只转角度，不改 |z| 的长度",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("把 e^{iθ} 当「旋转按钮」：下一篇会专门练乘法")
    save(fig, "ch04_as_button.png")


def plot_mine():
    """「改这里」只影响这一张。"""
    theta_deg = float(MY_THETA_DEG)
    # 归一到常见展示范围，但允许任意实数角度
    theta = np.deg2rad(theta_deg)
    z = euler(theta)
    # 展示用：把角度折到 (−180, 180] 便于读
    shown = ((theta_deg + 180) % 360) - 180

    fig, ax = plt.subplots(figsize=(7.2, 7.0), layout="constrained")
    setup_plane(ax, lim=1.9)
    draw_axes_labels(ax, lim=1.75)
    draw_unit_circle(ax)

    ax.annotate(
        "",
        xy=(z.real, z.imag),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.5, mutation_scale=14),
        zorder=5,
    )
    ax.scatter(
        [z.real],
        [z.imag],
        s=70,
        color=WAVE,
        zorder=6,
        edgecolors="white",
        linewidths=0.9,
    )
    ax.plot([z.real, z.real], [0, z.imag], color=MUTED, lw=1.2, ls=(0, (3, 2)))
    ax.plot([0, z.real], [z.imag, z.imag], color=MUTED, lw=1.2, ls=(0, (3, 2)))
    ax.scatter([z.real], [0], s=32, color=TEAL, zorder=5)
    ax.scatter([0], [z.imag], s=32, color="#8a5520", zorder=5)

    # 角弧：从 0 画到折到 (-180,180] 的角（负角顺时针）
    if shown >= 0:
        ax.add_patch(
            Arc((0, 0), 0.7, 0.7, angle=0, theta1=0, theta2=shown, color=TEAL, lw=2.0)
        )
    else:
        ax.add_patch(
            Arc((0, 0), 0.7, 0.7, angle=0, theta1=shown, theta2=0, color=TEAL, lw=2.0)
        )

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.62,
        0.18,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    ax.text(
        0.04,
        0.11,
        f"MY_THETA_DEG = {theta_deg:g}°\n"
        f"e^{{iθ}} ≈ {z.real:.4f}{z.imag:+.4f}i\n"
        f"cos≈{z.real:.4f}，sin≈{z.imag:.4f}",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title(f"你的角度：θ = {theta_deg:g}°（图上折到 {shown:.1f}°）")
    save(fig, "ch04_my_euler.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # e^{i·0} = 1
    if abs(euler(0) - 1) > 1e-12:
        raise SystemExit(f"自检失败：e^{{i·0}} 应为 1，得到 {euler(0)}")
    # e^{iπ/2} = i
    if abs(euler(np.pi / 2) - 1j) > 1e-12:
        raise SystemExit(f"自检失败：e^{{iπ/2}} 应为 i，得到 {euler(np.pi / 2)}")
    # e^{iπ} = -1
    if abs(euler(np.pi) - (-1)) > 1e-12:
        raise SystemExit(f"自检失败：e^{{iπ}} 应为 −1，得到 {euler(np.pi)}")
    # e^{i 3π/2} = -i
    if abs(euler(3 * np.pi / 2) - (-1j)) > 1e-12:
        raise SystemExit(f"自检失败：e^{{i 3π/2}} 应为 −i，得到 {euler(3 * np.pi / 2)}")
    # 模长恒为 1
    for deg in (15, 60, 120, 200, -45):
        z = euler(np.deg2rad(deg))
        if abs(abs(z) - 1.0) > 1e-12:
            raise SystemExit(f"自检失败：|e^{{iθ}}| 在 {deg}° 时不是 1，得到 {abs(z)}")
    # cos + i sin
    th = np.deg2rad(37)
    z = euler(th)
    if abs(z.real - np.cos(th)) > 1e-12 or abs(z.imag - np.sin(th)) > 1e-12:
        raise SystemExit("自检失败：e^{iθ} 应等于 cosθ + i sinθ")
    # 旋转按钮：乘单位复数不改模长
    z0 = 2 + 1j
    zp = euler(np.deg2rad(30)) * z0
    if abs(abs(zp) - abs(z0)) > 1e-12:
        raise SystemExit("自检失败：乘 e^{iθ} 应保持 |z| 不变")
    # 「改这里」可算
    _ = float(MY_THETA_DEG)
    _ = euler(np.deg2rad(MY_THETA_DEG))
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_unit_circle()
    plot_cos_sin()
    plot_special_angles()
    plot_as_button()
    plot_mine()
    print("课文对照图：ch04_unit_circle.png、ch04_cos_sin.png、ch04_special_angles.png、ch04_as_button.png")
    print("你的图：ch04_my_euler.png（只跟随文件顶部的 MY_THETA_DEG）")


if __name__ == "__main__":
    main()
