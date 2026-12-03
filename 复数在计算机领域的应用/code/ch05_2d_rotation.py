"""第 5 篇：二维旋转——乘一个单位复数。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch05_2d_rotation.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch05_2d_rotation.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch05_my_rotate.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch05_my_rotate.png
MY_THETA_DEG = 60.0  # 逆时针为正（度）
MY_POINT = (2.0, 0.5)  # 转前的点 z = x + yi，写成 (x, y)
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def as_c(pair) -> complex:
    a, b = pair
    return complex(float(a), float(b))


def parts(z: complex):
    return float(z.real), float(z.imag)


def unit_rot(theta_rad: float) -> complex:
    """单位复数 e^{iθ}。"""
    return complex(np.cos(theta_rad), np.sin(theta_rad))


def rotate_complex(z: complex, theta_rad: float) -> complex:
    return unit_rot(theta_rad) * z


def rot_matrix(theta_rad: float) -> np.ndarray:
    c = float(np.cos(theta_rad))
    s = float(np.sin(theta_rad))
    return np.array([[c, -s], [s, c]], dtype=float)


def apply_matrix(point, theta_rad: float) -> np.ndarray:
    p = np.asarray(point, dtype=float).reshape(2)
    return rot_matrix(theta_rad) @ p


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=3.2):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实轴 a（横）")
    ax.set_ylabel("虚轴 b（纵）")


def draw_axes_labels(ax, lim=3.0):
    ax.text(lim * 0.92, 0.12, "Re", color=MUTED, fontsize=11)
    ax.text(0.12, lim * 0.92, "Im", color=MUTED, fontsize=11)


def draw_arrow(ax, z, color, label, lw=2.2, zorder=4, offset=(0.12, 0.12)):
    x, y = parts(z)
    ax.annotate(
        "",
        xy=(x, y),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
        zorder=zorder,
    )
    ax.scatter([x], [y], s=42, color=color, zorder=zorder + 1, edgecolors="white", linewidths=0.7)
    ax.text(x + offset[0], y + offset[1], label, color=color, fontsize=11, zorder=zorder + 2)


def draw_arc_ccw(ax, r, theta1_deg, theta2_deg, color=TEAL, lw=1.6):
    """从 theta1 画到 theta2（度），按逆时针弧。"""
    arc = Arc(
        (0, 0),
        2 * r,
        2 * r,
        angle=0,
        theta1=theta1_deg,
        theta2=theta2_deg,
        color=color,
        lw=lw,
        ls=(0, (4, 3)),
        zorder=2,
    )
    ax.add_patch(arc)


def plot_unit_rotate():
    """图 5-1：乘单位复数 = 绕原点转 θ，长度不变。"""
    theta_deg = 55.0
    theta = np.deg2rad(theta_deg)
    z = 2.0 + 0.0j
    zp = rotate_complex(z, theta)
    u = unit_rot(theta)

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=3.0)
    draw_axes_labels(ax, lim=2.8)

    # 单位圆
    circ = plt.Circle((0, 0), 1.0, fill=False, color=TEAL, lw=1.3, ls=(0, (3, 3)), zorder=2)
    ax.add_patch(circ)
    ax.text(0.72, -0.35, "单位圆", color=TEAL, fontsize=10)

    # e^{iθ} 落在单位圆上
    draw_arrow(ax, u, TEAL, r"$e^{i\theta}$", lw=1.8, offset=(0.08, 0.14))

    # 转前 / 转后
    draw_arrow(ax, z, MUTED, "z（转前）", lw=1.9, offset=(0.1, -0.28))
    draw_arrow(ax, zp, WAVE, "z′ = e^{iθ} z", lw=2.4, offset=(0.1, 0.12))

    # 转过的弧（沿 |z| 半径）
    draw_arc_ccw(ax, abs(z), 0.0, theta_deg, color=TEAL, lw=1.7)
    mid = theta / 2
    tip = abs(z) * np.array([np.cos(mid), np.sin(mid)])
    tang = np.array([-np.sin(mid), np.cos(mid)]) * 0.32
    ax.annotate(
        "",
        xy=tip + tang * 0.2,
        xytext=tip - tang * 0.55,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=12),
        zorder=3,
    )
    ax.text(1.15, 1.35, f"θ = {theta_deg:.0f}°\n逆时针", color=TEAL, fontsize=11, ha="center")

    ax.set_title("乘单位复数：只转角，不改长度")
    save(fig, "ch05_unit_rotate.png")


def plot_ccw_positive():
    """图 5-2：正角 = 逆时针；+90° 与 −90° 对照。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), layout="constrained")

    # 左：+90°
    ax = axes[0]
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax, lim=2.4)
    z = 1.6 + 0.0j
    zp = rotate_complex(z, np.pi / 2)
    draw_arrow(ax, z, MUTED, "z = 1.6", lw=1.8, offset=(0.08, -0.28))
    draw_arrow(ax, zp, WAVE, "z′ = i·z", lw=2.3, offset=(0.1, 0.1))
    draw_arc_ccw(ax, 1.6, 0, 90, color=TEAL, lw=1.6)
    mid = np.pi / 4
    tip = 1.6 * np.array([np.cos(mid), np.sin(mid)])
    tang = np.array([-np.sin(mid), np.cos(mid)]) * 0.28
    ax.annotate(
        "",
        xy=tip + tang * 0.15,
        xytext=tip - tang * 0.5,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3, mutation_scale=11),
        zorder=3,
    )
    ax.text(0.55, 0.95, "+90°\n逆时针", color=TEAL, fontsize=12, ha="center")
    ax.set_title("正角：θ = +90°")

    # 右：−90°
    ax = axes[1]
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax, lim=2.4)
    zm = rotate_complex(z, -np.pi / 2)
    draw_arrow(ax, z, MUTED, "z = 1.6", lw=1.8, offset=(0.08, 0.12))
    draw_arrow(ax, zm, WAVE, "z′ = (−i)·z", lw=2.3, offset=(0.1, -0.32))
    # 顺时针弧：从 0 画到 −90，用 theta1=-90, theta2=0
    arc = Arc(
        (0, 0),
        3.2,
        3.2,
        angle=0,
        theta1=-90,
        theta2=0,
        color=TEAL,
        lw=1.6,
        ls=(0, (4, 3)),
        zorder=2,
    )
    ax.add_patch(arc)
    mid = -np.pi / 4
    tip = 1.6 * np.array([np.cos(mid), np.sin(mid)])
    tang = np.array([np.sin(mid), -np.cos(mid)]) * 0.28  # 顺时针切向
    ax.annotate(
        "",
        xy=tip + tang * 0.15,
        xytext=tip - tang * 0.5,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3, mutation_scale=11),
        zorder=3,
    )
    ax.text(0.55, -0.95, "−90°\n顺时针", color=TEAL, fontsize=12, ha="center")
    ax.set_title("负角：θ = −90°")

    save(fig, "ch05_ccw_positive.png")


def plot_matrix_vs_complex():
    """图 5-3：同一 θ 下，复数乘法与 2×2 矩阵得到同一点。"""
    theta_deg = 40.0
    theta = np.deg2rad(theta_deg)
    z = 1.8 + 0.9j
    zp_c = rotate_complex(z, theta)
    zp_m = apply_matrix((z.real, z.imag), theta)
    u = unit_rot(theta)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), layout="constrained")

    # 左：复数路径
    ax = axes[0]
    setup_plane(ax, lim=3.2)
    draw_axes_labels(ax, lim=3.0)
    draw_arrow(ax, z, MUTED, "z", lw=1.8, offset=(0.1, -0.28))
    draw_arrow(ax, zp_c, WAVE, "z′", lw=2.3, offset=(0.1, 0.1))
    draw_arrow(ax, u, TEAL, r"$e^{i\theta}$", lw=1.5, offset=(0.08, 0.12))
    draw_arc_ccw(ax, abs(z), np.rad2deg(np.angle(z)), np.rad2deg(np.angle(zp_c)), color=TEAL)
    ax.set_title("复数：z′ = e^{iθ} · z")

    # 右：矩阵路径 + 公式框
    ax = axes[1]
    setup_plane(ax, lim=3.2)
    draw_axes_labels(ax, lim=3.0)
    p0 = np.array([z.real, z.imag])
    draw_arrow(ax, z, MUTED, "p", lw=1.8, offset=(0.1, -0.28))
    draw_arrow(ax, complex(zp_m[0], zp_m[1]), WAVE, "p′", lw=2.3, offset=(0.1, 0.1))
    draw_arc_ccw(ax, abs(z), np.rad2deg(np.angle(z)), np.rad2deg(np.angle(zp_c)), color=TEAL)

    c, s = float(np.cos(theta)), float(np.sin(theta))
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.78,
        0.22,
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
        0.13,
        f"R = [[ {c:.3f}, {-s:.3f} ],\n"
        f"     [ {s:.3f},  {c:.3f} ]]\n"
        f"p′ ≈ ({zp_m[0]:.3f}, {zp_m[1]:.3f})",
        transform=ax.transAxes,
        color=INK,
        fontsize=10,
        va="center",
        family="monospace",
        zorder=9,
    )
    ax.set_title("矩阵：p′ = R · p")

    # 数值一致性（打印给终端核对）
    err = abs(zp_c - complex(zp_m[0], zp_m[1]))
    print(f"复数 vs 矩阵偏差：{err:.2e}（应接近 0）")
    save(fig, "ch05_matrix_vs_complex.png")


def plot_mine():
    """「改这里」个人图。"""
    theta = np.deg2rad(MY_THETA_DEG)
    z = as_c(MY_POINT)
    zp = rotate_complex(z, theta)
    u = unit_rot(theta)

    lim = max(3.0, abs(z) * 1.35, abs(zp) * 1.35, 1.4)
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)

    circ = plt.Circle((0, 0), 1.0, fill=False, color=TEAL, lw=1.2, ls=(0, (3, 3)), zorder=2)
    ax.add_patch(circ)

    draw_arrow(ax, u, TEAL, r"$e^{i\theta}$", lw=1.6, offset=(0.08, 0.12))
    draw_arrow(
        ax,
        z,
        MUTED,
        f"z = {z.real:g}{z.imag:+g}i",
        lw=1.9,
        offset=(0.1, -0.28),
    )
    draw_arrow(
        ax,
        zp,
        WAVE,
        f"z′ = {zp.real:.3g}{zp.imag:+.3g}i",
        lw=2.5,
        offset=(0.1, 0.12),
    )

    a0 = np.rad2deg(np.angle(z))
    a1 = a0 + MY_THETA_DEG
    # Arc 要求 theta1 < theta2 时画逆时针短弧；负角用另一端点顺序
    if MY_THETA_DEG >= 0:
        draw_arc_ccw(ax, abs(z), a0, a1, color=TEAL, lw=1.6)
    else:
        draw_arc_ccw(ax, abs(z), a1, a0, color=TEAL, lw=1.6)

    dir_word = "逆时针" if MY_THETA_DEG > 0 else ("顺时针" if MY_THETA_DEG < 0 else "未转")
    box = FancyBboxPatch(
        (0.02, 0.02),
        0.56,
        0.16,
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
        0.10,
        f"θ = {MY_THETA_DEG:g}°（{dir_word}）\n"
        f"|z| = |z′| ≈ {abs(z):.3g}",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="center",
        zorder=9,
    )
    ax.set_title("你的旋转：z′ = e^{iθ} z")
    save(fig, "ch05_my_rotate.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    # 乘 i = +90°
    p = rotate_complex(2 + 0j, np.pi / 2)
    if abs(p - (0 + 2j)) > 1e-12:
        raise SystemExit(f"自检失败：+90° 应得 2i，得到 {p}")

    # −90°
    q = rotate_complex(2 + 0j, -np.pi / 2)
    if abs(q - (0 - 2j)) > 1e-12:
        raise SystemExit(f"自检失败：−90° 应得 −2i，得到 {q}")

    # 单位模长：旋转不改变 |z|
    z = 1.5 + 2.5j
    zp = rotate_complex(z, np.deg2rad(37.0))
    if abs(abs(z) - abs(zp)) > 1e-12:
        raise SystemExit(f"自检失败：|z| 应变，{abs(z)} → {abs(zp)}")

    # 复数乘法与矩阵一致
    theta = np.deg2rad(55.0)
    z = 1.2 - 0.7j
    zc = rotate_complex(z, theta)
    zm = apply_matrix((z.real, z.imag), theta)
    if abs(zc - complex(zm[0], zm[1])) > 1e-12:
        raise SystemExit(f"自检失败：复数与矩阵不一致 {zc} vs {zm}")

    # e^{iθ} 落在单位圆
    u = unit_rot(theta)
    if abs(abs(u) - 1.0) > 1e-12:
        raise SystemExit(f"自检失败：|e^{{iθ}}| 应为 1，得到 {abs(u)}")

    # 「改这里」可算
    _ = rotate_complex(as_c(MY_POINT), np.deg2rad(MY_THETA_DEG))
    print("自检通过")


def main():
    use_style()
    self_check()
    plot_unit_rotate()
    plot_ccw_positive()
    plot_matrix_vs_complex()
    plot_mine()
    print("课文对照图：ch05_unit_rotate.png、ch05_ccw_positive.png、ch05_matrix_vs_complex.png")
    print("你的图：ch05_my_rotate.png（只跟随文件顶部的 MY_THETA_DEG / MY_POINT）")


if __name__ == "__main__":
    main()
