"""第 3 篇：极坐标——模长和辐角。

在「复数在计算机领域的应用」文件夹里运行：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; .\\.venv\\Scripts\\python.exe code\\ch03_polar.py

或（类 Unix）：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch03_polar.py

图会保存到 assets/figures/。顶部「改这里」只影响 ch03_my_polar.png。
课文对照图按固定参数重画，方便和网页正文对得上。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch, Circle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 assets/figures/ch03_my_polar.png
# 用直角坐标输入：z = a + bi
MY_A = 2.0
MY_B = 1.5
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def setup_plane(ax, lim=3.6):
    finish(ax)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("实轴 a（横）")
    ax.set_ylabel("虚轴 b（纵）")


def draw_axes_labels(ax, lim=3.3):
    ax.text(lim * 0.92, 0.12, "Re", color=MUTED, fontsize=11)
    ax.text(0.12, lim * 0.92, "Im", color=MUTED, fontsize=11)


def parts(z: complex):
    return float(z.real), float(z.imag)


def angle_deg(z: complex) -> float:
    return float(np.rad2deg(np.angle(z)))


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


def plot_polar_anatomy():
    """图 3-1：一根箭头上的模长 r 与辐角 θ。"""
    z = 2.5 + 1.5j
    r = abs(z)
    th = angle_deg(z)

    fig, ax = plt.subplots(figsize=(7.4, 7.0), layout="constrained")
    setup_plane(ax, lim=3.6)
    draw_axes_labels(ax, lim=3.3)

    # 投影虚线
    ax.plot([z.real, z.real], [0, z.imag], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.plot([0, z.real], [z.imag, z.imag], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(z.real + 0.08, -0.28, f"a = {z.real:g}", color=MUTED, fontsize=11)
    ax.text(-0.95, z.imag + 0.08, f"b = {z.imag:g}", color=MUTED, fontsize=11)

    draw_arrow(ax, z, WAVE, f"z = {z.real:g}+{z.imag:g}i", lw=2.5, offset=(0.12, 0.12))

    # 模长标注：沿箭头中点旁写 r
    mx, my = z.real * 0.52, z.imag * 0.52
    ax.text(
        mx - 0.55,
        my + 0.35,
        f"r = |z| = {r:.3g}",
        color=WAVE,
        fontsize=12,
        fontweight="bold",
    )

    # 角度弧
    r_arc = 0.95
    ax.add_patch(
        Arc(
            (0, 0),
            2 * r_arc,
            2 * r_arc,
            angle=0,
            theta1=0,
            theta2=th,
            color=TEAL,
            lw=2.0,
            zorder=3,
        )
    )
    mid = np.deg2rad(th / 2)
    ax.text(
        r_arc * np.cos(mid) * 1.35,
        r_arc * np.sin(mid) * 1.15 - 0.05,
        f"θ ≈ {th:.1f}°",
        color=TEAL,
        fontsize=12,
        fontweight="bold",
    )

    ax.text(
        -3.35,
        -3.25,
        "极式写法：z = r∠θ　（工程里也写成 r∠θ）\n"
        "人话：多长（r）+ 朝哪（θ）",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("极坐标：量出箭头的「多长」和「朝哪」")
    save(fig, "ch03_polar_anatomy.png")


def plot_rect_to_polar():
    """图 3-2：直角 → 极：r = √(a²+b²)，θ = atan2(b, a)。"""
    examples = [
        (2 + 0j, "正实轴", (0.15, 0.2)),
        (0 + 2j, "正虚轴", (0.15, 0.15)),
        (-2 + 0j, "负实轴", (-1.35, 0.2)),
        (1.5 - 1.5j, "第四象限", (0.12, -0.4)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.2), layout="constrained")
    axes = axes.ravel()

    for ax, (z, tip, offset) in zip(axes, examples):
        setup_plane(ax, lim=3.0)
        draw_axes_labels(ax, lim=2.7)
        r = abs(z)
        th = angle_deg(z)
        draw_arrow(ax, z, WAVE, f"{z.real:g}{z.imag:+g}i", lw=2.3, offset=offset)

        if r > 1e-9:
            r_arc = min(0.85, r * 0.55)
            t1, t2 = (0.0, th) if th >= 0 else (th, 0.0)
            ax.add_patch(
                Arc(
                    (0, 0),
                    2 * r_arc,
                    2 * r_arc,
                    angle=0,
                    theta1=t1,
                    theta2=t2,
                    color=TEAL,
                    lw=1.6,
                    zorder=3,
                )
            )

        ax.set_title(f"{tip}\nr≈{r:.3g}，θ≈{th:.1f}°")

    fig.suptitle("直角 → 极：四个方位一眼看懂", color=INK, fontsize=14)
    save(fig, "ch03_rect_to_polar.png")


def plot_polar_to_rect():
    """图 3-3：极 → 直角：a = r cos θ，b = r sin θ。"""
    r = 2.5
    th_deg = 50.0
    th = np.deg2rad(th_deg)
    a = r * np.cos(th)
    b = r * np.sin(th)
    z = a + 1j * b

    fig, ax = plt.subplots(figsize=(7.6, 7.2), layout="constrained")
    setup_plane(ax, lim=3.6)
    draw_axes_labels(ax, lim=3.3)

    # 单位方向上的投影直角三角形
    ax.plot([0, a], [0, 0], color=MUTED, lw=1.8, zorder=2)
    ax.plot([a, a], [0, b], color=TEAL, lw=1.8, zorder=2)
    ax.plot([0, a], [0, b], color=WAVE, lw=2.4, zorder=3)
    ax.scatter([a], [b], s=48, color=WAVE, zorder=5, edgecolors="white", linewidths=0.8)

    # 直角记号
    s = 0.22
    ax.plot([a - s, a - s, a], [0, s, s], color=MUTED, lw=1.0, zorder=4)

    ax.text(a / 2, -0.32, f"a = r cos θ\n≈ {a:.3g}", color=MUTED, fontsize=11, ha="center")
    ax.text(a + 0.18, b / 2, f"b = r sin θ\n≈ {b:.3g}", color=TEAL, fontsize=11, va="center")
    ax.text(a + 0.12, b + 0.15, f"z ≈ {a:.3g}{b:+.3g}i", color=WAVE, fontsize=12)

    r_arc = 0.9
    ax.add_patch(
        Arc((0, 0), 2 * r_arc, 2 * r_arc, angle=0, theta1=0, theta2=th_deg, color=TEAL, lw=1.8, zorder=3)
    )
    ax.text(1.15, 0.35, f"θ = {th_deg:.0f}°", color=TEAL, fontsize=12)

    ax.text(
        -3.35,
        -3.25,
        f"已知 r = {r:g}，θ = {th_deg:.0f}°（弧度 ≈ {th:.3f}）\n"
        "落到直角坐标：往右 a、往上 b",
        color=MUTED,
        fontsize=11,
        va="bottom",
    )
    ax.set_title("极 → 直角：三角函数把「多长+朝哪」拆回横纵")
    save(fig, "ch03_polar_to_rect.png")


def plot_principal():
    """图 3-4：主值区间与 +2π（同一射线、不同写法）。"""
    z = 1.8 + 1.2j
    th = angle_deg(z)  # 主值，约 33.7°
    th2 = th + 360.0

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.5), layout="constrained")

    # 左：同一箭头，两种角度写法
    ax = axes[0]
    setup_plane(ax, lim=3.2)
    draw_axes_labels(ax, lim=2.9)
    draw_arrow(ax, z, WAVE, "同一个 z", lw=2.5, offset=(0.12, 0.12))

    r1, r2 = 0.7, 1.15
    ax.add_patch(Arc((0, 0), 2 * r1, 2 * r1, angle=0, theta1=0, theta2=th, color=TEAL, lw=2.0, zorder=3))
    ax.add_patch(
        Arc(
            (0, 0),
            2 * r2,
            2 * r2,
            angle=0,
            theta1=0,
            theta2=th2,
            color=MUTED,
            lw=1.4,
            ls=(0, (4, 2)),
            zorder=2,
        )
    )
    ax.text(0.85, 0.22, f"主值 θ ≈ {th:.1f}°", color=TEAL, fontsize=11)
    ax.text(-0.2, -1.55, f"θ+360° ≈ {th2:.1f}°\n（多绕一圈）", color=MUTED, fontsize=11)
    ax.set_title("同一射线：θ 与 θ+360° 指向相同")

    # 右：主值区间示意（−180°, 180°]
    ax = axes[1]
    setup_plane(ax, lim=2.6)
    draw_axes_labels(ax, lim=2.3)
    circ = Circle((0, 0), 1.6, fill=False, edgecolor=MUTED, lw=1.2, zorder=2)
    ax.add_patch(circ)

    # 负实轴切开的记号
    ax.annotate(
        "",
        xy=(-1.6, 0.08),
        xytext=(-1.6, -0.08),
        arrowprops=dict(arrowstyle="-", color=WAVE, lw=3.0),
        zorder=5,
    )
    ax.plot([-1.85, -1.35], [0.12, 0.12], color=WAVE, lw=2.0, zorder=5)
    ax.plot([-1.85, -1.35], [-0.12, -0.12], color=WAVE, lw=2.0, zorder=5)

    # 标几个典型角
    for deg, label, col in [
        (0, "0°", TEAL),
        (90, "90°", TEAL),
        (180, "±180°", WAVE),
        (-90, "−90°", TEAL),
    ]:
        rad = np.deg2rad(deg if deg != 180 else 180)
        x, y = 1.6 * np.cos(rad), 1.6 * np.sin(rad)
        ax.scatter([x], [y], s=36, color=col, zorder=6, edgecolors="white", linewidths=0.6)
        ox = 0.2 * np.cos(rad) + (0.15 if abs(deg) != 180 else -0.55)
        oy = 0.2 * np.sin(rad) + (0.12 if deg >= 0 else -0.28)
        if abs(deg) == 180:
            ox, oy = -2.35, 0.25
        ax.text(x + ox, y + oy, label, color=col, fontsize=11)

    ax.text(
        -2.4,
        -2.35,
        "Python/NumPy 的 angle：主值在 (−180°, 180°]\n"
        "负实轴上通常取 +180°（或 −180°，约定不同）",
        color=MUTED,
        fontsize=10,
        va="bottom",
    )
    ax.set_title("主值：把角度折进一个标准区间")

    fig.suptitle("角度可以 +360°·k，平面上的点不变", color=INK, fontsize=14)
    save(fig, "ch03_principal.png")


def plot_mine():
    """「改这里」只影响这一张。"""
    a = float(MY_A)
    b = float(MY_B)
    z = complex(a, b)
    r = abs(z)
    th = angle_deg(z) if r > 1e-15 else 0.0

    lim = max(3.2, r * 1.35, abs(a) * 1.2, abs(b) * 1.2)
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    setup_plane(ax, lim=lim)
    draw_axes_labels(ax, lim=lim * 0.92)

    if r > 1e-15:
        ax.plot([a, a], [0, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
        ax.plot([0, a], [b, b], color=MUTED, lw=1.0, ls=(0, (3, 2)), zorder=2)
        draw_arrow(
            ax,
            z,
            WAVE,
            f"z = {a:g}{b:+g}i",
            lw=2.5,
            offset=(0.12, 0.12 if b >= 0 else -0.35),
        )
        r_arc = min(1.0, r * 0.45)
        if th >= 0:
            t1, t2 = 0.0, th
        else:
            t1, t2 = th, 0.0
        ax.add_patch(
            Arc((0, 0), 2 * r_arc, 2 * r_arc, angle=0, theta1=t1, theta2=t2, color=TEAL, lw=1.8, zorder=3)
        )
    else:
        ax.scatter([0], [0], s=60, color=WAVE, zorder=5, edgecolors="white", linewidths=0.8)
        ax.text(0.15, 0.15, "z = 0（模长 0，辐角无定义）", color=WAVE, fontsize=12)

    box = FancyBboxPatch(
        (0.02, 0.02),
        0.58,
        0.16,
        transform=ax.transAxes,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.0,
        edgecolor=WAVE,
        facecolor="#fffdf8",
        zorder=8,
    )
    ax.add_patch(box)
    if r > 1e-15:
        info = (
            f"直角：{a:g}{b:+g}i\n"
            f"极式：{r:.4g}∠{th:.2f}°\n"
            f"验算：r·cosθ≈{r * np.cos(np.deg2rad(th)):.4g}，"
            f"r·sinθ≈{r * np.sin(np.deg2rad(th)):.4g}"
        )
    else:
        info = "直角：0+0i\n极式：模长为 0\n辐角通常约定不定义"
    ax.text(0.04, 0.10, info, transform=ax.transAxes, color=INK, fontsize=11, va="center", zorder=9)
    ax.set_title("你的复数：直角与极式互转")
    save(fig, "ch03_my_polar.png")
    if SHOW_WINDOW:
        plt.show()


def self_check():
    z = 3 + 4j
    if abs(abs(z) - 5.0) > 1e-12:
        raise SystemExit(f"自检失败：|3+4i| 应为 5，得到 {abs(z)}")
    th = np.angle(z)
    if abs(th - np.arctan2(4, 3)) > 1e-12:
        raise SystemExit(f"自检失败：arg(3+4i) 不对，得到 {th}")

    # 直角 → 极 → 直角
    a, b = 2.0, 1.5
    r = np.hypot(a, b)
    th = np.arctan2(b, a)
    a2 = r * np.cos(th)
    b2 = r * np.sin(th)
    if abs(a2 - a) > 1e-12 or abs(b2 - b) > 1e-12:
        raise SystemExit("自检失败：直角↔极互转闭环对不上")

    # 主值 +2π 对应同一点
    z1 = r * np.exp(1j * th)
    z2 = r * np.exp(1j * (th + 2 * np.pi))
    if abs(z1 - z2) > 1e-12:
        raise SystemExit("自检失败：θ 与 θ+2π 应给出同一复数")

    # 负实轴主值（NumPy：π）
    if abs(np.angle(-1 + 0j) - np.pi) > 1e-12:
        raise SystemExit(f"自检失败：arg(−1) 应为 π，得到 {np.angle(-1 + 0j)}")

    # 改这里参数可算
    _ = complex(float(MY_A), float(MY_B))

    # 已知特例
    if abs(np.angle(1j) - np.pi / 2) > 1e-12:
        raise SystemExit("自检失败：arg(i) 应为 π/2")
    if abs(abs(1j) - 1.0) > 1e-12:
        raise SystemExit("自检失败：|i| 应为 1")

    print("自检通过")


def main():
    use_style()
    self_check()
    plot_polar_anatomy()
    plot_rect_to_polar()
    plot_polar_to_rect()
    plot_principal()
    plot_mine()
    print(
        "课文对照图：ch03_polar_anatomy.png、ch03_rect_to_polar.png、"
        "ch03_polar_to_rect.png、ch03_principal.png"
    )
    print("你的图：ch03_my_polar.png（只跟随文件顶部的 MY_A / MY_B）")


if __name__ == "__main__":
    main()
