"""第 7 篇：立方体、EAC、鱼眼、金字塔。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch07_family.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch07_my_family.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch07_my_family.png。课文对照图不看这两个数。
# 当前面：cube / eac / fisheye / pyramid
MY_KIND = "cube"
# 离开脸中心的角度（度），0～44。只在 cube / eac 时有意义。
MY_ANGLE = 0.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
FACE_N = 1024


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def cube_center_ppd(n):
    """普通立方体脸中心：半角 45°、tan=1，所以 f=N/2。中心像素/度 = f×π/180。"""
    return (n / 2.0) * np.pi / 180.0


def cube_ppd_at(n, theta_deg):
    """普通立方体：离开脸中心 θ 度时，每度像素 = (N/2)×π/180 / cos²(θ)。"""
    theta = np.deg2rad(theta_deg)
    return cube_center_ppd(n) / (np.cos(theta) ** 2)


def eac_ppd(n):
    """等角立方体：贴图里相等一小步对应相等角度，一面 90°，所以恒为 N/90。"""
    return n / 90.0


def fisheye_radii(f, theta_rad):
    """四种鱼眼半径。θ 用弧度。等距、等立体角、体视、正射。"""
    equidistant = f * theta_rad
    equal_area = 2.0 * f * np.sin(theta_rad / 2.0)
    stereo = 2.0 * f * np.tan(theta_rad / 2.0)
    ortho = f * np.sin(theta_rad)
    return equidistant, equal_area, stereo, ortho


def self_check():
    """锁住本篇要用的数。"""
    assert abs(4.0 / np.pi - 1.2732395447351628) < 1e-12
    assert abs(4.0 / np.pi - 1.27323954) < 1e-8

    center = cube_center_ppd(FACE_N)
    assert abs(center - (512.0 * np.pi / 180.0)) < 1e-12
    assert abs(center - 8.936085770122032) < 1e-9
    assert abs(center - 8.93608577) < 1e-8

    eac = eac_ppd(FACE_N)
    assert abs(eac - (1024.0 / 90.0)) < 1e-12
    assert abs(eac - 11.377777777777778) < 1e-9
    assert abs(eac - 11.37777778) < 1e-8

    assert abs(eac / center - 4.0 / np.pi) < 1e-12

    theta = np.pi / 3.0
    r_eq, r_ea, r_st, r_or = fisheye_radii(1.0, theta)
    assert abs(r_eq - np.pi / 3.0) < 1e-9
    assert abs(r_ea - 1.0) < 1e-9
    assert abs(r_st - 2.0 * np.tan(np.deg2rad(30.0))) < 1e-9
    assert abs(r_or - np.sin(np.deg2rad(60.0))) < 1e-9

    at45 = cube_ppd_at(FACE_N, 45.0)
    assert abs(at45 / center - 1.0 / (np.cos(np.deg2rad(45.0)) ** 2)) < 1e-12
    assert abs(at45 / center - 2.0) < 1e-12

    print(f"4/π = {4.0 / np.pi:.8f}")
    print(f"立方体中心 {FACE_N}：{center:.8f}")
    print(f"EAC {FACE_N}：{eac:.8f}")
    print(f"二者之比 = {eac / center:.8f}")
    print(
        "60° 半径："
        f"等距 {r_eq:.6f}，等立体角 {r_ea:.6f}，"
        f"体视 {r_st:.6f}，正射 {r_or:.6f}"
    )
    print("自检通过")


def _face_square(ax, x, y, size, color, alpha=0.55, label=""):
    ax.add_patch(
        Rectangle(
            (x, y),
            size,
            size,
            facecolor=color,
            edgecolor=INK,
            lw=1.1,
            alpha=alpha,
        )
    )
    if label:
        ax.text(
            x + size / 2,
            y + size / 2,
            label,
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
        )


def _equal_angle_lines(ax, x0, y0, size, kind, n_half=4):
    """在正方形脸上画等角度射线落点。cube 往边缘挤，eac 等距。"""
    cx = x0 + size / 2
    cy = y0 + size / 2
    half = size / 2
    angles = np.linspace(-45.0, 45.0, 2 * n_half + 1)
    for a in angles:
        if kind == "cube":
            t = np.tan(np.deg2rad(a))
        else:
            t = a / 45.0
        px = cx + t * half
        ax.plot([px, px], [y0 + 0.06 * size, y0 + size - 0.06 * size], color=WAVE, lw=0.9, alpha=0.85)
        py = cy + t * half
        ax.plot([x0 + 0.06 * size, x0 + size - 0.06 * size], [py, py], color=TEAL, lw=0.7, alpha=0.7)


def plot_four():
    """图 7-1：四种面并排。每格一句优点、一句缺点。"""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), layout="constrained")
    fig.suptitle("四种常见的面：像素花在哪儿，换头会不会糊", fontsize=15, color=INK)

    ax = axes[0, 0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("立方体　　六张 90° 透视照片", color=WAVE, fontsize=12)
    s = 1.55
    # 十字展开：上、中排四格、下
    _face_square(ax, 2.2, 5.7, s, TEAL, 0.45, "上")
    labels = ("左", "前", "右", "后")
    for i, lab in enumerate(labels):
        _face_square(ax, 0.55 + i * (s + 0.12), 4.0, s, WAVE if lab == "前" else TEAL, 0.5, lab)
    _face_square(ax, 2.2, 2.3, s, TEAL, 0.45, "下")
    ax.text(5.0, 1.35, "优点：没有极点一整行；渲染常见。", ha="center", fontsize=10, color=TEAL)
    ax.text(5.0, 0.55, "缺点：脸中心更稀；六张接缝对不齐会裂。", ha="center", fontsize=10, color=WAVE)

    ax = axes[0, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("等角立方体　　同一面，按角度铺匀", color=TEAL, fontsize=12)
    box = 4.6
    x0, y0 = 2.7, 2.55
    ax.add_patch(Rectangle((x0, y0), box, box, facecolor="#e5f3f1", edgecolor=INK, lw=1.2))
    _equal_angle_lines(ax, x0, y0, box, "eac", n_half=4)
    ax.text(5.0, 7.55, "格子按角度等距，中心不再被摊稀", ha="center", fontsize=10, color=INK)
    ax.text(5.0, 1.35, "优点：像素不再堆在接缝。中心密了 4/π 倍。", ha="center", fontsize=10, color=TEAL)
    ax.text(5.0, 0.55, "缺点：当普通立方体播会扭。必须标明。", ha="center", fontsize=10, color=WAVE)

    ax = axes[1, 0]
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.85, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("鱼眼　　一张图盖很宽的角", color=WAVE, fontsize=12)
    ax.add_patch(Circle((0, 0), 1.02, facecolor="#fde8df", edgecolor=INK, lw=1.2))
    ax.plot(0, 0, "o", color=INK, ms=6, zorder=5)
    names = ("等距 1.05", "等立体角 1.00", "体视 1.15", "正射 0.87")
    radii = fisheye_radii(1.0, np.pi / 3.0)
    angles = (20, 70, 140, 230)
    colors = (WAVE, TEAL, INK, MUTED)
    for r, ang, name, col in zip(radii, angles, names, colors):
        rad = np.deg2rad(ang)
        x = r * np.cos(rad)
        y = r * np.sin(rad)
        ax.plot([0, x], [0, y], color=col, lw=1.8)
        ax.plot(x, y, "o", color=col, ms=5)
        ax.text(x * 1.12, y * 1.12, name, fontsize=8.5, color=col, ha="center", va="center")
    ax.text(0, -1.45, "优点：一张图就能盖很宽。", ha="center", fontsize=10, color=TEAL)
    ax.text(0, -1.72, "缺点：模型不能猜；极宽的边上仍然挤。", ha="center", fontsize=10, color=WAVE)

    ax = axes[1, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("金字塔 / 偏置立方体　　油墨浇在正脸", color=TEAL, fontsize=12)
    ax.add_patch(Rectangle((2.55, 2.35), 4.9, 4.15, facecolor=WAVE, edgecolor=INK, lw=1.2, alpha=0.55))
    ax.text(5.0, 4.45, "正脸\n高清", ha="center", va="center", fontsize=12, color=INK)
    ax.add_patch(Rectangle((0.55, 2.85), 1.7, 3.15, facecolor=TEAL, edgecolor=INK, lw=1.0, alpha=0.4))
    ax.text(1.4, 4.45, "侧\n薄", ha="center", va="center", fontsize=10, color=INK)
    ax.add_patch(Rectangle((7.75, 2.85), 1.7, 3.15, facecolor=TEAL, edgecolor=INK, lw=1.0, alpha=0.4))
    ax.text(8.6, 4.45, "侧\n薄", ha="center", va="center", fontsize=10, color=INK)
    ax.add_patch(Rectangle((3.55, 0.95), 2.9, 1.15, facecolor=MUTED, edgecolor=INK, lw=1.0, alpha=0.28))
    ax.text(5.0, 1.52, "背面更薄", ha="center", va="center", fontsize=9, color=INK)
    ax.text(5.0, 7.55, "优点：省流量，正眼看的方向清。", ha="center", fontsize=10, color=TEAL)
    ax.text(5.0, 0.35, "缺点：转头快、背面没更新时会糊。", ha="center", fontsize=10, color=WAVE)

    save_fig(fig, "ch07_four.png")


def plot_cube_eac():
    """图 7-2：同一面宽 1024，立方体中心稀、边缘飙；EAC 持平。"""
    thetas = np.linspace(0.0, 44.0, 221)
    cube = cube_ppd_at(FACE_N, thetas)
    eac = np.full_like(thetas, eac_ppd(FACE_N))
    c0 = cube_center_ppd(FACE_N)
    e0 = eac_ppd(FACE_N)

    fig, ax = plt.subplots(figsize=(10.6, 5.4), layout="constrained")
    ax.plot(thetas, cube, color=WAVE, lw=2.4, label="普通立方体（透视 tan）")
    ax.plot(thetas, eac, color=TEAL, lw=2.4, label="等角立方体（按角度铺匀）")
    ax.axhline(c0, color=WAVE, lw=0.8, ls="--", alpha=0.55)
    ax.axhline(e0, color=TEAL, lw=0.8, ls="--", alpha=0.55)
    ax.plot(0, c0, "o", color=WAVE, ms=8, zorder=5)
    ax.plot(0, e0, "o", color=TEAL, ms=8, zorder=5)
    ax.annotate(
        f"中心 {c0:.2f} 像素/度",
        xy=(0, c0),
        xytext=(8, c0 - 2.4),
        color=WAVE,
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=0.9),
    )
    ax.annotate(
        f"中心 {e0:.2f} 像素/度　　密了 4/π ≈ 1.273 倍",
        xy=(0, e0),
        xytext=(7, e0 + 2.2),
        color=TEAL,
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
    )
    ax.set_xlabel("离开脸中心的角度（度）")
    ax.set_ylabel("这一度占多少像素")
    ax.set_xlim(0, 44)
    ax.set_ylim(0, 22)
    ax.set_title("同一面宽 1024：立方体把像素堆去接缝，等角立方体从中心到边缘一样密")
    ax.legend(frameon=False, loc="upper left")
    finish(ax)
    ax.text(
        0.5,
        -0.22,
        "θ=0 时立方体 ≈ 8.94，等角立方体 ≈ 11.38。靠近 45° 接缝，立方体的 1/cos²(θ) 往上翘，等角仍是 1024/90。",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch07_cube_eac.png")


def _kind_cn(kind):
    return {
        "cube": "立方体",
        "eac": "等角立方体",
        "fisheye": "鱼眼",
        "pyramid": "金字塔 / 偏置立方体",
    }.get(kind, kind)


def plot_mine():
    """改这里：只这一张跟着 MY_KIND / MY_ANGLE 走。"""
    kind = str(MY_KIND).strip().lower()
    if kind not in ("cube", "eac", "fisheye", "pyramid"):
        raise SystemExit("改这里的 MY_KIND 只能是 cube / eac / fisheye / pyramid")
    angle = float(MY_ANGLE)
    if angle < 0 or angle > 44:
        raise SystemExit("改这里的 MY_ANGLE 要在 0 到 44 之间")

    fig, ax = plt.subplots(figsize=(9.4, 6.4), layout="constrained")
    ax.set_aspect("equal")
    ax.axis("off")
    title_color = TEAL if kind in ("eac", "pyramid") else WAVE

    if kind in ("cube", "eac"):
        c_ppd = cube_ppd_at(FACE_N, angle)
        e_ppd = eac_ppd(FACE_N)
        now = c_ppd if kind == "cube" else e_ppd
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 9)
        size = 6.2
        x0, y0 = 2.9, 1.85
        ax.add_patch(
            Rectangle(
                (x0, y0),
                size,
                size,
                facecolor="#e5f3f1" if kind == "eac" else "#fde8df",
                edgecolor=INK,
                lw=1.3,
            )
        )
        _equal_angle_lines(ax, x0, y0, size, kind, n_half=5)
        t = np.tan(np.deg2rad(angle)) if kind == "cube" else (angle / 45.0)
        px = x0 + size / 2 + t * size / 2
        ax.axvline(px, color=INK, lw=1.4, ls="--")
        ax.text(
            px,
            y0 + size + 0.28,
            f"这一度在 {angle:.0f}°",
            ha="center",
            fontsize=11,
            color=INK,
        )
        ax.set_title(
            f"改这里：{_kind_cn(kind)}　　面宽 1024　　{angle:.0f}° 处 {now:.3f} 像素/度",
            color=title_color,
            fontsize=13,
        )
        ax.text(
            6,
            0.55,
            f"立方体此处 {c_ppd:.3f}　　等角恒为 {e_ppd:.3f}　　中心比 4/π ≈ {e_ppd / cube_center_ppd(FACE_N):.3f}",
            ha="center",
            fontsize=10.5,
            color=INK,
        )
        ax.text(
            6,
            0.15,
            "竖线是你选的角度。立方体的等角度线往边缘挤；等角的等角度线间距一样。",
            ha="center",
            fontsize=9.5,
            color=MUTED,
        )
    elif kind == "fisheye":
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.95, 1.55)
        ax.add_patch(Circle((0, 0), 1.05, facecolor="#fde8df", edgecolor=INK, lw=1.3))
        ax.plot(0, 0, "o", color=INK, ms=7)
        radii = fisheye_radii(1.0, np.pi / 3.0)
        names = (
            f"等距 {radii[0]:.4f}",
            f"等立体角 {radii[1]:.4f}",
            f"体视 {radii[2]:.4f}",
            f"正射 {radii[3]:.4f}",
        )
        angles = (15, 75, 150, 235)
        colors = (WAVE, TEAL, INK, MUTED)
        for r, ang, name, col in zip(radii, angles, names, colors):
            rad = np.deg2rad(ang)
            x = r * np.cos(rad)
            y = r * np.sin(rad)
            ax.plot([0, x], [0, y], color=col, lw=2.0)
            ax.plot(x, y, "o", color=col, ms=6)
            ax.text(x * 1.18, y * 1.18, name, fontsize=10, color=col, ha="center")
        ax.set_title("改这里：鱼眼　　f=1、θ=60° 四个半径不一样", color=WAVE, fontsize=13)
        ax.text(
            0,
            -1.72,
            "播错模型就是把点放错位置。角度滑块对鱼眼无效。",
            ha="center",
            fontsize=10,
            color=MUTED,
        )
    else:
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 9)
        ax.add_patch(Rectangle((3.0, 2.4), 6.0, 5.1, facecolor=WAVE, edgecolor=INK, lw=1.3, alpha=0.55))
        ax.text(6.0, 5.0, "正脸高清", ha="center", va="center", fontsize=14, color=INK)
        ax.add_patch(Rectangle((0.7, 3.0), 2.0, 3.9, facecolor=TEAL, edgecolor=INK, lw=1.0, alpha=0.4))
        ax.text(1.7, 5.0, "侧\n薄", ha="center", va="center", fontsize=11, color=INK)
        ax.add_patch(Rectangle((9.3, 3.0), 2.0, 3.9, facecolor=TEAL, edgecolor=INK, lw=1.0, alpha=0.4))
        ax.text(10.3, 5.0, "侧\n薄", ha="center", va="center", fontsize=11, color=INK)
        ax.add_patch(Rectangle((4.3, 0.85), 3.4, 1.25, facecolor=MUTED, edgecolor=INK, lw=1.0, alpha=0.3))
        ax.text(6.0, 1.48, "背面更薄", ha="center", va="center", fontsize=11, color=INK)
        ax.set_title("改这里：金字塔　　油墨浇在你正在看的那面墙", color=TEAL, fontsize=13)
        ax.text(
            6.0,
            0.28,
            "角度滑块对金字塔无效。转头快、背面没换成高清，就会糊。",
            ha="center",
            fontsize=10,
            color=MUTED,
        )

    save_fig(fig, "ch07_my_family.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_four()
    plot_cube_eac()
    plot_mine()
    print("第 7 篇配图已生成。")


if __name__ == "__main__":
    main()
