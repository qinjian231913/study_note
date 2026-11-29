"""第 3 篇：等距柱状图。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch03_erp.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch03_my_latitude.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch03_my_latitude.png。课文里的展开图和三圈图不看这两个数。
MY_LATITUDE = 60.0  # 纬度（度）。0 在赤道，90 在极点。建议 0～80
MY_WIDTH = 7680  # 等距柱状图宽度（像素）。2:1 时高度 = 宽 / 2
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 课文锁死的例子。和 AGENT_CHAPTER_GUIDE / index 一致，不要另算一套。
ERP_8K_W = 7680
ERP_8K_H = 3840
ERP_5K_W = 5248
ERP_5K_H = 2624


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def px_per_deg_lon(width):
    """横向像素/度 = 宽 / 360。在 2:1 图上等于纵向像素/度。"""
    return width / 360.0


def px_per_deg_lat(height):
    """纵向像素/度 = 高 / 180。纬度等分，不随纬度变。"""
    return height / 180.0


def horizontal_view_ppd(width, latitude_deg):
    """沿纬圈、水平方向：每 1° 真实视角对应的像素。

    纬圈周长是赤道的 cos(φ) 倍，所以同样一行像素挤在更短的圈上，
    水平方向像素/视角 = (宽/360) / cos(φ)。
    """
    cos_lat = np.cos(np.deg2rad(latitude_deg))
    if cos_lat < 1e-12:
        raise ValueError("纬度太靠近极点，cos(φ)≈0，水平像素/视角会发散")
    return px_per_deg_lon(width) / cos_lat


def ring_radius_fraction(latitude_deg):
    """纬圈半径相对赤道：cos(φ)。"""
    return float(np.cos(np.deg2rad(latitude_deg)))


def self_check():
    """锁住本篇要用的数。"""
    assert ERP_8K_W / 360 == ERP_8K_H / 180
    assert abs(ERP_8K_W / 360 - 21.333333333333332) < 1e-9

    assert ERP_5K_W / 360 == ERP_5K_H / 180
    assert abs(ERP_5K_W / 360 - 14.577777777777778) < 1e-9

    # 纬度 0：水平视角像素/度 == 7680/360
    assert abs(horizontal_view_ppd(ERP_8K_W, 0.0) - (ERP_8K_W / 360)) < 1e-12

    # 纬度 60°：cos=0.5，水平视角像素/度 == 2*(7680/360)
    assert abs(np.cos(np.deg2rad(60.0)) - 0.5) < 1e-12
    assert abs(horizontal_view_ppd(ERP_8K_W, 60.0) - 2 * (ERP_8K_W / 360)) < 1e-12

    # 纵向像素/度在 0° 和 60° 都是 3840/180
    vert = px_per_deg_lat(ERP_8K_H)
    assert abs(vert - (ERP_8K_H / 180)) < 1e-12
    assert abs(vert - 21.333333333333332) < 1e-9

    print(f"7680/360 = {ERP_8K_W / 360:.10f}")
    print(f"3840/180 = {ERP_8K_H / 180:.10f}")
    print(f"赤道水平 = {horizontal_view_ppd(ERP_8K_W, 0.0):.6f}")
    print(f"60° 水平 = {horizontal_view_ppd(ERP_8K_W, 60.0):.6f}")
    print(f"纵向恒为 = {vert:.6f}")
    print(f"5248/360 = {ERP_5K_W / 360:.10f}")
    print("自检通过")


def _draw_globe(ax):
    """左边：球上的赤道、一条中纬圈、北极点。"""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.35, 1.55)

    # 球体轮廓
    ax.add_patch(Circle((0, 0), 1.0, facecolor="#f3ebe0", edgecolor=INK, lw=1.4, zorder=1))

    # 经线示意（左右两条弧感用椭圆扁一点）
    for lon_frac, alpha in ((-0.55, 0.35), (0.0, 0.55), (0.55, 0.35)):
        xs = []
        ys = []
        for t in np.linspace(-90, 90, 80):
            lat = np.deg2rad(t)
            # 简单侧视：经度偏移做成 x 方向压缩
            xs.append(lon_frac * np.cos(lat))
            ys.append(np.sin(lat))
        ax.plot(xs, ys, color=MUTED, lw=0.9, alpha=alpha, zorder=2)

    # 赤道
    eq_x = np.linspace(-1, 1, 120)
    eq_y = 0.18 * np.sqrt(np.clip(1 - eq_x**2, 0, 1))  # 稍扁的前缘
    ax.plot(eq_x, eq_y * 0, color=TEAL, lw=2.4, zorder=3)
    ax.plot(eq_x, -0.12 * np.sqrt(np.clip(1 - eq_x**2, 0, 1)), color=TEAL, lw=1.2, alpha=0.45, zorder=2)
    ax.text(0, -0.22, "赤道（纬度 0°）", ha="center", va="top", fontsize=10, color=TEAL)

    # 中纬圈 45°：半径 cos(45°)≈0.707，高度 sin(45°)≈0.707
    mid_lat = 45.0
    r = np.cos(np.deg2rad(mid_lat))
    y = np.sin(np.deg2rad(mid_lat))
    mid_x = np.linspace(-r, r, 100)
    front = 0.10 * np.sqrt(np.clip(1 - (mid_x / r) ** 2, 0, 1))
    ax.plot(mid_x, y + front * 0, color=WAVE, lw=2.2, zorder=4)
    ax.plot(mid_x, y - 0.08 * np.sqrt(np.clip(1 - (mid_x / r) ** 2, 0, 1)), color=WAVE, lw=1.0, alpha=0.4, zorder=3)
    ax.text(r + 0.08, y, f"中纬圈 {mid_lat:.0f}°", ha="left", va="center", fontsize=10, color=WAVE)

    # 北极点
    ax.plot(0, 1.0, "o", color=WAVE, ms=9, zorder=5)
    ax.text(0.12, 1.12, "北极点", ha="left", va="bottom", fontsize=10, color=WAVE)

    ax.set_title("球上：圈越靠北越小", fontsize=12, color=INK, pad=6)


def _draw_unwrap(ax):
    """右边：展开成 2:1 长方形，最上行是极点。"""
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.6, 6.2)
    ax.axis("off")

    # 2:1 矩形：宽 8，高 4
    left, bottom, w, h = 1.0, 0.85, 8.0, 4.0
    ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            w,
            h,
            boxstyle="square,pad=0",
            facecolor="#fffdf8",
            edgecolor=INK,
            lw=1.5,
            zorder=1,
        )
    )

    # 网格：经度竖线、纬度横线
    for i in range(1, 8):
        x = left + w * i / 8
        ax.plot([x, x], [bottom, bottom + h], color="#e6dccb", lw=0.7, zorder=2)
    for j in range(1, 4):
        y = bottom + h * j / 4
        ax.plot([left, left + w], [y, y], color="#e6dccb", lw=0.7, zorder=2)

    # 赤道横线（中间）
    y_eq = bottom + h / 2
    ax.plot([left, left + w], [y_eq, y_eq], color=TEAL, lw=2.2, zorder=3)
    ax.text(left + w + 0.15, y_eq, "赤道 0°", ha="left", va="center", fontsize=10, color=TEAL)

    # 中纬圈对应的横线（约 45°，从赤道往上 1/4 高度；纬度从 -90 到 90，0 在中）
    # φ=45 → 从底边算：高度比例 (45+90)/180 = 0.75
    y_mid = bottom + h * (45 + 90) / 180
    ax.plot([left, left + w], [y_mid, y_mid], color=WAVE, lw=2.0, zorder=3)
    ax.text(left + w + 0.15, y_mid, "中纬 45°", ha="left", va="center", fontsize=10, color=WAVE)

    # 最上行 = 北极点被拉成一条线
    y_top = bottom + h
    ax.plot([left, left + w], [y_top, y_top], color=WAVE, lw=3.2, zorder=4)
    ax.annotate(
        "最上行 = 同一个北极点被拉成一整条线",
        xy=(left + w / 2, y_top),
        xytext=(left + w / 2, y_top + 0.55),
        ha="center",
        va="bottom",
        fontsize=10,
        color=WAVE,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.2),
    )

    # 轴标注
    ax.annotate(
        "",
        xy=(left + w, bottom - 0.28),
        xytext=(left, bottom - 0.28),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1),
    )
    ax.text(left + w / 2, bottom - 0.48, "横轴：经度 360°", ha="center", va="top", fontsize=11, color=INK)

    ax.annotate(
        "",
        xy=(left - 0.28, bottom + h),
        xytext=(left - 0.28, bottom),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1),
    )
    ax.text(
        left - 0.48,
        bottom + h / 2,
        "纵轴：纬度 180°",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        rotation=90,
    )

    ax.text(left + w / 2, bottom + h / 2 - 0.35, "宽 : 高 = 2 : 1", ha="center", va="center", fontsize=13, color=INK)
    ax.set_title("剥开铺平：变成 2:1 长方形", fontsize=12, color=INK, pad=6)


def plot_unwrap():
    """图 3-1：左边球，右边展开的 2:1 长方形。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), layout="constrained")
    fig.suptitle("等距柱状图：把球剥开，铺成宽高 2:1 的长方形", fontsize=15, color=INK)
    _draw_globe(axes[0])
    _draw_unwrap(axes[1])
    save_fig(fig, "ch03_unwrap.png")


def _draw_one_ring(ax, cx, cy, radius, n_ticks, color, label, note):
    """画一个纬圈，边上均匀撒同一批刻度（代表同一行像素）。"""
    circ = Circle((cx, cy), radius, facecolor="none", edgecolor=color, lw=2.2, zorder=3)
    ax.add_patch(circ)
    # 刻度：固定个数，挤在越来越小的圆周上
    for i in range(n_ticks):
        ang = 2 * np.pi * i / n_ticks
        x0 = cx + (radius - 0.04) * np.cos(ang)
        y0 = cy + (radius - 0.04) * np.sin(ang)
        x1 = cx + (radius + 0.04) * np.cos(ang)
        y1 = cy + (radius + 0.04) * np.sin(ang)
        ax.plot([x0, x1], [y0, y1], color=color, lw=1.3, alpha=0.85 if i % 2 == 0 else 0.45, zorder=4)
    ax.text(cx, cy + radius + 0.22, label, ha="center", va="bottom", fontsize=11, color=color)
    ax.text(cx, cy - radius - 0.18, note, ha="center", va="top", fontsize=9.5, color=MUTED)


def plot_rings():
    """图 3-2：赤道、60°、接近极点三个圈。同一批像素挤在越来越小的圈上。"""
    width = ERP_8K_W
    base = px_per_deg_lon(width)  # 21.333...
    latitudes = (0.0, 60.0, 80.0)
    # 半径按 cos(φ)；接近极点用 80°，cos≈0.174，肉眼看得出挤
    radii = [1.15 * ring_radius_fraction(lat) for lat in latitudes]
    # 避免极点附近半径太小看不见：给 80° 一个下限视觉，但标注真实倍数
    radii[2] = max(radii[2], 0.22)

    colors = (TEAL, WAVE, "#8a3a22")
    fig, ax = plt.subplots(figsize=(11.2, 4.6), layout="constrained")
    fig.suptitle(
        "同一行像素（个数一样多）挤进越来越小的纬圈　　7680 宽 → 赤道 21.3",
        fontsize=14,
        color=INK,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-1.7, 1.85)

    centers = (1.55, 5.0, 8.55)
    n_ticks = 36  # 同一批「像素刻度」
    notes = []
    for lat in latitudes:
        hppd = horizontal_view_ppd(width, lat)
        frac = ring_radius_fraction(lat)
        notes.append(
            (
                f"纬度 {lat:.0f}°",
                f"周长 ≈ 赤道 × {frac:.2f}\n水平 ≈ {hppd:.1f} 像素/视角",
            )
        )

    # 特别注明 21.3 与 42.7
    notes[0] = ("赤道 0°", "周长 = 赤道 × 1\n水平 21.3 像素/视角")
    notes[1] = ("纬度 60°", "周长 = 赤道 × 0.5\n水平 42.7 像素/视角")
    notes[2] = ("接近极点 80°", f"周长 ≈ 赤道 × {ring_radius_fraction(80):.2f}\n水平 ≈ {horizontal_view_ppd(width, 80):.1f}")

    for cx, r, color, (title, note) in zip(centers, radii, colors, notes):
        _draw_one_ring(ax, cx, 0.15, r, n_ticks, color, title, note)

    ax.text(
        5.1,
        -1.45,
        "刻度个数三圈一样多。圈越小，刻度越挤。水平方向「每度真实视角」分到的像素就越多——但多出来的是拉伸重复，不是新细节。",
        ha="center",
        va="top",
        fontsize=10,
        color=INK,
    )
    ax.text(
        5.1,
        1.72,
        "纵向像素/度始终 = 3840/180 ≈ 21.3，不随纬度变",
        ha="center",
        va="bottom",
        fontsize=11,
        color=TEAL,
    )
    save_fig(fig, "ch03_rings.png")


def plot_my_latitude():
    """只由顶部「改这里」决定：当前纬度的纬圈，相对赤道缩了多少。"""
    lat = float(MY_LATITUDE)
    width = int(MY_WIDTH)
    height = width // 2  # 2:1
    lat = max(0.0, min(lat, 89.0))

    base = px_per_deg_lon(width)
    vert = px_per_deg_lat(height)
    frac = ring_radius_fraction(lat)
    hppd = horizontal_view_ppd(width, lat)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), layout="constrained")
    fig.suptitle(
        f"改这里：宽 {width}　高度 {height}（2:1）　纬度 {lat:.0f}°",
        fontsize=14,
        color=INK,
    )

    # 左：两个同心圈
    ax = axes[0]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    r_eq = 1.2
    r_lat = max(r_eq * frac, 0.08)
    ax.add_patch(Circle((0, 0), r_eq, facecolor="none", edgecolor=TEAL, lw=2.4))
    ax.add_patch(Circle((0, 0), r_lat, facecolor="none", edgecolor=WAVE, lw=2.4))
    n_ticks = 32
    for i in range(n_ticks):
        ang = 2 * np.pi * i / n_ticks
        for radius, color in ((r_eq, TEAL), (r_lat, WAVE)):
            x0 = (radius - 0.03) * np.cos(ang)
            y0 = (radius - 0.03) * np.sin(ang)
            x1 = (radius + 0.03) * np.cos(ang)
            y1 = (radius + 0.03) * np.sin(ang)
            ax.plot([x0, x1], [y0, y1], color=color, lw=1.1, alpha=0.75 if i % 2 == 0 else 0.35)
    ax.text(0, r_eq + 0.18, "赤道", ha="center", color=TEAL, fontsize=11)
    ax.text(0, -r_eq - 0.2, f"当前纬圈（半径 × {frac:.3f}）", ha="center", color=WAVE, fontsize=11)
    ax.set_title("同一批像素挤进更小的圈", fontsize=12, color=INK)

    # 右：读数条
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    lines = [
        f"横向像素/度（图上）= {width} / 360 = {base:.4f}",
        f"纵向像素/度 = {height} / 180 = {vert:.4f}",
        f"cos({lat:.0f}°) = {frac:.4f}",
        f"这一圈周长 = 赤道的 {frac:.4f} 倍",
        f"水平方向每度视角像素 = {base:.4f} / {frac:.4f} = {hppd:.4f}",
        f"纵向仍是 {vert:.4f}（不随纬度变）",
    ]
    y = 8.6
    for line in lines:
        ax2.text(0.3, y, line, ha="left", va="top", fontsize=12, color=INK)
        y -= 1.15
    ax2.add_patch(
        FancyBboxPatch(
            (0.2, 0.4),
            9.5,
            1.6,
            boxstyle="round,pad=0.15",
            facecolor="#e5f3f1",
            edgecolor=TEAL,
            lw=1.0,
        )
    )
    ax2.text(
        5.0,
        1.2,
        "多出来的水平像素是拉伸重复，不是新风景。",
        ha="center",
        va="center",
        fontsize=12,
        color=TEAL,
    )
    ax2.set_title("读数", fontsize=12, color=INK)

    save_fig(fig, "ch03_my_latitude.png")


def main():
    use_style()
    self_check()
    plot_unwrap()
    plot_rings()
    plot_my_latitude()
    print("全部完成。")


if __name__ == "__main__":
    main()
