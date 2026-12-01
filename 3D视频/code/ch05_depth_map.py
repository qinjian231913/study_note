"""第 5 篇：深度图与视差图——互转、洞与飞点、下游用途。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch05_depth_map.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch05_my_convert.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch05_my_convert.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_FOCAL_PX = 700.0  # 焦距，单位：像素
MY_BASELINE_M = 0.065  # 基线，单位：米（人眼大约 6～7 cm）
MY_DISPARITY_PX = 22.75  # 你手里的视差（像素）；脚本会反算深度
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 与第 1 篇锁定同一套几何，网页公式、交互读数对得上。
TEXTBOOK_F_PX = 700.0
TEXTBOOK_B_M = 0.065
TEXTBOOK_DEPTHS_M = (1.0, 2.0, 4.0, 8.0)
PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"

# 伪彩色：近处偏暖（WAVE），远处偏冷（TEAL）
NEAR_FAR_CMAP = LinearSegmentedColormap.from_list(
    "near_far",
    ["#f7f2ea", "#f0c4b0", WAVE, "#7a8f6e", TEAL, "#1a3d3a"],
)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def disparity_px(focal_px, baseline_m, depth_m):
    """水平视差（像素）≈ 焦距(像素) × 基线(米) / 深度(米)。"""
    depth = np.asarray(depth_m, dtype=np.float64)
    if np.any(depth <= 0):
        raise ValueError("深度必须大于 0")
    out = float(focal_px) * float(baseline_m) / depth
    if np.ndim(out) == 0:
        return float(out)
    return out


def depth_from_disparity(focal_px, baseline_m, disparity):
    """深度（米）≈ 焦距(像素) × 基线(米) / 视差(像素)。"""
    d = np.asarray(disparity, dtype=np.float64)
    if np.any(d <= 0):
        raise ValueError("视差必须大于 0")
    out = float(focal_px) * float(baseline_m) / d
    if np.ndim(out) == 0:
        return float(out)
    return out


def normalize_depth(z, z_near, z_far):
    """把米制深度线性压到 [0, 1]：近处 → 0，远处 → 1。"""
    z = np.asarray(z, dtype=np.float64)
    span = float(z_far) - float(z_near)
    if span <= 0:
        raise ValueError("z_far 必须大于 z_near")
    return np.clip((z - float(z_near)) / span, 0.0, 1.0)


def denormalize_depth(n, z_near, z_far):
    """归一化深度 → 米。"""
    n = np.asarray(n, dtype=np.float64)
    return float(z_near) + n * (float(z_far) - float(z_near))


def make_scene_maps(h=120, w=180):
    """造一张合成场景：前景矩形、中景圆、远景三角底，返回米制深度与视差。"""
    yy, xx = np.mgrid[0:h, 0:w]
    z = np.full((h, w), 8.0, dtype=np.float64)  # 背景 8 m

    # 远景「墙」略近一点
    z[yy > h * 0.62] = 5.5

    # 中景圆 ≈ 2.5 m
    cy, cx = int(h * 0.42), int(w * 0.58)
    r = int(min(h, w) * 0.16)
    mask_mid = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    z[mask_mid] = 2.5

    # 前景方块 ≈ 1.2 m
    y0, y1 = int(h * 0.48), int(h * 0.88)
    x0, x1 = int(w * 0.12), int(w * 0.38)
    z[y0:y1, x0:x1] = 1.2

    d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
    return z, d


def plot_two_maps():
    """并排：视差图（亮=近）与深度图（亮=远），同一场景。"""
    z, d = make_scene_maps()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    # 反转色图：高视差（近）→ 暖亮；低视差（远）→ 冷暗
    im0 = axes[0].imshow(d, cmap=NEAR_FAR_CMAP.reversed(), origin="upper", aspect="equal")
    axes[0].set_title("视差图 d（像素）· 亮 ≈ 近", color=WAVE, fontsize=13)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_color(WAVE)
        spine.set_linewidth(1.6)
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label("视差 d（px）", fontsize=10)
    axes[0].text(
        0.04,
        0.06,
        "前景方块 d 大\n背景墙 d 小",
        transform=axes[0].transAxes,
        color=INK,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": PAPER, "edgecolor": MUTED, "alpha": 0.9},
    )

    # 深度：高 Z（远）→ 亮；低 Z（近）→ 暗 —— 同一物体在左图亮、右图暗
    im1 = axes[1].imshow(z, cmap=NEAR_FAR_CMAP.reversed(), origin="upper", aspect="equal")
    axes[1].set_title("深度图 Z（米）· 亮 ≈ 远", color=TEAL, fontsize=13)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for spine in axes[1].spines.values():
        spine.set_color(TEAL)
        spine.set_linewidth(1.6)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label("深度 Z（m）", fontsize=10)
    axes[1].text(
        0.04,
        0.06,
        "同一几何\n颜色「反着」看",
        transform=axes[1].transAxes,
        color=INK,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": PAPER, "edgecolor": MUTED, "alpha": 0.9},
    )

    fig.suptitle(
        f"同一场景两张图　f={TEXTBOOK_F_PX:.0f} px，B={TEXTBOOK_B_M * 100:.1f} cm　"
        "（Z ≈ f·B / d）",
        color=INK,
        fontsize=13,
        y=1.02,
    )
    save_fig(fig, "ch05_two_maps.png")


def plot_convert_curve():
    """视差 ↔ 深度互转曲线，并标出归一化深度轴。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")

    depths = np.linspace(0.6, 12.0, 400)
    ds = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, depths)

    ax0 = axes[0]
    ax0.plot(ds, depths, color=TEAL, lw=2.2, label="Z = f·B / d", zorder=3)
    for z in TEXTBOOK_DEPTHS_M:
        d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
        ax0.scatter([d], [z], s=70, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.6)
        ax0.annotate(
            f"Z={z:.0f} m\nd={d:.1f} px",
            xy=(d, z),
            xytext=(d + 5.0, z + 0.5),
            fontsize=9,
            color=INK,
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.8},
        )
    finish(ax0)
    ax0.set_xlabel("视差 d（像素）")
    ax0.set_ylabel("深度 Z（米）")
    ax0.set_title("米制互转：d 与 Z", color=TEAL, fontsize=13)
    ax0.set_xlim(0, max(ds) * 1.05)
    ax0.set_ylim(0, 12.5)
    ax0.legend(loc="upper right", frameon=False)

    # 右：归一化深度示意条
    ax1 = axes[1]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("归一化深度 n ∈ [0, 1]", color=WAVE, fontsize=13)

    z_near, z_far = 1.0, 8.0
    # 渐变条
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    # n=0（近）在左偏暗，n=1（远）在右偏亮，与深度图「亮≈远」一致
    ax1.imshow(
        grad,
        extent=[1.2, 8.8, 5.2, 7.2],
        aspect="auto",
        cmap=NEAR_FAR_CMAP.reversed(),
        origin="lower",
    )
    ax1.add_patch(Rectangle((1.2, 5.2), 7.6, 2.0, fill=False, edgecolor=INK, lw=1.3))
    ax1.text(1.2, 4.55, f"近 Z={z_near:.0f} m\nn=0", ha="left", color=WAVE, fontsize=11)
    ax1.text(8.8, 4.55, f"远 Z={z_far:.0f} m\nn=1", ha="right", color=TEAL, fontsize=11)

    # 几个样点
    samples = (1.0, 2.0, 4.0, 8.0)
    y_row = 2.6
    for i, z in enumerate(samples):
        n = float(normalize_depth(z, z_near, z_far))
        d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
        x = 1.5 + i * 2.1
        ax1.add_patch(
            FancyBboxPatch(
                (x - 0.85, y_row - 0.85),
                1.7,
                1.9,
                boxstyle="round,pad=0.05",
                facecolor=PEACH if i < 2 else MINT,
                edgecolor=WAVE if i < 2 else TEAL,
                lw=1.2,
            )
        )
        ax1.text(x, y_row + 0.55, f"Z={z:.0f}", ha="center", fontsize=10, color=INK)
        ax1.text(x, y_row + 0.05, f"n={n:.2f}", ha="center", fontsize=10, color=MUTED)
        ax1.text(x, y_row - 0.45, f"d={d:.1f}", ha="center", fontsize=9, color=MUTED)

    ax1.text(
        5,
        0.55,
        "网络输出常给 n；要移位画右眼，还得先变回 d 或米",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    save_fig(fig, "ch05_convert_curve.png")


def plot_holes_flyers():
    """稠密匹配常见：遮挡洞、弱纹理洞、飞点。"""
    h, w = 100, 160
    z_clean, d_clean = make_scene_maps(h=h, w=w)

    # 脏图：在遮挡边缘挖洞 + 弱纹理区挖洞 + 撒飞点
    d_dirty = d_clean.copy()
    valid = np.ones_like(d_dirty, dtype=bool)

    # 前景方块右缘「遮挡洞」（右眼看不到的缝）
    y0, y1 = int(h * 0.48), int(h * 0.88)
    x_edge = int(w * 0.38)
    valid[y0:y1, x_edge : x_edge + 6] = False

    # 弱纹理：背景墙上一片平坦区
    valid[int(h * 0.7) : int(h * 0.92), int(w * 0.55) : int(w * 0.88)] = False

    # 飞点：随机把若干像素改成离谱视差
    rng = np.random.default_rng(42)
    flyer_y = rng.integers(8, h - 8, size=18)
    flyer_x = rng.integers(8, w - 8, size=18)
    for fy, fx in zip(flyer_y, flyer_x):
        if valid[fy, fx]:
            d_dirty[fy, fx] = float(rng.uniform(60, 95))

    d_show = np.ma.array(d_dirty, mask=~valid)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), layout="constrained")

    disp_cmap = NEAR_FAR_CMAP.reversed()
    axes[0].imshow(d_clean, cmap=disp_cmap, origin="upper", aspect="equal")
    axes[0].set_title("理想稠密视差", color=TEAL, fontsize=12)
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(d_show, cmap=disp_cmap, origin="upper", aspect="equal")
    axes[1].set_title("常见毛病：洞 + 飞点", color=WAVE, fontsize=12)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    # 标注
    axes[1].annotate(
        "遮挡洞",
        xy=(x_edge + 3, (y0 + y1) / 2),
        xytext=(x_edge + 28, h * 0.28),
        color=WAVE,
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": WAVE, "lw": 1.0},
    )
    axes[1].annotate(
        "弱纹理洞",
        xy=(w * 0.72, h * 0.82),
        xytext=(w * 0.42, h * 0.55),
        color=TEAL,
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
    )
    axes[1].annotate(
        "飞点",
        xy=(flyer_x[3], flyer_y[3]),
        xytext=(w * 0.72, h * 0.12),
        color=INK,
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
    )

    # 右：剖面示意
    ax2 = axes[2]
    row = int(h * 0.65)
    xs = np.arange(w)
    ax2.plot(xs, d_clean[row], color=TEAL, lw=2.0, label="干净剖面", zorder=3)
    dirty_row = d_dirty[row].copy()
    dirty_row[~valid[row]] = np.nan
    ax2.plot(xs, dirty_row, color=WAVE, lw=1.4, ls="--", label="带洞剖面", zorder=4)
    # 飞点打点
    for fx, fy in zip(flyer_x, flyer_y):
        if fy == row or abs(fy - row) <= 2:
            ax2.scatter([fx], [d_dirty[fy, fx]], s=36, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.5)
    finish(ax2)
    ax2.set_xlabel("列坐标（像素）")
    ax2.set_ylabel("视差 d（px）")
    ax2.set_title("横切一刀：洞是断、飞点是刺", fontsize=12)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)
    ax2.set_xlim(0, w)

    fig.suptitle("稠密匹配不完美：洞（无效）与飞点（离谱值）", color=INK, fontsize=13, y=1.03)
    save_fig(fig, "ch05_holes_flyers.png")


def plot_downstream():
    """下游三件事：移位画右眼、景深渲染、遮挡填补。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.2), layout="constrained")

    # 1) 移位画右眼
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("① 移位画右眼", color=WAVE, fontsize=13)
    ax.add_patch(Rectangle((0.6, 5.2), 3.6, 3.6, facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.text(2.4, 8.4, "左图 + 深度/视差", ha="center", color=WAVE, fontsize=10)
    # 三个点不同移位
    for x, shift, label, col in (
        (1.4, 0.0, "远", MUTED),
        (2.4, 0.0, "中", TEAL),
        (3.2, 0.0, "近", WAVE),
    ):
        ax.scatter([x], [6.8], s=90 if label == "近" else 60, c=col, zorder=5, edgecolors=INK, linewidths=0.5)
        ax.text(x, 6.15, label, ha="center", fontsize=9, color=col)
    ax.annotate(
        "",
        xy=(7.2, 7.0),
        xytext=(4.5, 7.0),
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.5},
    )
    ax.text(5.85, 7.55, "按 d 水平挪", ha="center", color=MUTED, fontsize=10)
    ax.add_patch(Rectangle((5.8, 5.2), 3.6, 3.6, facecolor=MINT, edgecolor=TEAL, lw=1.5))
    ax.text(7.6, 8.4, "合成右眼", ha="center", color=TEAL, fontsize=10)
    for x0, shift, label, col in (
        (6.4, 0.35, "远", MUTED),
        (7.2, 0.85, "中", TEAL),
        (8.0, 1.45, "近", WAVE),
    ):
        ax.scatter([x0 + shift], [6.8], s=90 if label == "近" else 60, c=col, zorder=5, edgecolors=INK, linewidths=0.5)
    ax.text(5, 3.8, "近处挪得多，远处几乎不动", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 2.6, "空洞出现在挪开后的缝里", ha="center", color=WAVE, fontsize=10)
    ax.add_patch(Rectangle((6.9, 5.5), 0.35, 2.6, facecolor="#fffdf8", edgecolor=WAVE, lw=1.0, linestyle="--"))
    ax.text(7.1, 4.7, "洞", ha="center", color=WAVE, fontsize=9)

    # 2) 景深渲染
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("② 景深渲染", color=TEAL, fontsize=13)
    # 清晰中景圆
    ax.add_patch(Circle((5, 6.5), 1.35, facecolor=MINT, edgecolor=TEAL, lw=2.0))
    ax.text(5, 6.5, "对焦点\n清晰", ha="center", va="center", color=TEAL, fontsize=11)
    # 模糊前景 / 背景
    ax.add_patch(Circle((2.0, 7.8), 0.95, facecolor=PEACH, edgecolor=WAVE, lw=1.2, alpha=0.45))
    ax.add_patch(Circle((2.0, 7.8), 1.25, facecolor="none", edgecolor=WAVE, lw=1.0, linestyle=":", alpha=0.7))
    ax.text(2.0, 5.9, "前景虚", ha="center", color=WAVE, fontsize=10)
    ax.add_patch(Circle((8.0, 7.5), 0.85, facecolor="#dfe8e6", edgecolor=MUTED, lw=1.2, alpha=0.5))
    ax.add_patch(Circle((8.0, 7.5), 1.15, facecolor="none", edgecolor=MUTED, lw=1.0, linestyle=":", alpha=0.7))
    ax.text(8.0, 5.9, "背景虚", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 3.6, "用 |Z − Z_focus| 决定模糊半径", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 2.5, "深度图 = 每像素一张「虚实旋钮」", ha="center", color=INK, fontsize=10)

    # 3) 遮挡填补
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("③ 遮挡填补", color=WAVE, fontsize=13)
    ax.add_patch(Rectangle((1.0, 4.8), 8.0, 3.8, facecolor="#eef4f6", edgecolor=MUTED, lw=1.0))
    ax.add_patch(Rectangle((2.2, 5.2), 2.4, 3.0, facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.text(3.4, 6.7, "前景", ha="center", color=WAVE, fontsize=11)
    # 洞
    ax.add_patch(Rectangle((4.6, 5.2), 0.9, 3.0, facecolor=PAPER, edgecolor=WAVE, lw=1.4, linestyle="--"))
    ax.text(5.05, 8.9, "移位后的洞", ha="center", color=WAVE, fontsize=10)
    ax.annotate(
        "",
        xy=(5.05, 6.5),
        xytext=(7.4, 6.5),
        arrowprops={"arrowstyle": "<-", "color": TEAL, "lw": 1.5},
    )
    ax.add_patch(Rectangle((6.6, 5.4), 2.0, 2.6, facecolor=MINT, edgecolor=TEAL, lw=1.3))
    ax.text(7.6, 6.7, "邻域\n背景纹", ha="center", va="center", color=TEAL, fontsize=10)
    ax.text(5, 3.5, "洞里没有颜色：从邻域或另一视角借", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 2.4, "深度不准 → 填补也会糊边、拖影", ha="center", color=INK, fontsize=10)

    fig.suptitle("读懂图之后能干什么（本篇只讲用途，不展开网络结构）", color=INK, fontsize=13, y=1.02)
    save_fig(fig, "ch05_downstream.png")


def plot_mine():
    """用户改「改这里」：给定视差，反算深度，并画归一化位置。"""
    f = float(MY_FOCAL_PX)
    b = float(MY_BASELINE_M)
    d = float(MY_DISPARITY_PX)
    if not (10.0 <= f <= 5000.0):
        raise SystemExit("改这里的 MY_FOCAL_PX 请放在 10～5000。")
    if not (0.01 <= b <= 0.5):
        raise SystemExit("改这里的 MY_BASELINE_M 请放在 0.01～0.5 米（约 1～50 cm）。")
    if not (0.5 <= d <= 200.0):
        raise SystemExit("改这里的 MY_DISPARITY_PX 请放在 0.5～200 像素。")

    z = depth_from_disparity(f, b, d)
    d_back = disparity_px(f, b, z)
    z_near, z_far = 1.0, 8.0
    n = float(normalize_depth(np.clip(z, z_near, z_far), z_near, z_far))

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained")

    ax0 = axes[0]
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 7)
    ax0.axis("off")
    ax0.set_title("你的视差 → 深度", color=WAVE, fontsize=13)
    ax0.add_patch(Rectangle((1.0, 2.6), 8.0, 2.8, facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax0.text(5, 4.7, f"d = {d:.2f} px", ha="center", color=INK, fontsize=14)
    ax0.text(5, 3.85, f"Z ≈ f·B / d = {z:.3f} m", ha="center", color=TEAL, fontsize=13)
    ax0.text(5, 3.1, f"f={f:.0f} px　B={b * 100:.1f} cm", ha="center", color=MUTED, fontsize=11)
    ax0.text(5, 1.6, f"往返核对：Z 再算回 d ≈ {d_back:.4f} px", ha="center", color=MUTED, fontsize=10)
    ax0.text(5, 0.7, "近 → d 大、Z 小；远 → d 小、Z 大", ha="center", color=MUTED, fontsize=10)

    ax1 = axes[1]
    depths = np.linspace(0.5, max(12.0, z * 1.3), 300)
    ds = disparity_px(f, b, depths)
    ax1.plot(ds, depths, color=TEAL, lw=2.0, zorder=3)
    ax1.scatter([d], [z], s=100, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.7)
    ax1.annotate(
        f"你的点\nZ={z:.2f} m\nn≈{n:.2f}\n(相对 {z_near:.0f}–{z_far:.0f} m)",
        xy=(d, z),
        xytext=(d + max(ds) * 0.1, z + max(0.5, z * 0.1)),
        fontsize=10,
        color=INK,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9},
    )
    finish(ax1)
    ax1.set_xlabel("视差 d（像素）")
    ax1.set_ylabel("深度 Z（米）")
    ax1.set_title("套进 Z ≈ f·B / d", color=TEAL, fontsize=13)
    ax1.set_xlim(0, max(ds) * 1.05)
    ax1.set_ylim(0, max(depths) * 1.05)

    fig.suptitle("改这里：输入视差，读出深度与归一化远近", fontsize=11)
    save_fig(fig, "ch05_my_convert.png")
    print(f"你的参数：f={f} px，B={b} m，d={d} px → Z={z:.4f} m，n≈{n:.3f}")


def self_check():
    f, b = TEXTBOOK_F_PX, TEXTBOOK_B_M

    # 与第 1 篇一致的往返
    for z in TEXTBOOK_DEPTHS_M:
        d = disparity_px(f, b, z)
        z2 = depth_from_disparity(f, b, d)
        if abs(z2 - z) > 1e-9:
            raise SystemExit(f"往返不一致：Z={z} → d={d} → Z'={z2}")

    # 课文锁定点
    expected = {
        1.0: 45.5,
        2.0: 22.75,
        4.0: 11.375,
        8.0: 5.6875,
    }
    for z, want_d in expected.items():
        got = disparity_px(f, b, z)
        if abs(got - want_d) > 1e-9:
            raise SystemExit(f"课文点 Z={z} 视差不对：{got} vs {want_d}")
        got_z = depth_from_disparity(f, b, want_d)
        if abs(got_z - z) > 1e-9:
            raise SystemExit(f"课文点 d={want_d} 深度不对：{got_z} vs {z}")

    # 归一化
    n0 = float(normalize_depth(1.0, 1.0, 8.0))
    n1 = float(normalize_depth(8.0, 1.0, 8.0))
    n_mid = float(normalize_depth(4.5, 1.0, 8.0))
    if abs(n0) > 1e-12 or abs(n1 - 1.0) > 1e-12:
        raise SystemExit("归一化端点应为 0 与 1")
    if abs(n_mid - 0.5) > 1e-12:
        raise SystemExit("1–8 m 中点 4.5 m 的归一化应为 0.5")
    z_back = float(denormalize_depth(0.5, 1.0, 8.0))
    if abs(z_back - 4.5) > 1e-12:
        raise SystemExit("反归一化失败")

    # 场景图：近处视差应大于远处
    z_map, d_map = make_scene_maps()
    if not (d_map.max() > d_map.min()):
        raise SystemExit("场景视差应有远近对比")
    if abs(float(np.mean(z_map[d_map == d_map.max()])) - 1.2) > 0.05:
        raise SystemExit("最大视差应对应前景约 1.2 m")

    # 用户区
    z_my = depth_from_disparity(MY_FOCAL_PX, MY_BASELINE_M, MY_DISPARITY_PX)
    if z_my <= 0:
        raise SystemExit("用户深度应大于 0")
    d_my = disparity_px(MY_FOCAL_PX, MY_BASELINE_M, z_my)
    if abs(d_my - MY_DISPARITY_PX) > 1e-6:
        raise SystemExit("用户参数往返不一致")

    print("自检通过")


def main():
    use_style()
    plot_two_maps()
    plot_convert_curve()
    plot_holes_flyers()
    plot_downstream()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
