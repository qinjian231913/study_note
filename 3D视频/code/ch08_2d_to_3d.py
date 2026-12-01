"""第 8 篇：2D 转 3D 与伪立体——单目估深度、DIBR 移位、空洞与穿帮。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch08_2d_to_3d.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch08_my_shift.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch08_my_shift.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_FOCAL_PX = 700.0  # 焦距，单位：像素
MY_BASELINE_M = 0.065  # 假想「右眼」基线，米（人眼大约 6～7 cm）
MY_DEPTH_M = 2.0  # 前景物体深度（米）；脚本用它算视差并演示移位
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 与第 1、5 篇锁定同一套几何
TEXTBOOK_F_PX = 700.0
TEXTBOOK_B_M = 0.065
TEXTBOOK_DEPTHS_M = (1.0, 2.0, 4.0, 8.0)
PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"
HOLE = "#1c1915"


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
    """深度（米）≈ 焦距(像素) × 基线(米) / 视差（像素）。"""
    d = np.asarray(disparity, dtype=np.float64)
    if np.any(d <= 0):
        raise ValueError("视差必须大于 0")
    out = float(focal_px) * float(baseline_m) / d
    if np.ndim(out) == 0:
        return float(out)
    return out


def make_left_rgb(h=120, w=200):
    """合成左眼彩色图：远墙、中景圆、前景方块，带一点「字幕条」。"""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.ones((h, w, 3), dtype=np.float64)
    # 远墙渐变
    img[:, :, 0] = 0.88 + 0.06 * (xx / w)
    img[:, :, 1] = 0.90 + 0.04 * (yy / h)
    img[:, :, 2] = 0.86
    # 地面
    ground = yy > h * 0.62
    img[ground, 0] = 0.78
    img[ground, 1] = 0.82
    img[ground, 2] = 0.76
    # 中景圆
    cy, cx = int(h * 0.40), int(w * 0.58)
    r = int(min(h, w) * 0.14)
    mask_mid = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    img[mask_mid] = (0.12, 0.48, 0.45)  # TEAL 系
    # 前景方块
    y0, y1 = int(h * 0.48), int(h * 0.88)
    x0, x1 = int(w * 0.12), int(w * 0.36)
    mask_fg = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    img[mask_fg] = (0.76, 0.30, 0.16)  # WAVE 系
    # 字幕条（贴在画面底层深度，但画在前景上——穿帮源）
    sy0, sy1 = int(h * 0.90), int(h * 0.97)
    img[sy0:sy1, int(w * 0.2) : int(w * 0.8)] = (0.98, 0.97, 0.93)
    return img, mask_fg, mask_mid, (y0, y1, x0, x1), (cy, cx, r)


def make_depth_map(h, w, mask_fg, mask_mid):
    """米制深度：背景 8 m、中景 2.5 m、前景 1.2 m。字幕区故意给远深度。"""
    z = np.full((h, w), 8.0, dtype=np.float64)
    z[int(h * 0.62) :, :] = 5.5
    z[mask_mid] = 2.5
    z[mask_fg] = 1.2
    # 字幕区：画面上盖在近处，深度却标成远——模拟「字幕穿帮」
    sy0, sy1 = int(h * 0.90), int(h * 0.97)
    z[sy0:sy1, int(w * 0.2) : int(w * 0.8)] = 8.0
    return z


def dibr_shift_right(left_rgb, disparity, fill_value=(0.08, 0.08, 0.09)):
    """按视差把左图像素挪到右图：x_R ≈ x_L − d（近处挪得多）。

    返回右图 RGB、空洞 mask（True=洞）。
    """
    h, w = disparity.shape
    right = np.zeros_like(left_rgb)
    right[:] = fill_value
    occupied = np.zeros((h, w), dtype=bool)
    # 从远到近写：近处覆盖远处（简易遮挡）
    order = np.argsort(disparity.ravel())  # 小视差（远）先写
    yy, xx = np.divmod(order, w)
    for y, x in zip(yy, xx):
        d = disparity[y, x]
        x_r = int(round(x - d))
        if 0 <= x_r < w:
            # 近处（大 d）覆盖已有像素
            if (not occupied[y, x_r]) or d >= disparity[y, x]:
                right[y, x_r] = left_rgb[y, x]
                occupied[y, x_r] = True
    holes = ~occupied
    return right, holes


def plot_pipeline():
    """图 8-1：单目 → 深度 → 按视差挪像素 → 右眼（带洞）。"""
    left, mask_fg, mask_mid, _, _ = make_left_rgb(100, 160)
    z = make_depth_map(100, 160, mask_fg, mask_mid)
    d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
    # 演示用略放大视差，洞更明显
    d_show = d * 1.15
    right, holes = dibr_shift_right(left, d_show)

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.4), layout="constrained")

    ax = axes[0]
    ax.imshow(left, aspect="auto")
    ax.set_title("① 单路 2D（左眼）", color=WAVE, fontsize=12)
    ax.axis("off")
    ax.text(0.5, -0.08, "只有一路彩色", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    ax = axes[1]
    # 深度伪彩：近暖远冷
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-9)
    depth_vis = np.zeros_like(left)
    for c, near_c, far_c in zip(range(3), (0.76, 0.30, 0.16), (0.05, 0.42, 0.40)):
        depth_vis[:, :, c] = near_c * (1 - z_norm) + far_c * z_norm
    ax.imshow(depth_vis, aspect="auto")
    ax.set_title("② 单目估深度", color=TEAL, fontsize=12)
    ax.axis("off")
    ax.text(0.5, -0.08, "每像素一张远近票", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    ax = axes[2]
    # 视差热力示意
    d_vis = d_show / (d_show.max() + 1e-9)
    heat = np.stack([0.95 - 0.2 * d_vis, 0.55 + 0.2 * d_vis, 0.45 + 0.1 * d_vis], axis=-1)
    ax.imshow(np.clip(heat, 0, 1), aspect="auto")
    ax.set_title("③ d ≈ f·B / Z", color=WAVE, fontsize=12)
    ax.axis("off")
    ax.text(0.5, -0.08, "近处 d 大，挪得多", transform=ax.transAxes, ha="center", color=MUTED, fontsize=10)

    ax = axes[3]
    right_show = right.copy()
    right_show[holes] = (0.12, 0.12, 0.14)
    ax.imshow(right_show, aspect="auto")
    ax.set_title("④ 合成右眼（黑=洞）", color=TEAL, fontsize=12)
    ax.axis("off")
    hole_pct = 100.0 * float(holes.mean())
    ax.text(
        0.5,
        -0.08,
        f"空洞约 {hole_pct:.0f}% 像素",
        transform=ax.transAxes,
        ha="center",
        color=WAVE,
        fontsize=10,
    )

    fig.suptitle("DIBR 白话流水线：深度 → 视差 → 水平挪像素生成另一眼", color=INK, fontsize=13, y=1.06)
    save_fig(fig, "ch08_pipeline.png")


def plot_holes_smear():
    """图 8-2：空洞、边缘拖影示意。"""
    left, mask_fg, mask_mid, box, circle = make_left_rgb(110, 180)
    z = make_depth_map(110, 180, mask_fg, mask_mid)
    d = disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_M, z)
    # 故意把前景边缘视差涂糊一点 → 拖影
    d_smear = d.copy()
    y0, y1, x0, x1 = box
    # 右侧边缘外扩 6 像素，把前景视差涂到背景上
    x1e = min(180, x1 + 6)
    d_smear[y0:y1, x1:x1e] = d[y0:y1, x1 - 1 : x1].mean()

    right_clean, holes_clean = dibr_shift_right(left, d * 1.2)
    right_smear, holes_smear = dibr_shift_right(left, d_smear * 1.2)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")

    ax = axes[0]
    show = right_clean.copy()
    show[holes_clean] = (0.1, 0.1, 0.12)
    ax.imshow(show, aspect="auto")
    ax.set_title("移位后的空洞", color=WAVE, fontsize=12)
    ax.axis("off")
    # 箭头指洞
    ax.annotate(
        "前景挪开后\n露出的缝",
        xy=(x0 + 8, (y0 + y1) / 2),
        xytext=(x0 + 55, y0 - 18),
        fontsize=10,
        color=WAVE,
        arrowprops={"arrowstyle": "->", "color": WAVE, "lw": 1.2},
    )
    ax.text(0.5, -0.1, "原本被挡住的背景，右眼视角该看见——但左图没有这些像素", transform=ax.transAxes, ha="center", color=MUTED, fontsize=9)

    ax = axes[1]
    show2 = right_smear.copy()
    show2[holes_smear] = (0.1, 0.1, 0.12)
    ax.imshow(show2, aspect="auto")
    ax.set_title("边缘拖影（深度糊边）", color=TEAL, fontsize=12)
    ax.axis("off")
    ax.annotate(
        "深度涂出轮廓\n→ 背景被错误挪走",
        xy=(x1 + 4, (y0 + y1) / 2),
        xytext=(x1 + 35, y0 - 12),
        fontsize=10,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
    )
    ax.text(0.5, -0.1, "深度图边缘一糊，立体边缘就拖出一条「毛边幽灵」", transform=ax.transAxes, ha="center", color=MUTED, fontsize=9)

    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("洞从哪来？", color=INK, fontsize=12)
    ax.add_patch(FancyBboxPatch((0.6, 5.8), 8.8, 3.4, boxstyle="round,pad=0.15", facecolor=PEACH, edgecolor=WAVE, lw=1.4))
    ax.text(5, 8.4, "遮挡翻面", ha="center", color=WAVE, fontsize=12)
    ax.text(5, 7.3, "左眼看不见的背景，右眼该看见", ha="center", color=INK, fontsize=10)
    ax.text(5, 6.4, "左图没像素可挪 → 洞", ha="center", color=MUTED, fontsize=10)

    ax.add_patch(FancyBboxPatch((0.6, 1.2), 8.8, 3.8, boxstyle="round,pad=0.15", facecolor=MINT, edgecolor=TEAL, lw=1.4))
    ax.text(5, 4.3, "深度不准", ha="center", color=TEAL, fontsize=12)
    ax.text(5, 3.2, "边缘飞点 / 糊边 → 错误移位", ha="center", color=INK, fontsize=10)
    ax.text(5, 2.2, "填补用错邻居纹理 → 拖影、闪烁", ha="center", color=MUTED, fontsize=10)

    fig.suptitle("2D→3D 最常见的两类穿帮：空洞与边缘拖影", color=INK, fontsize=13, y=1.04)
    save_fig(fig, "ch08_holes_smear.png")


def plot_fail_cases():
    """图 8-3：人脸、字幕穿帮 + 运动视差假装立体。"""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0), layout="constrained")

    # —— 人脸：深度把脸切成几层 ——
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("人脸穿帮", color=WAVE, fontsize=13)
    # 头轮廓
    ax.add_patch(Circle((5, 5.8), 2.6, facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.add_patch(Circle((4.2, 6.2), 0.35, facecolor=INK, alpha=0.7))
    ax.add_patch(Circle((5.8, 6.2), 0.35, facecolor=INK, alpha=0.7))
    ax.add_patch(Rectangle((4.5, 4.6), 1.0, 0.35, facecolor=WAVE, alpha=0.5))
    # 错误深度分层
    ax.plot([2.4, 7.6], [7.2, 7.2], color=TEAL, lw=1.2, linestyle="--")
    ax.plot([2.4, 7.6], [5.5, 5.5], color=TEAL, lw=1.2, linestyle="--")
    ax.plot([2.4, 7.6], [4.2, 4.2], color=TEAL, lw=1.2, linestyle="--")
    ax.text(5, 8.9, "单目深度把五官切成「台阶」", ha="center", color=INK, fontsize=10)
    ax.text(5, 1.8, "鼻子、耳朵、头发边缘\n最容易「漂」开或粘在一起", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 0.5, "盯脸 10 秒就露馅", ha="center", color=WAVE, fontsize=11)

    # —— 字幕：贴在近处却给远深度 ——
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("字幕 / UI 穿帮", color=TEAL, fontsize=13)
    ax.add_patch(Rectangle((1.0, 3.5), 8.0, 5.0, facecolor="#eef4f6", edgecolor=MUTED, lw=1.0))
    ax.add_patch(Rectangle((2.2, 4.2), 2.5, 3.2, facecolor=PEACH, edgecolor=WAVE, lw=1.4))
    ax.text(3.45, 5.8, "演员\n(近)", ha="center", color=WAVE, fontsize=11)
    ax.add_patch(Rectangle((1.5, 2.0), 7.0, 1.1, facecolor="#fffdf8", edgecolor=INK, lw=1.2))
    ax.text(5, 2.55, "字幕文字", ha="center", va="center", color=INK, fontsize=12)
    ax.annotate(
        "深度标成「远」\n→ 文字沉到演员身后",
        xy=(5, 2.0),
        xytext=(5, 0.6),
        fontsize=10,
        color=TEAL,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
    )
    ax.text(5, 9.2, "字画在画面最上层，深度却跟远景", ha="center", color=MUTED, fontsize=10)

    # —— 运动视差假装立体 ——
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("运动视差 ≠ 双眼立体", color=INK, fontsize=13)
    # 正面看：有层次感
    ax.add_patch(Rectangle((1.2, 6.2), 3.2, 2.4, facecolor=MINT, edgecolor=TEAL, lw=1.3))
    ax.add_patch(Rectangle((1.8, 6.6), 1.6, 1.4, facecolor=PEACH, edgecolor=WAVE, lw=1.3))
    ax.text(2.8, 8.9, "正视：好像有层", ha="center", color=MUTED, fontsize=10)
    # 转头：露出「纸片」
    ax.add_patch(FancyArrowPatch((5.0, 7.4), (6.2, 7.4), arrowstyle="->", mutation_scale=12, color=MUTED, lw=1.3))
    ax.text(5.6, 8.0, "转头", ha="center", color=MUTED, fontsize=10)
    ax.add_patch(Rectangle((6.6, 6.2), 0.35, 2.4, facecolor=MINT, edgecolor=TEAL, lw=1.3))
    ax.add_patch(Rectangle((7.1, 6.6), 0.35, 1.4, facecolor=PEACH, edgecolor=WAVE, lw=1.3))
    ax.text(7.6, 5.5, "侧视：只是\n两张纸片", ha="center", color=WAVE, fontsize=10)
    ax.text(5, 3.2, "真双目：转头会露出新遮挡面", ha="center", color=INK, fontsize=10)
    ax.text(5, 2.0, "假立体 / 伪立体：转头只见平面", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 0.7, "运动视差能「骗一眼」，骗不了转头", ha="center", color=TEAL, fontsize=10)

    fig.suptitle("三类经典露馅：人脸台阶、字幕沉底、转头见纸片", color=INK, fontsize=13, y=1.03)
    save_fig(fig, "ch08_fail_cases.png")


def plot_use_cases():
    """图 8-4：适用 vs 不适用。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("适合用 2D→3D", color=TEAL, fontsize=13)
    items_ok = [
        ("片库补立体", "老片、纪录片批量加一层「有点立体」"),
        ("预览 / 粗看", "剪辑室快速感受景深布局"),
        ("短时扫一眼", "片头、宣传条、不盯人脸的远景"),
        ("教育示意", "演示「视差从哪来」比真双目便宜"),
    ]
    for i, (title, desc) in enumerate(items_ok):
        y = 8.2 - i * 2.0
        ax.add_patch(FancyBboxPatch((0.6, y - 0.7), 8.8, 1.6, boxstyle="round,pad=0.12", facecolor=MINT, edgecolor=TEAL, lw=1.3))
        ax.text(1.0, y + 0.35, title, color=TEAL, fontsize=12, fontweight="bold")
        ax.text(1.0, y - 0.25, desc, color=INK, fontsize=10)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("不适合当主片", color=WAVE, fontsize=13)
    items_bad = [
        ("要死盯的主片", "特写、对话、字幕多 → 穿帮放大"),
        ("头显近眼", "离眼近、可转头，伪立体秒露馅"),
        ("高要求立体影院", "观众付钱买的是真双目"),
        ("深度预算很紧", "第 6 篇舒适区：假深度更易踩线"),
    ]
    for i, (title, desc) in enumerate(items_bad):
        y = 8.2 - i * 2.0
        ax.add_patch(FancyBboxPatch((0.6, y - 0.7), 8.8, 1.6, boxstyle="round,pad=0.12", facecolor=PEACH, edgecolor=WAVE, lw=1.3))
        ax.text(1.0, y + 0.35, title, color=WAVE, fontsize=12, fontweight="bold")
        ax.text(1.0, y - 0.25, desc, color=INK, fontsize=10)

    fig.suptitle("伪立体有用，但别把它当成「免费真 3D」", color=INK, fontsize=13, y=1.03)
    save_fig(fig, "ch08_use_cases.png")


def plot_mine():
    """用户改「改这里」：给定深度，算视差，演示左→右移位与空洞比例。"""
    f = float(MY_FOCAL_PX)
    b = float(MY_BASELINE_M)
    z_fg = float(MY_DEPTH_M)
    if not (10.0 <= f <= 5000.0):
        raise SystemExit("改这里的 MY_FOCAL_PX 请放在 10～5000。")
    if not (0.01 <= b <= 0.5):
        raise SystemExit("改这里的 MY_BASELINE_M 请放在 0.01～0.5 米（约 1～50 cm）。")
    if not (0.3 <= z_fg <= 50.0):
        raise SystemExit("改这里的 MY_DEPTH_M 请放在 0.3～50 米。")

    d_fg = disparity_px(f, b, z_fg)
    left, mask_fg, mask_mid, _, _ = make_left_rgb(100, 160)
    z = make_depth_map(100, 160, mask_fg, mask_mid)
    # 用用户前景深度替换场景前景，背景按比例保持远近关系
    z_bg = max(z_fg * 4.0, z_fg + 2.0)
    z_mid = (z_fg + z_bg) / 2.0
    z2 = np.full_like(z, z_bg)
    z2[int(100 * 0.62) :, :] = (z_fg + z_bg) * 0.55
    z2[mask_mid] = z_mid
    z2[mask_fg] = z_fg
    d_map = disparity_px(f, b, z2)
    right, holes = dibr_shift_right(left, d_map)
    hole_pct = 100.0 * float(holes.mean())

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), layout="constrained")

    ax = axes[0]
    ax.imshow(left, aspect="auto")
    ax.set_title("左眼（2D 原图）", color=WAVE, fontsize=12)
    ax.axis("off")

    ax = axes[1]
    show = right.copy()
    show[holes] = (0.1, 0.1, 0.12)
    ax.imshow(show, aspect="auto")
    ax.set_title(f"合成右眼　空洞 {hole_pct:.1f}%", color=TEAL, fontsize=12)
    ax.axis("off")

    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("你的参数", color=INK, fontsize=12)
    ax.add_patch(FancyBboxPatch((0.5, 2.2), 9.0, 6.2, boxstyle="round,pad=0.15", facecolor=PEACH, edgecolor=WAVE, lw=1.5))
    ax.text(5, 7.6, f"Z_前景 = {z_fg:.2f} m", ha="center", color=INK, fontsize=13)
    ax.text(5, 6.5, f"d ≈ f·B / Z = {d_fg:.2f} px", ha="center", color=TEAL, fontsize=13)
    ax.text(5, 5.3, f"f = {f:.0f} px　B = {b * 100:.1f} cm", ha="center", color=MUTED, fontsize=11)
    ax.text(5, 4.1, f"空洞占比 ≈ {hole_pct:.1f}%", ha="center", color=WAVE, fontsize=12)
    ax.text(5, 2.9, "前景越近 → d 越大 → 洞通常越多", ha="center", color=MUTED, fontsize=10)
    ax.text(5, 0.9, "把 MY_DEPTH_M 改小（更近），再跑一次看洞变多", ha="center", color=MUTED, fontsize=9)

    fig.suptitle("改这里：换前景深度，看视差与空洞怎么变", color=INK, fontsize=12, y=1.04)
    save_fig(fig, "ch08_my_shift.png")
    print(f"你的参数：f={f} px，B={b} m，Z={z_fg} m → d={d_fg:.4f} px，空洞≈{hole_pct:.2f}%")


def self_check():
    f, b = TEXTBOOK_F_PX, TEXTBOOK_B_M

    for z in TEXTBOOK_DEPTHS_M:
        d = disparity_px(f, b, z)
        z2 = depth_from_disparity(f, b, d)
        if abs(z2 - z) > 1e-9:
            raise SystemExit(f"往返不一致：Z={z} → d={d} → Z'={z2}")

    expected = {1.0: 45.5, 2.0: 22.75, 4.0: 11.375, 8.0: 5.6875}
    for z, want_d in expected.items():
        got = disparity_px(f, b, z)
        if abs(got - want_d) > 1e-9:
            raise SystemExit(f"课文点 Z={z} 视差不对：{got} vs {want_d}")

    # DIBR：近处应比远处挪得更多；应产生空洞
    left, mask_fg, mask_mid, _, _ = make_left_rgb(80, 120)
    z = make_depth_map(80, 120, mask_fg, mask_mid)
    d = disparity_px(f, b, z)
    if not (d[mask_fg].mean() > d[mask_mid].mean() > d[~mask_fg & ~mask_mid].mean()):
        raise SystemExit("前景视差应 > 中景 > 背景")
    right, holes = dibr_shift_right(left, d * 1.3)
    if holes.sum() < 10:
        raise SystemExit("移位后应出现可见空洞")
    if right.shape != left.shape:
        raise SystemExit("右图尺寸应与左图一致")

    # 用户区
    d_my = disparity_px(MY_FOCAL_PX, MY_BASELINE_M, MY_DEPTH_M)
    z_my = depth_from_disparity(MY_FOCAL_PX, MY_BASELINE_M, d_my)
    if abs(z_my - MY_DEPTH_M) > 1e-6:
        raise SystemExit("用户参数往返不一致")
    if d_my <= 0:
        raise SystemExit("用户视差应大于 0")

    print("自检通过")


def main():
    use_style()
    plot_pipeline()
    plot_holes_smear()
    plot_fail_cases()
    plot_use_cases()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
