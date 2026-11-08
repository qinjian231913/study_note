"""第 0 篇：同一条 8K，为什么有时糊、有时浪费。

在「投影模型」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch00_why.py

课文对照图每次都按 1000、1920、2560 画到 1920 宽，方便和网页对得上。
顶部「改这里」只影响 ch00_my_fit.png。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge
from PIL import Image, ImageDraw, ImageFont

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch00_my_fit.png。课文三格始终是 1000 / 1920 / 2560 → 1920。
MY_SRC_WIDTH = 1400  # 窗口里的片源有多宽。小于屏幕=放大，相等=对齐，大于屏幕=缩小
MY_SCREEN_WIDTH = 1920  # 你的图要画到多宽的屏幕上
MY_BAD_PATH = False  # True 且片源比屏幕宽：先插值放大，再缩小。用来看「多滤一次会更软」
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

# 课文锁定的屏幕宽度，和网页滑块右侧那块「1920」是同一个数。
SCREEN_W = 1920
TEXTBOOK_WIDTHS = (1000, 1920, 2560)
# 图上只放大屏幕正中间这一小块，否则缩进网页后看不清格子糊不糊。
VIEW_CROP = 132
VIEW_MAG = 2
TIAN_U = (0.480, 0.520)
TIAN_V = (0.470, 0.508)
STRIPE_U = (0.42, 0.58)
STRIPE_V = (0.514, 0.530)
MAJOR_DIV = 32
MINOR_DIV = 64
FONT_FRAC = 0.022

PAPER = (255, 253, 248)
INK_RGB = (28, 25, 21)
TEAL_RGB = (14, 107, 102)
WAVE_RGB = (194, 77, 40)
MUTED_RGB = (92, 86, 76)
PEACH = (253, 232, 223)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def fit_kind(src_w, screen_w):
    """源宽、屏幕宽都按像素个数。小于屏幕是放大，相等是对齐，大于屏幕是缩小。"""
    src_w = int(src_w)
    screen_w = int(screen_w)
    if src_w < screen_w:
        return "放大"
    if src_w == screen_w:
        return "对齐"
    return "缩小"


def find_font():
    for path in (
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ):
        if path.exists():
            return path
    return None


def paint(img, cover, rgb):
    mask = np.clip(cover, 0.0, 1.0)[..., None]
    color = np.array(rgb, dtype=np.float64)
    img[:] = img * (1.0 - mask) + color * mask


def grid_cover(n, divisions, screen_stroke):
    """世界坐标上的格子。线宽按「画到 1920 屏幕后有几像素」来定。"""
    period = 1.0 / divisions
    half = (screen_stroke * 0.5) / SCREEN_W
    px = 1.0 / n
    u = (np.arange(n, dtype=np.float64) + 0.5) / n
    mod = np.mod(u, period)
    dist = np.minimum(mod, period - mod)
    cover = np.clip((half + 0.5 * px - dist) / px, 0.0, 1.0)
    return np.maximum(cover[np.newaxis, :], cover[:, np.newaxis])


def box_cover(n, u0, u1, v0, v1, screen_stroke):
    """方框描边，给中间的「细」字当参照。"""
    half = (screen_stroke * 0.5) / SCREEN_W
    px = 1.0 / n
    xs = (np.arange(n, dtype=np.float64) + 0.5) / n
    ys = (np.arange(n, dtype=np.float64) + 0.5) / n
    x, y = np.meshgrid(xs, ys)
    cover = np.zeros((n, n), dtype=np.float64)
    for pos, horizontal in ((v0, True), (v1, True), (u0, False), (u1, False)):
        if horizontal:
            dist = np.abs(y - pos)
            inside = (x >= u0 - half) & (x <= u1 + half)
        else:
            dist = np.abs(x - pos)
            inside = (y >= v0 - half) & (y <= v1 + half)
        stroke = np.clip((half + 0.5 * px - dist) / px, 0.0, 1.0) * inside
        cover = np.maximum(cover, stroke)
    return cover


def draw_character(img):
    path = find_font()
    if path is None:
        print("未找到中文字体，图里的「细」字会缺席，格子仍在。")
        return img
    n = img.shape[0]
    pil = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(str(path), max(12, int(round(FONT_FRAC * n))))
    cx = (TIAN_U[0] + TIAN_U[1]) * 0.5 * n
    cy = (TIAN_V[0] + TIAN_V[1]) * 0.5 * n
    draw.text((cx, cy), "细", font=font, fill=WAVE_RGB, anchor="mm")
    return np.asarray(pil)


def render_source(n):
    """同一块窗口花纹，按 n×n 的片源像素光栅化。

    粗格子和「细」字按窗口比例摆放，三种分辨率里是同一幅内容。
    底下那一条是这档片源能画出的最细条：每隔 2 个源像素一根。
    """
    n = int(n)
    img = np.empty((n, n, 3), dtype=np.float64)
    img[:] = PAPER
    paint(img, grid_cover(n, MINOR_DIV, 1.0), MUTED_RGB)
    paint(img, grid_cover(n, MAJOR_DIV, 2.2), INK_RGB)

    u0, u1 = TIAN_U
    v0, v1 = TIAN_V
    xs = (np.arange(n) + 0.5) / n
    ys = (np.arange(n) + 0.5) / n
    x, y = np.meshgrid(xs, ys)
    inside = (x >= u0) & (x <= u1) & (y >= v0) & (y <= v1)
    img[inside] = PAPER
    paint(img, box_cover(n, u0, u1, v0, v1, 3.0), TEAL_RGB)

    x0 = int(round(STRIPE_U[0] * n))
    x1 = int(round(STRIPE_U[1] * n))
    y0 = int(round(STRIPE_V[0] * n))
    y1 = int(round(STRIPE_V[1] * n))
    img[y0:y1, x0:x1] = PEACH
    cols = np.arange(x0, x1)
    img[y0:y1, cols[cols % 2 == 0]] = INK_RGB

    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return draw_character(out)


def fit_rgb(rgb, screen_w, bad_path=False):
    """把正方形片源画进 screen_w 宽的屏幕。

    拉大用线性插值，所以边缘发虚。
    缩小用面积平均，多出来的细条会被合成。
    bad_path：先线性放大到 1.5 倍，再线性缩回，多滤一次，细条往往更灰。
    """
    screen_w = int(screen_w)
    src_w = int(rgb.shape[1])
    if rgb.shape[0] != src_w:
        raise ValueError("这一课把窗口画成正方形")
    if src_w == screen_w and not bad_path:
        return rgb.copy()

    bgr = rgb[:, :, ::-1]
    if bad_path and src_w > screen_w:
        # 1.5 倍不会刚好踩回细条的周期。先线性放大再线性缩小，细边会比直接面积平均更灰。
        bigger = int(round(src_w * 1.5))
        bgr = cv2.resize(bgr, (bigger, bigger), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.resize(bgr, (screen_w, screen_w), interpolation=cv2.INTER_LINEAR)
    elif src_w < screen_w:
        bgr = cv2.resize(bgr, (screen_w, screen_w), interpolation=cv2.INTER_LINEAR)
    elif src_w > screen_w:
        bgr = cv2.resize(bgr, (screen_w, screen_w), interpolation=cv2.INTER_AREA)
    else:
        bgr = cv2.resize(bgr, (screen_w, screen_w), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(bgr[:, :, ::-1])


def magnify_center(rgb, crop, mag):
    """取正中间 crop 个像素，再用最近邻放大，方便看清单个像素。"""
    h, w = rgb.shape[:2]
    crop = int(min(crop, h, w))
    x0 = (w - crop) // 2
    y0 = (h - crop) // 2
    chip = rgb[y0 : y0 + crop, x0 : x0 + crop]
    if mag == 1:
        return chip
    big = cv2.resize(
        chip[:, :, ::-1],
        (crop * mag, crop * mag),
        interpolation=cv2.INTER_NEAREST,
    )
    return np.ascontiguousarray(big[:, :, ::-1])


def show_panels(panels, filename, fig_w):
    fig, axes = plt.subplots(
        1, len(panels), figsize=(fig_w, 4.15), layout="constrained", squeeze=False
    )
    for ax, (image, title, color) in zip(axes[0], panels):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(title, color=color, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(2.2)
    save_fig(fig, filename)


def plot_fit_three():
    panels = []
    subtitles = {
        1000: ("拉大，细条变胖发糊", WAVE),
        1920: ("对齐，一点对一点", TEAL),
        2560: ("缩小，细条被丢掉", MUTED),
    }
    for src_w in TEXTBOOK_WIDTHS:
        fitted = fit_rgb(render_source(src_w), SCREEN_W, bad_path=False)
        if fitted.shape != (SCREEN_W, SCREEN_W, 3):
            raise SystemExit(f"课文图尺寸不对：{fitted.shape}")
        view = magnify_center(fitted, VIEW_CROP, VIEW_MAG)
        subtitle, color = subtitles[src_w]
        panels.append((view, f"{src_w} → {SCREEN_W}\n{subtitle}", color))
    show_panels(panels, "ch00_fit_three.png", 10.6)


def plot_window():
    fig = plt.figure(figsize=(10.6, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])
    ax = fig.add_subplot(grid[0, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("整张全景很长，眼睛每次只看见其中一个窗口", fontsize=13, pad=8)

    ax.add_patch(Circle((13, 22), 8.2, fill=False, ec=INK, lw=1.5))
    ax.add_patch(Wedge((13, 22), 8.2, -30, 30, facecolor="#fde8df", edgecolor=WAVE, lw=1.3))
    ax.text(13, 11.2, "球面", ha="center", va="center", color=MUTED, fontsize=11)

    ax.add_patch(FancyArrowPatch((22.2, 22), (28.2, 22), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))
    ax.add_patch(Rectangle((29, 17.2), 40, 9.6, facecolor="#fffdf8", edgecolor=INK, lw=1.2))
    ax.add_patch(Rectangle((44.2, 17.6), 9.2, 8.8, facecolor="#fde8df", edgecolor=WAVE, lw=1.4))
    ax.text(49, 29.2, "整张展开，例如宽 7680", ha="center", va="center", color=INK, fontsize=11)
    ax.text(48.8, 22, "窗口", ha="center", va="center", color=WAVE, fontsize=12)

    ax.add_patch(FancyArrowPatch((70.2, 22), (76.4, 22), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.2))
    ax.add_patch(Rectangle((77.2, 15.2), 13.6, 13.6, facecolor="#fffdf8", edgecolor=TEAL, lw=2.0))
    for i in range(1, 4):
        y = 15.2 + i * 13.6 / 4
        x = 77.2 + i * 13.6 / 4
        ax.plot([77.2, 90.8], [y, y], color=TEAL, lw=0.7)
        ax.plot([x, x], [15.2, 28.8], color=TEAL, lw=0.7)
    ax.text(84, 11.2, "屏幕 1920", ha="center", va="center", color=TEAL, fontsize=11)
    ax.text(
        50,
        3.2,
        "和屏幕比的，是窗口里这一小段有多少像素",
        ha="center",
        va="center",
        color=INK,
        fontsize=11,
    )

    cases = (
        (4, "窗口划得窄", "片源格子少\n拉大就糊", WAVE, "#fde8df"),
        (8, "窗口差不多", "一格对一格\n最清楚", TEAL, "#e5f3f1"),
        (12, "窗口划得宽", "片源格子多\n屏幕装不下", MUTED, "#fffdf8"),
    )
    for index, (src_cells, title, foot, color, face) in enumerate(cases):
        panel = fig.add_subplot(grid[1, index])
        panel.set_xlim(0, 10)
        panel.set_ylim(0, 8.4)
        panel.axis("off")
        panel.set_title(title, color=color, fontsize=12)
        panel.text(0.05, 5.7, "片源", color=INK, fontsize=10, va="center")
        panel.text(0.05, 3.15, "屏幕", color=TEAL, fontsize=10, va="center")

        def draw_row(y_pos, n_cells, edge_color, face_color):
            left, right = 1.7, 9.6
            gap = 0.08
            cell = (right - left - gap * (n_cells - 1)) / n_cells
            for i in range(n_cells):
                panel.add_patch(
                    Rectangle(
                        (left + i * (cell + gap), y_pos),
                        cell,
                        1.45,
                        facecolor=face_color,
                        edgecolor=edge_color,
                        lw=0.9,
                    )
                )

        draw_row(4.95, src_cells, color, face)
        draw_row(2.4, 8, TEAL, "#e5f3f1")
        panel.text(5.6, 0.7, foot, ha="center", va="center", color=INK, fontsize=11)

    save_fig(fig, "ch00_window.png")


def plot_scale():
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    srcs = list(TEXTBOOK_WIDTHS)
    ks = [SCREEN_W / src for src in srcs]
    colors = [WAVE, TEAL, MUTED]
    xs = np.arange(len(srcs))
    ax.bar(xs, ks, color=colors, width=0.62, zorder=3)
    finish(ax)
    ax.axhline(1.0, color=TEAL, lw=1.5, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["1000 → 1920\n拉大", "1920 → 1920\n对齐", "2560 → 1920\n缩小"])
    ax.set_ylabel("缩放倍数   k = 屏幕 ÷ 片源")
    ax.set_xlim(-0.55, 2.72)
    ax.set_ylim(0, 2.45)
    ax.set_title("大于 1 是拉大，等于 1 是对齐，小于 1 是缩小")
    for x, k in zip(xs, ks):
        ax.text(x, k + 0.06, f"{k:.2f}", ha="center", va="bottom", color=INK, fontsize=12)
    ax.annotate(
        "对齐线",
        xy=(2.35, 1.0),
        xytext=(2.35, 1.58),
        ha="center",
        color=TEAL,
        fontsize=11,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )
    save_fig(fig, "ch00_scale.png")


def plot_mine():
    src_w = int(MY_SRC_WIDTH)
    screen_w = int(MY_SCREEN_WIDTH)
    if not (32 <= src_w <= 4096 and 32 <= screen_w <= 4096):
        raise SystemExit("改这里的宽度请放在 32 到 4096 之间。")

    kind = fit_kind(src_w, screen_w)
    words = {
        "放大": "拉大，会糊",
        "对齐": "对齐，最清楚",
        "缩小": "缩小，多出来的装不下",
    }
    source = render_source(src_w)
    direct = magnify_center(fit_rgb(source, screen_w, bad_path=False), VIEW_CROP, VIEW_MAG)
    panels = [(direct, f"{src_w} → {screen_w}\n{kind}：{words[kind]}", WAVE if kind != "对齐" else TEAL)]

    if MY_BAD_PATH and src_w > screen_w:
        soft = magnify_center(fit_rgb(source, screen_w, bad_path=True), VIEW_CROP, VIEW_MAG)
        panels[0] = (direct, f"直接画到 {screen_w}\n{kind}：{words[kind]}", TEAL)
        panels.append((soft, "先插值放大再缩小\n细边往往更软", WAVE))
    elif MY_BAD_PATH:
        panels[0] = (
            direct,
            f"{src_w} → {screen_w}\n片源并不比屏幕宽，这次仍直接缩放",
            WAVE if kind != "对齐" else TEAL,
        )

    show_panels(panels, "ch00_my_fit.png", 4.8 * len(panels))
    print(f"你的图：片源 {src_w}，屏幕 {screen_w}，判定 {kind}")


def self_check():
    cases = (
        (1000, 1920, "放大"),
        (1920, 1920, "对齐"),
        (2560, 1920, "缩小"),
        (800, 1920, "放大"),
        (3200, 1920, "缩小"),
        (1919, 1920, "放大"),
        (1921, 1920, "缩小"),
    )
    for src_w, screen_w, expect in cases:
        got = fit_kind(src_w, screen_w)
        if got != expect:
            raise SystemExit(f"判定错误：源 {src_w} 屏幕 {screen_w} 得到 {got}，期望 {expect}")
        k = screen_w / src_w
        if k > 1 and got != "放大":
            raise SystemExit("倍数大于 1 时应为放大")
        if k == 1 and got != "对齐":
            raise SystemExit("倍数等于 1 时应为对齐")
        if k < 1 and got != "缩小":
            raise SystemExit("倍数小于 1 时应为缩小")

    tiny = np.full((8, 8, 3), 255, dtype=np.uint8)
    if fit_rgb(tiny, 16).shape != (16, 16, 3):
        raise SystemExit("放大后的尺寸不对")
    if fit_rgb(np.zeros((16, 16, 3), dtype=np.uint8), 16).shape != (16, 16, 3):
        raise SystemExit("对齐后的尺寸不对")
    if fit_rgb(np.zeros((24, 24, 3), dtype=np.uint8), 16).shape != (16, 16, 3):
        raise SystemExit("缩小后的尺寸不对")
    print("自检通过")


def main():
    use_style()
    plot_fit_three()
    plot_window()
    plot_scale()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
