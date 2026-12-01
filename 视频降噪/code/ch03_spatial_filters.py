"""第 3 篇：空域入门——模糊、双边、非局部均值。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch03_spatial_filters.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch03_spatial_filters.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch03_my_filters.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch03_my_filters.png。
# MY_SIGMA：加性高斯白噪声标准差（像素值 0–1 标度）。
# MY_BLUR_K：均值 / 高斯核边长（奇数，如 5 / 7 / 9）。
# MY_BILATERAL_D：双边滤波直径（像素，建议 5–15）。
# MY_NLM_H：非局部均值强度 h（OpenCV 的 h；相对 0–255 灰度。
#   经验：σ≈0.12（约 30 灰阶）时，h 可先试 20–30；太小几乎不动，太大开始抹纹）。
MY_SIGMA = 0.12
MY_BLUR_K = 7
MY_BILATERAL_D = 9
MY_NLM_H = 24.0
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_edge_scene(h=128, w=200):
    """合成一张「左暗右亮竖边 + 细纹理」的干净图，方便看出糊边 vs 保边。"""
    img = np.zeros((h, w), dtype=np.float64)
    img[:, : w // 2] = 0.28
    img[:, w // 2 :] = 0.78
    # 竖边上再加一道细亮线，像睫毛 / 字迹
    img[:, w // 2 : w // 2 + 2] = 0.95
    # 两侧各几道水平淡纹，方便看出是否被抹掉
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 2, : w // 2] = np.clip(img[y : y + 2, : w // 2] * 0.7, 0, 1)
        img[y : y + 2, w // 2 :] = np.clip(img[y : y + 2, w // 2 :] * 1.12, 0, 1)
    # 左下角一块棋盘小纹理：非局部均值「找相似」时更好认
    tile = 6
    for y in range(h - 40, h - 8):
        for x in range(8, 40):
            if ((y // tile) + (x // tile)) % 2 == 0:
                img[y, x] = 0.18
            else:
                img[y, x] = 0.38
    return img


def add_awgn(img, sigma, rng):
    noisy = img + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(noisy, 0.0, 1.0)


def to_u8(img01):
    return np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)


def to_01(img_u8):
    return img_u8.astype(np.float64) / 255.0


def mean_blur(img01, k):
    k = max(3, int(k) | 1)  # 强制奇数且至少 3
    return to_01(cv2.blur(to_u8(img01), (k, k)))


def gaussian_blur(img01, k, sigma_space=0.0):
    k = max(3, int(k) | 1)
    return to_01(cv2.GaussianBlur(to_u8(img01), (k, k), sigma_space))


def bilateral(img01, d, sigma_color=40.0, sigma_space=40.0):
    d = max(3, int(d) | 1)
    return to_01(
        cv2.bilateralFilter(to_u8(img01), d, sigma_color, sigma_space)
    )


def nlm(img01, h=10.0, template=7, search=21):
    """OpenCV 快速非局部均值。h 相对 0–255 灰度。"""
    return to_01(
        cv2.fastNlMeansDenoising(
            to_u8(img01),
            None,
            float(h),
            int(template),
            int(search),
        )
    )


def edge_sharpness(img01):
    """用竖边附近的水平梯度峰值粗测「边还利不利」。"""
    h, w = img01.shape
    cx = w // 2
    strip = img01[:, max(0, cx - 8) : min(w, cx + 10)]
    grad = np.abs(np.diff(strip, axis=1))
    return float(np.percentile(grad, 95))


def flat_patch(img01):
    """取左上真正平坦的小块（躲开水平淡纹与棋盘）。"""
    # 水平淡纹大约在 h/5、2h/5…；取 y=4..16、x=10..70 更干净
    return img01[4:16, 10:70]


def flat_std(img01):
    """平坦小块标准差，粗测「沙还剩多少」。"""
    return float(np.std(flat_patch(img01)))


def plot_blur_smear():
    """图 3-1：均值 / 高斯糊边对照。"""
    rng = np.random.default_rng(3)
    clean = make_edge_scene()
    noisy = add_awgn(clean, 0.12, rng)
    mean = mean_blur(noisy, 9)
    gauss = gaussian_blur(noisy, 9, sigma_space=2.5)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2), layout="constrained")
    panels = [
        (axes[0, 0], clean, "干净参考\n竖边 + 细纹 + 小棋盘"),
        (axes[0, 1], noisy, "含噪观测（σ=0.12）\n沙子盖住了边缘"),
        (axes[1, 0], mean, "均值滤波（9×9）\n沙淡了，边糊成灰带"),
        (axes[1, 1], gauss, "高斯滤波（9×9）\n同样糊边，过渡更圆滑"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    # 在均值图上标出糊边区域
    axes[1, 0].annotate(
        "糊边",
        xy=(clean.shape[1] / 2, clean.shape[0] / 2),
        xytext=(clean.shape[1] * 0.72, clean.shape[0] * 0.22),
        color=WAVE,
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5),
    )

    fig.suptitle("朴素平滑：去沙容易，护边很难", fontsize=14, color=INK, y=1.02)
    save_fig(fig, "ch03_blur_smear.png")


def plot_bilateral_idea():
    """图 3-2：双边滤波「距离近 + 颜色像」双门槛示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), layout="constrained")

    # 左：示意——中心像素只认「近且像」的邻居
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("双边：两道门都要过", color=INK, fontsize=13)

    ax.add_patch(
        FancyBboxPatch(
            (0.6, 0.8),
            8.8,
            6.4,
            boxstyle="round,pad=0.15,rounding_size=0.3",
            facecolor=PAPER_CARD,
            edgecolor=INK,
            linewidth=1.4,
        )
    )

    # 左半暗、右半亮背景块
    ax.add_patch(Rectangle((1.0, 1.4), 4.0, 5.2, facecolor="#c8c2b8", edgecolor="none", alpha=0.55))
    ax.add_patch(Rectangle((5.0, 1.4), 4.0, 5.2, facecolor="#efe8dc", edgecolor="none", alpha=0.75))
    ax.plot([5.0, 5.0], [1.4, 6.6], color=WAVE, lw=2.5)

    cx, cy = 4.2, 4.2
    ax.add_patch(Circle((cx, cy), 0.28, facecolor=WAVE, edgecolor=INK, lw=1.2, zorder=5))
    ax.text(cx, cy - 0.7, "中心\n（暗侧）", ha="center", fontsize=10, color=WAVE)

    # 近且像（同侧）——过
    ax.add_patch(Circle((3.2, 5.0), 0.22, facecolor=TEAL, edgecolor=TEAL, lw=1.0, zorder=5))
    ax.text(3.2, 5.55, "近+像 过", ha="center", fontsize=9, color=TEAL)
    ax.add_patch(Circle((3.5, 3.2), 0.22, facecolor=TEAL, edgecolor=TEAL, lw=1.0, zorder=5))

    # 近但不像（跨边）——拒
    ax.add_patch(Circle((5.9, 4.3), 0.22, facecolor=SOFT, edgecolor=WAVE, lw=1.4, zorder=5))
    ax.text(6.5, 4.9, "近但不像 拒", ha="center", fontsize=9, color=WAVE)

    # 像但远——拒
    ax.add_patch(Circle((1.6, 2.2), 0.22, facecolor="#ddd6c8", edgecolor=MUTED, lw=1.2, zorder=5))
    ax.text(1.6, 1.7, "像但远 拒", ha="center", fontsize=9, color=MUTED)

    ax.text(5.0, 7.0, "空间近  ·  亮度像  →  才有投票权", ha="center", fontsize=11, color=TEAL)

    # 右：真实滤波结果局部
    rng = np.random.default_rng(5)
    clean = make_edge_scene(h=100, w=160)
    noisy = add_awgn(clean, 0.13, rng)
    mean = mean_blur(noisy, 9)
    bila = bilateral(noisy, 9, sigma_color=45, sigma_space=45)

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    ax = axes[1]
    ax.set_title("均值糊边 vs 双边保边", color=INK, fontsize=13)
    ax.axis("off")

    ax_a = inset_axes(ax, width="90%", height="40%", loc="upper center", borderpad=1.2)
    ax_b = inset_axes(ax, width="90%", height="40%", loc="lower center", borderpad=1.2)
    ax_a.imshow(mean, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_a.set_title("均值 9×9：边被抹灰", fontsize=11, color=WAVE)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_b.imshow(bila, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_b.set_title("双边：沙少了，竖边还在", fontsize=11, color=TEAL)
    ax_b.set_xticks([])
    ax_b.set_yticks([])

    save_fig(fig, "ch03_bilateral_idea.png")


def plot_nlm_search():
    """图 3-3：非局部均值——在整图找相似小块再平均。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), layout="constrained")

    ax = axes[0]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("非局部：邻居可以「住得很远」", color=INK, fontsize=13)

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.6),
            11.0,
            6.8,
            boxstyle="round,pad=0.12,rounding_size=0.28",
            facecolor=PAPER_CARD,
            edgecolor=INK,
            linewidth=1.4,
        )
    )
    ax.text(6.0, 7.0, "当前帧整张图 = 搜索场", ha="center", fontsize=11, color=MUTED)

    # 参考块（目标）
    ax.add_patch(Rectangle((2.0, 4.2), 1.4, 1.4, facecolor=SOFT, edgecolor=WAVE, lw=2.0))
    ax.text(2.7, 3.7, "参考块", ha="center", fontsize=10, color=WAVE)

    # 相似块们
    for (x, y, ok) in [
        (5.5, 5.2, True),
        (8.2, 4.0, True),
        (9.5, 1.6, True),
        (4.0, 1.4, False),
        (7.0, 2.2, False),
    ]:
        ec = TEAL if ok else MUTED
        fc = TEAL_SOFT if ok else "#eeeae2"
        ax.add_patch(Rectangle((x, y), 1.2, 1.2, facecolor=fc, edgecolor=ec, lw=1.6 if ok else 1.0))
        if ok:
            ax.annotate(
                "",
                xy=(x + 0.6, y + 0.6),
                xytext=(2.7, 4.9),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, alpha=0.7),
            )

    ax.text(6.0, 0.95, "长得像 → 参与平均；不像 → 权重≈0", ha="center", fontsize=11, color=TEAL)

    # 右：滤波结果
    rng = np.random.default_rng(9)
    clean = make_edge_scene(h=100, w=160)
    noisy = add_awgn(clean, 0.13, rng)
    out = nlm(noisy, h=24.0, template=7, search=21)

    ax = axes[1]
    ax.imshow(out, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title("非局部均值结果示意\n平坦区更净，重复纹理可互助", fontsize=12, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    # 标出棋盘区
    ax.add_patch(
        Rectangle((8, 60), 32, 32, fill=False, edgecolor=TEAL, lw=1.6, linestyle="--")
    )
    ax.text(24, 56, "相似小块互相帮忙", color=TEAL, fontsize=10, ha="center")

    save_fig(fig, "ch03_nlm_search.png")


def plot_four_way():
    """图 3-4：含噪 / 均值 / 双边 / 非局部 四联对比。"""
    rng = np.random.default_rng(11)
    clean = make_edge_scene()
    noisy = add_awgn(clean, 0.14, rng)
    mean = mean_blur(noisy, 7)
    bila = bilateral(noisy, 9, sigma_color=50, sigma_space=50)
    nl = nlm(noisy, h=26.0, template=7, search=21)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.4), layout="constrained")
    panels = [
        (axes[0, 0], noisy, "含噪", WAVE),
        (axes[0, 1], mean, "均值 7×7（糊边）", WAVE),
        (axes[1, 0], bila, "双边（保边）", TEAL),
        (axes[1, 1], nl, "非局部均值（找相似）", TEAL),
    ]
    for ax, img, title, color in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        # 小读数：平坦区 std + 边缘锐度
        ax.text(
            0.02,
            0.04,
            f"平坦σ≈{flat_std(img):.3f}  边峰≈{edge_sharpness(img):.3f}",
            transform=ax.transAxes,
            fontsize=9,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=PAPER_CARD, edgecolor=MUTED, alpha=0.9),
        )

    fig.suptitle(
        "同一张含噪图，四种空域刷子（数字越小沙越少；边峰越大边越利）",
        fontsize=13,
        color=INK,
        y=1.02,
    )
    save_fig(fig, "ch03_four_way.png")


def plot_to_bm3d():
    """图 3-5：从「邻域平均」走到 BM3D 的台阶示意。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.6), layout="constrained")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("本篇终点 → 第 6 篇入口：分组再联合滤波", fontsize=14, color=INK, pad=6)

    steps = [
        (0.4, "均值 / 高斯", "附近像素\n一律平均", SOFT, WAVE),
        (3.7, "双边", "近 + 像\n才平均", TEAL_SOFT, TEAL),
        (7.0, "非局部均值", "全图找相似块\n加权平均", TEAL_SOFT, TEAL),
        (10.3, "BM3D 家族", "相似块叠成堆\n联合滤波再聚合", SOFT, WAVE),
    ]
    for x, title, body, face, edge in steps:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.3),
                3.0,
                2.8,
                boxstyle="round,pad=0.12,rounding_size=0.28",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.8,
            )
        )
        ax.text(x + 1.5, 3.5, title, ha="center", fontsize=12, color=edge, fontweight="bold")
        ax.text(x + 1.5, 2.3, body, ha="center", va="center", fontsize=11, color=INK)

    for x0 in (3.4, 6.7, 10.0):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 2.7),
                (x0 + 0.3, 2.7),
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.5,
                color=MUTED,
            )
        )

    ax.text(
        7.0,
        0.55,
        "记住：非局部已经在「找相似」。BM3D 多一步——把相似块捆成一摞一起滤。",
        ha="center",
        fontsize=11,
        color=TEAL,
    )
    save_fig(fig, "ch03_to_bm3d.png")


def plot_my_filters():
    """改这里：按用户参数对比四种结果。"""
    rng = np.random.default_rng(17)
    sigma = float(MY_SIGMA)
    k = max(3, int(MY_BLUR_K) | 1)
    d = max(3, int(MY_BILATERAL_D) | 1)
    h = float(MY_NLM_H)

    clean = make_edge_scene(h=110, w=180)
    noisy = add_awgn(clean, sigma, rng)
    mean = mean_blur(noisy, k)
    gauss = gaussian_blur(noisy, k, sigma_space=0.0)
    bila = bilateral(noisy, d, sigma_color=45, sigma_space=45)
    nl = nlm(noisy, h=h, template=7, search=21)

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8), layout="constrained")
    panels = [
        (axes[0, 0], clean, "干净参考"),
        (axes[0, 1], noisy, f"含噪 σ={sigma:.3f}"),
        (axes[0, 2], mean, f"均值 {k}×{k}"),
        (axes[1, 0], gauss, f"高斯 {k}×{k}"),
        (axes[1, 1], bila, f"双边 d={d}"),
        (axes[1, 2], nl, f"非局部 h={h:.1f}"),
    ]
    for ax, img, title in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("我的空域对比（改这里）", fontsize=13, color=INK)
    save_fig(fig, "ch03_my_filters.png")


def self_check():
    """教学自检：均值糊边；双边 / NLM 更护边；平坦区噪声应下降。"""
    rng = np.random.default_rng(0)
    clean = make_edge_scene(h=96, w=160)
    noisy = add_awgn(clean, 0.14, rng)

    mean = mean_blur(noisy, 9)
    bila = bilateral(noisy, 9, sigma_color=50, sigma_space=50)
    nl = nlm(noisy, h=26.0, template=7, search=21)

    # 1) 平坦区：三种滤波后标准差都应低于含噪（真平坦小块）
    s_noisy = flat_std(noisy)
    s_mean = flat_std(mean)
    s_bila = flat_std(bila)
    s_nl = flat_std(nl)
    assert s_mean < s_noisy * 0.75, (s_mean, s_noisy)
    assert s_bila < s_noisy * 0.9, (s_bila, s_noisy)
    assert s_nl < s_noisy * 0.6, (s_nl, s_noisy)

    # 2) 边缘锐度：均值应明显低于双边与 NLM（糊边）
    e_mean = edge_sharpness(mean)
    e_bila = edge_sharpness(bila)
    e_nl = edge_sharpness(nl)
    e_clean = edge_sharpness(clean)
    assert e_mean < e_bila, (e_mean, e_bila)
    assert e_mean < e_nl, (e_mean, e_nl)
    # 双边边峰应更接近干净图（相对均值）
    assert abs(e_bila - e_clean) < abs(e_mean - e_clean), (e_bila, e_mean, e_clean)

    # 3) 相对干净图的 MSE：双边 / NLM 在「有竖边」场景上通常优于大核均值
    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    m_mean = mse(mean, clean)
    m_bila = mse(bila, clean)
    m_nl = mse(nl, clean)
    assert m_bila < m_mean, (m_bila, m_mean)
    assert m_nl < m_mean, (m_nl, m_mean)

    print(
        f"自检：平坦σ 含噪={s_noisy:.4f} 均值={s_mean:.4f} 双边={s_bila:.4f} NLM={s_nl:.4f}；"
        f"边峰 均值={e_mean:.4f} 双边={e_bila:.4f} NLM={e_nl:.4f}；"
        f"MSE 均值={m_mean:.5f} 双边={m_bila:.5f} NLM={m_nl:.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_blur_smear()
    plot_bilateral_idea()
    plot_nlm_search()
    plot_four_way()
    plot_to_bm3d()
    plot_my_filters()
    self_check()


if __name__ == "__main__":
    main()
