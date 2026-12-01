"""第 10 篇：深度视频降噪鸟瞰——多帧进网络、显式光流 vs 隐式运动。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch10_deep_overview.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch10_deep_overview.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch10_my_deep.png；课文对照图按固定参数重画。

本篇只做概念示意：不训练、不下载大权重、不跑真实深度网络推理。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch10_my_deep.png。
# MY_N_FRAMES：喂给「假想网络」的帧数（建议奇数 3 / 5 / 7）。
# MY_MOTION：物体每帧水平平移像素；越大，越能看出「要对齐」的价值。
# MY_SIGMA：AWGN 标准差（像素 0–1）。
# MY_ALIGN：是否先做教学版整幅对齐再融合（True/False）。
#            True ≈ 显式运动路线的「先 warp」；False ≈ 硬叠邻帧。
MY_N_FRAMES = 5
MY_MOTION = 5
MY_SIGMA = 0.12
MY_ALIGN = True
# ==================

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figures"

SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
PAPER_CARD = "#fffdf8"
GOLD = "#b8860b"
def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_clean(h=72, w=120, bar_x=40, bar_w=14):
    img = np.full((h, w), 0.40, dtype=np.float64)
    for y in (h // 5, 2 * h // 5, 3 * h // 5, 4 * h // 5):
        img[y : y + 1, :] *= 0.82
    x0 = int(round(bar_x))
    x1 = x0 + bar_w
    if x1 > 0 and x0 < w:
        img[:, max(0, x0) : min(w, x1)] = 0.92
    # 右侧细棋盘：方便看出糊 / 拖影
    tile = 5
    for y0 in range(h // 4, 3 * h // 4, tile):
        for x0b in range(w - 28, w - 6, tile):
            if ((y0 // tile) + (x0b // tile)) % 2 == 0:
                img[y0 : y0 + tile, x0b : x0b + tile] = 0.75
            else:
                img[y0 : y0 + tile, x0b : x0b + tile] = 0.25
    return img


def add_awgn(img, sigma, rng):
    if sigma <= 0:
        return img.copy()
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def shift_x(img, dx):
    dx = int(round(dx))
    if dx == 0:
        return img.copy()
    out = np.roll(img, dx, axis=1)
    if dx > 0:
        out[:, :dx] = img[:, :1]
    else:
        out[:, dx:] = img[:, -1:]
    return out


def box(ax, x, y, w, h, text, fc=PAPER_CARD, ec=INK, fs=10, bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.4,
        mutation_aspect=0.3,
    )
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        fontweight=weight,
        wrap=True,
    )


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.4,
            color=color,
        )
    )


def plot_multiframe_in():
    """图 10-1：多帧进网络，输出当前干净帧。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("深度视频降噪在干什么：多帧进，一帧出", fontsize=13, color=INK, pad=8)

    frames = [
        (0.4, "I(t-2)\n含噪"),
        (1.7, "I(t-1)\n含噪"),
        (3.0, "I(t)\n当前"),
        (4.3, "I(t+1)\n含噪"),
        (5.6, "I(t+2)\n含噪"),
    ]
    for i, (x, lab) in enumerate(frames):
        fc = TEAL_SOFT if i == 2 else SOFT
        ec = TEAL if i == 2 else WAVE
        box(ax, x, 2.6, 1.1, 1.5, lab, fc=fc, ec=ec, fs=9, bold=(i == 2))

    box(ax, 7.2, 2.4, 2.2, 1.9, "深度网络\nf_theta\n（已训练好）", fc=TEAL_SOFT, ec=TEAL, fs=11, bold=True)
    box(ax, 10.0, 2.6, 1.5, 1.5, "I_hat(t)\n干净估计", fc=SOFT, ec=WAVE, fs=10, bold=True)

    for x, _ in frames:
        arrow(ax, x + 1.1, 3.35, 7.15, 3.35, TEAL if abs(x - 3.0) < 0.1 else MUTED)
    arrow(ax, 9.45, 3.35, 9.95, 3.35, WAVE)

    ax.text(
        6.0,
        1.3,
        "人话：把前后几帧一起塞进黑盒；黑盒吐出「当前这一帧」去沙后的样子。\n"
        "关键点：它借的是邻帧信息——和时域平均同一哲学，只是「怎么借」换成了网络学出来的规则。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch10_multiframe_in.png")


def plot_explicit_vs_implicit():
    """图 10-2：显式光流路线 vs 隐式运动（FastDVDnet 类）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))

    # 左：显式
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.set_title("A · 显式运动（先对齐再进网）", fontsize=12, color=TEAL, pad=6)
    box(ax, 0.5, 10.0, 9.0, 1.4, "邻帧 + 当前帧", fc=SOFT, ec=WAVE, fs=11)
    box(ax, 0.5, 7.8, 9.0, 1.4, "① 估光流 / 块运动\n（看得见的位移场）", fc=TEAL_SOFT, ec=TEAL, fs=10)
    box(ax, 0.5, 5.6, 9.0, 1.4, "② Warp：把邻帧拧到当前坐标", fc=TEAL_SOFT, ec=TEAL, fs=10)
    box(ax, 0.5, 3.4, 9.0, 1.4, "③ 网络做融合 / 残差去噪", fc=PAPER_CARD, ec=INK, fs=10)
    box(ax, 0.5, 1.2, 9.0, 1.4, "输出 I_hat(t)", fc=SOFT, ec=WAVE, fs=11, bold=True)
    for y0, y1 in ((10.0, 9.2), (7.8, 7.0), (5.6, 4.8), (3.4, 2.6)):
        arrow(ax, 5.0, y0, 5.0, y1, TEAL)
    ax.text(
        5.0,
        0.35,
        "优点：步骤可解释；坏流时你知道该查谁。\n代价：光流错 → 假影；多一段算力与工程。",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        linespacing=1.35,
    )

    # 右：隐式
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.set_title("B · 隐式运动（FastDVDnet 类）", fontsize=12, color=WAVE, pad=6)
    box(ax, 0.5, 10.0, 9.0, 1.4, "邻帧 + 当前帧（不对齐）", fc=SOFT, ec=WAVE, fs=11)
    box(ax, 0.5, 7.2, 9.0, 2.0, "网络内部「自己学」\n怎么把邻帧信息拧过来\n（没有显式光流输出）", fc=SOFT, ec=GOLD, fs=10)
    box(ax, 0.5, 4.6, 9.0, 1.6, "常拆成：单帧去噪 →\n多帧级联再融合", fc=PAPER_CARD, ec=INK, fs=10)
    box(ax, 0.5, 2.4, 9.0, 1.4, "输出 I_hat(t)", fc=SOFT, ec=WAVE, fs=11, bold=True)
    for y0, y1 in ((10.0, 9.2), (7.2, 6.2), (4.6, 3.8)):
        arrow(ax, 5.0, y0, 5.0, y1, WAVE)
    ax.text(
        5.0,
        0.7,
        "优点：省掉独立光流模块；工程更短。\n代价：运动处理像黑盒；极端运动/域外数据更难排查。",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        linespacing=1.35,
    )

    fig.suptitle("两条深度路线：显式光流 vs 隐式运动", fontsize=13, color=INK, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "ch10_explicit_vs_implicit.png")


def plot_fastdvdnet_cascade():
    """图 10-3：FastDVDnet 类「级联」示意（教学版，非原论文复现）。"""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("FastDVDnet 类思路（教学示意）：先单帧，再多帧级联", fontsize=13, color=INK, pad=8)

    # 输入五帧
    xs = [0.3, 1.5, 2.7, 3.9, 5.1]
    labs = ["t−2", "t−1", "t", "t+1", "t+2"]
    for i, (x, lab) in enumerate(zip(xs, labs)):
        fc = TEAL_SOFT if i == 2 else SOFT
        ec = TEAL if i == 2 else WAVE
        box(ax, x, 4.8, 1.0, 1.1, lab, fc=fc, ec=ec, fs=9)

    ax.text(2.9, 4.35, "① 每帧先过「单帧去噪」小网（减轻沙子，方便后面融合）", fontsize=9.5, color=MUTED, ha="center")

    # 中间三组
    groups = [
        (0.8, "块 A\n(t−2..t)"),
        (2.7, "块 B\n(t−1..t+1)"),
        (4.6, "块 C\n(t..t+2)"),
    ]
    for x, lab in groups:
        box(ax, x, 2.7, 1.8, 1.2, lab, fc=TEAL_SOFT, ec=TEAL, fs=9)

    ax.text(3.5, 2.25, "② 滑动窗口：三帧一组，再过「多帧」小网（隐式借用邻帧）", fontsize=9.5, color=MUTED, ha="center")

    box(ax, 8.4, 3.5, 2.4, 1.6, "③ 再融合\n得到 I_hat(t)", fc=SOFT, ec=WAVE, fs=11, bold=True)
    box(ax, 11.4, 3.5, 2.0, 1.6, "干净\n当前帧", fc=PAPER_CARD, ec=INK, fs=11, bold=True)

    arrow(ax, 2.6, 2.7, 8.3, 4.0, TEAL)
    arrow(ax, 3.6, 2.7, 8.3, 4.2, TEAL)
    arrow(ax, 5.5, 2.7, 8.3, 4.0, TEAL)
    arrow(ax, 10.85, 4.3, 11.35, 4.3, WAVE)

    ax.text(
        7.0,
        0.85,
        "记法：不输出光流图，但网络在「多帧小网」里学会了「邻帧怎么帮当前帧」。\n"
        "这叫隐式运动建模——步骤短，但调试时你看不到一张「位移场」可核对。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
        linespacing=1.4,
    )
    save_fig(fig, "ch10_fastdvdnet_cascade.png")


def plot_when_cost():
    """图 10-4：何时值得上深度，代价是什么。"""
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("选型卡片：何时上深度？代价付什么？", fontsize=13, color=INK, pad=6)

    box(ax, 0.4, 6.8, 5.4, 2.6, "", fc=TEAL_SOFT, ec=TEAL)
    ax.text(3.1, 9.0, "更值得试试深度", ha="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(
        3.1,
        7.7,
        "· 噪声大、纹理要留、传统法已经糊边\n"
        "· 有 GPU / NPU，能接受几十毫秒级延迟\n"
        "· 场景与训练分布接近（同类型片源）\n"
        "· 需要端到端「一键成片」管线",
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        linespacing=1.45,
    )

    box(ax, 6.2, 6.8, 5.4, 2.6, "", fc=SOFT, ec=WAVE)
    ax.text(8.9, 9.0, "先别急着上深度", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(
        8.9,
        7.7,
        "· 静止 + 能对齐：时域平均 / 光流融合够用\n"
        "· 只能 CPU、要实时、功耗极紧\n"
        "· 场景很偏（夜景红外、强压缩、CG）\n"
        "· 你必须解释「为什么糊了」给甲方",
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        linespacing=1.45,
    )

    box(ax, 0.4, 1.0, 11.2, 5.0, "", fc=PAPER_CARD, ec=INK)
    ax.text(6.0, 5.5, "你要付的四笔账（概念清单）", ha="center", fontsize=12, color=INK, fontweight="bold")
    costs = [
        ("算力", "推理要比双边滤波 / 简单时域贵一到几个数量级；手机端常要量化与剪枝。"),
        ("数据", "训练需要大量成对或自监督视频；本课不训——但选型时要知道「好模型吃数据」。"),
        ("泛化", "训练分布外（别的相机、别的压缩）可能突然翻车；要准备失败样例复核。"),
        ("可解释", "隐式运动难拆锅；显式光流多一段模块，但出错时更知道查流还是查融合。"),
    ]
    y = 4.55
    for title, body in costs:
        ax.text(0.8, y, title, fontsize=11, color=WAVE, fontweight="bold", va="top")
        ax.text(2.3, y, body, fontsize=10, color=INK, va="top")
        y -= 0.95

    save_fig(fig, "ch10_when_cost.png")


def plot_toy_compare():
    """图 10-5：玩具对照——硬叠 vs 对齐后再平均（示意「显式对齐」的价值）。"""
    h, w = 64, 110
    n = 5
    motion = 6
    sigma = 0.14
    rng = np.random.default_rng(10)
    mid = n // 2
    frames = []
    for i in range(n):
        bar = 36 + (i - mid) * motion
        clean = make_clean(h, w, bar_x=bar)
        frames.append(add_awgn(clean, sigma, rng))

    # 硬叠
    hard = np.mean(np.stack(frames, axis=0), axis=0)
    # 对齐后再平均（用已知整幅平移；教学版「完美光流」）
    aligned = []
    for i, fr in enumerate(frames):
        dx = -(i - mid) * motion  # 拧回当前
        aligned.append(shift_x(fr, dx))
    soft = np.mean(np.stack(aligned, axis=0), axis=0)
    current = frames[mid]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    panels = [
        (current, "当前含噪帧", WAVE),
        (hard, "硬叠邻帧（未对齐）\n拖影 ≈ 没借好运动", GOLD),
        (soft, "先对齐再平均\n（显式运动教学版）", TEAL),
    ]
    for ax, (img, title, color) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.5)
    fig.suptitle(
        "玩具实验：深度网络要解决的，也是「借邻帧又不拖影」——\n"
        "显式路线把对齐拆出来；隐式路线把对齐藏进网络",
        fontsize=11,
        color=INK,
        y=1.05,
    )
    fig.tight_layout()
    save_fig(fig, "ch10_toy_align.png")


def plot_my_deep():
    """改这里：用户可拧帧数 / 运动 / 噪声 / 是否对齐。"""
    h, w = 72, 120
    n = max(3, int(MY_N_FRAMES) | 1)  # 强制奇数感：若偶数仍可用，但中心取 floor
    if n % 2 == 0:
        n += 1
    motion = int(MY_MOTION)
    sigma = float(MY_SIGMA)
    do_align = bool(MY_ALIGN)
    rng = np.random.default_rng(42)
    mid = n // 2

    frames = []
    for i in range(n):
        bar = 42 + (i - mid) * motion
        clean = make_clean(h, w, bar_x=bar)
        frames.append(add_awgn(clean, sigma, rng))

    current = frames[mid]
    if do_align:
        stack = []
        for i, fr in enumerate(frames):
            dx = -(i - mid) * motion
            stack.append(shift_x(fr, dx))
        fused = np.mean(np.stack(stack, axis=0), axis=0)
        fuse_title = f"对齐后平均（N={n}）\n≈ 显式运动教学版"
        fuse_color = TEAL
    else:
        fused = np.mean(np.stack(frames, axis=0), axis=0)
        fuse_title = f"硬叠平均（N={n}）\n未对齐 → 易拖影"
        fuse_color = WAVE

    # 「假想深度」：教学上用「对齐平均 + 轻微空域平滑」示意「网络还可能再抹一点沙」
    # 绝不声称这是真实网络输出
    k = 3
    pad = k // 2
    padded = np.pad(fused, pad, mode="edge")
    deepish = np.zeros_like(fused)
    for y in range(h):
        for x in range(w):
            deepish[y, x] = padded[y : y + k, x : x + k].mean()
    # 与 fused 混合，避免糊过头
    deepish = 0.65 * fused + 0.35 * deepish

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    panels = [
        (current, f"当前含噪\nσ={sigma:.2f}  motion={motion}", WAVE),
        (fused, fuse_title, fuse_color),
        (deepish, "假想「网络再抹一层」\n（示意，非真权重）", GOLD),
    ]
    for ax, (img, title, color) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.5)

    align_txt = "开" if do_align else "关"
    fig.suptitle(
        f"我的深度鸟瞰玩具（只受「改这里」影响）· 对齐={align_txt}",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    save_fig(fig, "ch10_my_deep.png")


def self_check():
    def plain_bar(h, w, bar_x, bar_w=10):
        """自检专用：只有灰底+竖条，避免固定纹理在 warp 后干扰 MSE。"""
        img = np.full((h, w), 0.40, dtype=np.float64)
        x0 = int(round(bar_x))
        img[:, max(0, x0) : min(w, x0 + bar_w)] = 0.92
        return img

    # 1) 多帧堆叠形状
    n, h, w = 5, 32, 48
    mid = n // 2
    motion = 4
    rng = np.random.default_rng(0)
    frames = []
    for i in range(n):
        clean = plain_bar(h, w, bar_x=16 + (i - mid) * motion)
        frames.append(add_awgn(clean, 0.1, rng))
    assert len(frames) == n
    assert frames[0].shape == (h, w)

    # 2) 有运动时：对齐后再平均应对当前干净帧更接近（拖影更少）
    clean_cur = plain_bar(h, w, bar_x=16)
    hard = np.mean(np.stack(frames, 0), 0)
    aligned = [shift_x(fr, -(i - mid) * motion) for i, fr in enumerate(frames)]
    soft = np.mean(np.stack(aligned, 0), 0)
    mse_hard = float(np.mean((hard - clean_cur) ** 2))
    mse_soft = float(np.mean((soft - clean_cur) ** 2))
    assert mse_soft < mse_hard, (mse_soft, mse_hard)

    # 3) 噪声平均：静止时，多帧均值应比单帧更接近干净图
    still = plain_bar(h, w, bar_x=20)
    noisy_stack = np.stack([add_awgn(still, 0.12, rng) for _ in range(7)], 0)
    avg = noisy_stack.mean(0)
    err_one = float(np.mean((noisy_stack[0] - still) ** 2))
    err_avg = float(np.mean((avg - still) ** 2))
    assert err_avg < err_one

    # 4) 「改这里」参数可读
    assert isinstance(MY_ALIGN, (bool, np.bool_))
    assert MY_N_FRAMES >= 3
    assert MY_SIGMA >= 0

    print(
        f"自检：硬叠MSE={mse_hard:.5f}，对齐MSE={mse_soft:.5f}；"
        f"单帧MSE={err_one:.5f}，7帧均值MSE={err_avg:.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_multiframe_in()
    plot_explicit_vs_implicit()
    plot_fastdvdnet_cascade()
    plot_when_cost()
    plot_toy_compare()
    plot_my_deep()
    self_check()


if __name__ == "__main__":
    main()
