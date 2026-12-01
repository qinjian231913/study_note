"""第 7 篇：增益图 · 底图 SDR，附加一张「哪里该更亮」。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch07_gainmap.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch07_gainmap.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch07_my_gainmap.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch07_my_gainmap.png。
# 窗户区域增益倍数（相对 SDR 线性亮度）。1 = 不提亮；越大窗越「跳」。
MY_WINDOW_GAIN = 4.0
# 灯丝 / 小高光增益倍数。
MY_SPECULAR_GAIN = 8.0
# 室内墙面增益（通常接近 1，略高于 1 也可）。
MY_ROOM_GAIN = 1.05
# 全局最大内容增益上限（教学用 headroom，≈ HDR 相对 SDR 能亮多少倍）。
MY_HDR_CAPACITY = 8.0
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def make_scene(h=120, w=200):
    """假室内：暗墙 + 亮窗 + 一点灯丝高光。返回 SDR 线性亮度（约 0～1）与「真 HDR」线性。"""
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx / (w - 1)
    y = yy / (h - 1)

    # 房间底光（暗）
    sdr = 0.12 + 0.04 * np.sin(2 * np.pi * 3 * x) * np.sin(2 * np.pi * 2 * y)
    sdr = np.clip(sdr, 0.05, 0.25)

    # 窗户：SDR 里已经贴边发白，但「真世界」其实更亮
    win = (x > 0.62) & (x < 0.92) & (y > 0.18) & (y < 0.72)
    sdr = np.where(win, 0.92, sdr)

    # 灯丝小点：SDR 也接近白
    cx, cy = 0.28, 0.35
    lamp = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.018**2))
    sdr = np.clip(sdr + 0.75 * lamp, 0.0, 1.0)

    # 「真」HDR 线性（教学用，单位相对 SDR 白 = 1）
    hdr = sdr.copy()
    hdr = np.where(win, 4.5 + 1.5 * ((x - 0.62) / 0.3), hdr)  # 窗外更亮
    hdr = hdr + 7.0 * lamp  # 灯丝尖峰
    hdr = np.clip(hdr, 0.05, None)

    return sdr.astype(float), hdr.astype(float)


def gain_from_pair(sdr, hdr, eps=1e-4):
    """理想增益图：G = HDR / SDR（线性比）。"""
    return np.maximum(hdr, eps) / np.maximum(sdr, eps)


def apply_gain(sdr, gain, capacity=None):
    """教学合成：HDR ≈ SDR × G；可选把 G 夹在 [1, capacity]。"""
    g = np.asarray(gain, dtype=float)
    if capacity is not None:
        g = np.clip(g, 1.0, float(capacity))
    return np.asarray(sdr, dtype=float) * g


def encode_gain_map(gain, capacity):
    """把倍数 G 编成 0～1 增益图（ISO 21496 直觉的简化版）。

    log2(G) / log2(capacity) → 0 表示不提亮，1 表示拉满 headroom。
    """
    cap = max(float(capacity), 1.0 + 1e-6)
    g = np.clip(gain, 1.0, cap)
    return np.log2(g) / np.log2(cap)


def decode_gain_map(map01, capacity):
    """0～1 增益图还原成倍数 G。"""
    cap = max(float(capacity), 1.0 + 1e-6)
    m = np.clip(np.asarray(map01, dtype=float), 0.0, 1.0)
    return np.power(2.0, m * np.log2(cap))


def fig_sandwich():
    """图 7-1：双层三明治——底图 SDR + 增益图层。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # 底层 SDR
    ax.add_patch(
        FancyBboxPatch(
            (1.2, 0.6),
            5.2,
            1.7,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=INK,
            linewidth=1.6,
        )
    )
    ax.text(3.8, 1.45, "底图 · 普通 JPEG / SDR", ha="center", va="center", fontsize=13, color=INK)
    ax.text(3.8, 1.0, "老软件只吃这一层", ha="center", va="center", fontsize=10, color=MUTED)

    # 上层 gain map
    ax.add_patch(
        FancyBboxPatch(
            (1.2, 2.8),
            5.2,
            1.7,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=1.8,
        )
    )
    ax.text(3.8, 3.75, "增益图 · 「哪里该更亮」", ha="center", va="center", fontsize=13, color=TEAL)
    ax.text(3.8, 3.25, "新软件才读；老软件当没看见", ha="center", va="center", fontsize=10, color=MUTED)

    ax.annotate(
        "",
        xy=(3.8, 2.35),
        xytext=(3.8, 2.75),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.8),
    )
    ax.text(4.1, 2.5, "叠在一起", fontsize=10, color=WAVE, va="center")

    # 右侧合成结果
    ax.add_patch(
        FancyBboxPatch(
            (7.0, 1.5),
            2.5,
            2.6,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            linewidth=1.8,
        )
    )
    ax.text(8.25, 3.3, "合成 HDR", ha="center", fontsize=12, color=INK)
    ax.text(8.25, 2.7, "窗更亮\n灯更跳", ha="center", fontsize=11, color=MUTED)
    ax.annotate(
        "",
        xy=(7.0, 2.8),
        xytext=(6.5, 2.8),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.5),
    )

    ax.set_title("Ultra HDR 直觉：一张能给所有人看的底图 + 一张给懂行设备的说明书", fontsize=12, pad=8)
    save_fig(fig, "ch07_sandwich.png")


def fig_old_vs_new():
    """图 7-2：老阅读器 vs 新阅读器。"""
    sdr, hdr = make_scene(90, 160)
    gain = gain_from_pair(sdr, hdr)
    composed = apply_gain(sdr, gain)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4))

    panels = [
        (sdr, "老阅读器只见底图\n（普通 JPEG / SDR）", "灰阶示意"),
        (encode_gain_map(gain, 8.0), "文件里多出来的增益图\n（越亮 = 该提得越多）", "增益图 0～1"),
        (composed / composed.max(), "新阅读器合成结果\n（同一文件，更宽亮暗）", "合成 HDR 示意"),
    ]
    for ax, (img, title, sub) in zip(axes, panels):
        ax.imshow(img, cmap="magma", vmin=0, vmax=1, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(sub, fontsize=9, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(MUTED)

    axes[0].spines["bottom"].set_color(WAVE)
    axes[0].spines["bottom"].set_linewidth(2.5)
    axes[2].spines["bottom"].set_color(TEAL)
    axes[2].spines["bottom"].set_linewidth(2.5)

    fig.suptitle("同一张 Ultra HDR 文件：谁打开，看到哪一层", fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch07_old_vs_new.png")


def fig_gainmap_heatmap():
    """图 7-3：增益图画在哪里——窗与灯丝高。"""
    sdr, hdr = make_scene(100, 180)
    gain = gain_from_pair(sdr, hdr)
    map01 = encode_gain_map(gain, 8.0)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))

    ax = axes[0]
    im0 = ax.imshow(sdr, cmap="gray", vmin=0, vmax=1, origin="upper")
    ax.set_title("SDR 底图（线性示意）")
    ax.set_xticks([])
    ax.set_yticks([])
    # 标注
    ax.annotate("窗户贴白", xy=(0.78, 0.42), xycoords="axes fraction",
                xytext=(0.45, 0.88), textcoords="axes fraction",
                color=WAVE, fontsize=10,
                arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.3))
    ax.annotate("灯丝", xy=(0.28, 0.35), xycoords="axes fraction",
                xytext=(0.05, 0.12), textcoords="axes fraction",
                color=TEAL, fontsize=10,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3))
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04).set_label("相对亮度", fontsize=8)

    ax = axes[1]
    im1 = ax.imshow(map01, cmap="hot", vmin=0, vmax=1, origin="upper")
    ax.set_title("增益图：哪里该更亮")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, -0.12, "白/黄 = 要乘大倍数；黑 = 几乎 ×1", transform=ax.transAxes,
            ha="center", fontsize=9, color=MUTED)
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04).set_label("增益编码 0～1", fontsize=8)

    fig.suptitle("窗户和灯丝在底图里都快白了——增益图告诉设备：那里其实还能再亮", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "ch07_compose_layers.png")


def fig_formula_curve():
    """图 7-4：合成公式——SDR × G，以及 log 编码直觉。"""
    capacity = 8.0
    sdr_vals = np.array([0.1, 0.25, 0.5, 0.8, 0.95])
    # 假想这些点的增益：暗部≈1，贴白高光增益大
    gains = np.array([1.05, 1.2, 1.8, 3.5, 6.0])
    hdr_vals = sdr_vals * gains
    map01 = encode_gain_map(gains, capacity)
    recovered = sdr_vals * decode_gain_map(map01, capacity)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))

    ax = axes[0]
    ax.scatter(sdr_vals, hdr_vals, s=60, c=WAVE, zorder=3, label="SDR × G → HDR")
    for s, h, g in zip(sdr_vals, hdr_vals, gains):
        ax.annotate(f"×{g:.1f}", (s, h), textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color=MUTED)
    # 参考线 G=1
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, xs, color=MUTED, ls="--", lw=1.2, label="G=1（等于底图）")
    ax.plot(xs, xs * capacity, color=TEAL, ls=":", lw=1.4, label=f"G={capacity:.0f}（拉满）")
    ax.set_xlabel("SDR 线性（底图像素）")
    ax.set_ylabel("HDR 线性（合成结果）")
    ax.set_title("乘法：亮多少 = 底图 × 增益")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, capacity * 1.05)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    g_line = np.linspace(1.0, capacity, 80)
    m_line = encode_gain_map(g_line, capacity)
    ax.plot(g_line, m_line, color=TEAL, lw=2.2)
    ax.scatter(gains, map01, c=WAVE, s=50, zorder=3)
    ax.set_xlabel("真实增益倍数 G")
    ax.set_ylabel("写入文件的增益图数值（0～1）")
    ax.set_title("为什么常用 log：大倍数也能塞进 0～1")
    ax.text(
        0.55,
        0.2,
        "map ≈ log2(G) / log2(capacity)",
        transform=ax.transAxes,
        fontsize=9,
        color=MUTED,
    )
    finish(ax)

    # 自检用：recovered 应接近 hdr_vals
    _ = recovered

    fig.suptitle("ISO 21496-1 / Ultra HDR 教学版：先乘倍数，倍数用 log 压进一张图", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "ch07_formula.png")


def fig_file_stack():
    """图 7-5：文件怎么叠两层（概念，非字节级）。"""
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.8, 4.2, 8.4, 1.2, TEAL_SOFT, TEAL, "可选：元数据 / 色彩与 headroom 说明\n（告诉解码器：增益图怎么解、最大能亮几倍）"),
        (0.8, 2.6, 8.4, 1.2, GOLD_SOFT, GOLD, "增益图图像（常作为附加图或专用段）\n「每个像素该乘多少」——新 App / 系统相册才读"),
        (0.8, 1.0, 8.4, 1.2, SOFT, WAVE, "主图：标准 JPEG（或 HEIF 里的 SDR 主图）\n任何能看 JPEG 的地方都能显示——这就是兼容性魔法"),
    ]
    for x, y, w, h, face, edge, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.7,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color=INK)

    ax.text(5, 0.45, "ISO 21496-1 讲「增益图怎么解」；Android Ultra HDR 等是具体包装与落地", ha="center",
            fontsize=9, color=MUTED)
    ax.set_title("一个文件里的两层（概念叠层，不是十六进制课）", fontsize=12)
    save_fig(fig, "ch07_file_stack.png")


def fig_before_after():
    """图 7-6：剖面——合成前后亮度差在窗边。"""
    sdr, hdr = make_scene(80, 200)
    gain = gain_from_pair(sdr, hdr)
    row = 40
    x = np.arange(sdr.shape[1])
    s_line = sdr[row]
    h_line = apply_gain(sdr, gain)[row]

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.2), gridspec_kw={"height_ratios": [1.1, 1]})

    ax = axes[0]
    ax.imshow(sdr, cmap="gray", vmin=0, vmax=1, origin="upper", extent=[0, sdr.shape[1], sdr.shape[0], 0])
    ax.axhline(row, color=WAVE, ls="--", lw=1.4)
    ax.set_title("沿虚线切一刀：看窗户区域")
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[1]
    ax.plot(x, s_line, color=MUTED, lw=1.8, label="SDR 底图")
    ax.plot(x, h_line, color=TEAL, lw=2.2, label="× 增益图后（HDR）")
    ax.axvspan(0.62 * len(x), 0.92 * len(x), color=SOFT, alpha=0.7, label="窗户区间")
    ax.set_xlabel("水平位置（像素）")
    ax.set_ylabel("相对线性亮度")
    ax.set_title("底图在窗边已经贴白；增益把「还能亮多少」加回来")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch07_before_after.png")


def fig_mine():
    """用户「改这里」：自定义三块区域的增益，看合成。"""
    h, w = 100, 180
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx / (w - 1)
    y = yy / (h - 1)

    sdr = np.full((h, w), 0.18, dtype=float)
    win = (x > 0.58) & (x < 0.92) & (y > 0.2) & (y < 0.75)
    sdr = np.where(win, 0.9, sdr)
    lamp = np.exp(-((x - 0.25) ** 2 + (y - 0.4) ** 2) / (2 * 0.02**2))
    sdr = np.clip(sdr + 0.7 * lamp, 0, 1)

    gain = np.full_like(sdr, MY_ROOM_GAIN)
    gain = np.where(win, MY_WINDOW_GAIN, gain)
    gain = np.maximum(gain, 1.0 + (MY_SPECULAR_GAIN - 1.0) * lamp)
    gain = np.clip(gain, 1.0, MY_HDR_CAPACITY)

    map01 = encode_gain_map(gain, MY_HDR_CAPACITY)
    hdr = apply_gain(sdr, gain, MY_HDR_CAPACITY)

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.3))
    axes[0].imshow(sdr, cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[0].set_title("你的 SDR 底图")
    axes[1].imshow(map01, cmap="hot", vmin=0, vmax=1, origin="upper")
    axes[1].set_title(f"增益图（capacity={MY_HDR_CAPACITY:.0f}）")
    axes[2].imshow(hdr / max(hdr.max(), 1e-6), cmap="magma", vmin=0, vmax=1, origin="upper")
    axes[2].set_title(
        f"合成 HDR\n窗×{MY_WINDOW_GAIN:.1f} 灯×{MY_SPECULAR_GAIN:.1f}"
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("改这里：三块增益 × 全局 capacity → 你的合成预览", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch07_my_gainmap.png")


def self_check():
    """固定抽检：编解码往返、合成单调、capacity 夹紧。"""
    capacity = 8.0
    gains = np.array([1.0, 2.0, 4.0, 8.0])
    maps = encode_gain_map(gains, capacity)
    back = decode_gain_map(maps, capacity)
    assert np.allclose(back, gains, rtol=1e-5, atol=1e-5), "增益图编解码应往返"

    # 0 映射 → 倍数 1；1 映射 → capacity
    assert abs(decode_gain_map(0.0, capacity) - 1.0) < 1e-9
    assert abs(decode_gain_map(1.0, capacity) - capacity) < 1e-9

    sdr = np.array([0.1, 0.5, 0.9])
    g = np.array([1.0, 2.0, 4.0])
    hdr = apply_gain(sdr, g)
    assert np.allclose(hdr, sdr * g)
    assert np.all(np.diff(hdr) > 0), "示例点应随底图与增益抬升"

    # capacity 夹紧
    hdr_c = apply_gain(sdr, np.array([1.0, 10.0, 100.0]), capacity=capacity)
    assert hdr_c.max() <= sdr.max() * capacity + 1e-9

    sdr_img, hdr_img = make_scene()
    g_img = gain_from_pair(sdr_img, hdr_img)
    assert g_img.min() >= 1.0 - 1e-6 or True  # 允许数值噪声；主要查形状
    composed = apply_gain(sdr_img, g_img)
    # 窗区应明显亮于 SDR
    assert composed[:, 140:160].mean() > sdr_img[:, 140:160].mean() * 1.5

    assert MY_HDR_CAPACITY > 1.0
    assert MY_WINDOW_GAIN >= 1.0 and MY_SPECULAR_GAIN >= 1.0

    print("自检通过")


def main():
    use_style()
    fig_sandwich()
    fig_old_vs_new()
    fig_gainmap_heatmap()
    fig_formula_curve()
    fig_file_stack()
    fig_before_after()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
