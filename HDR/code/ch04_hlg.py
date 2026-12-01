"""第 4 篇：HLG · 一条曲线照顾两拨观众。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch04_hlg.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch04_hlg.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch04_my_hlg.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch04_my_hlg.png。
# 场景相对光：参考白（漫反射白）= 1；高光可到约 12（约 1200%）。
MY_SCENE_PEAK_REL = 8.0
# HDR 屏峰值（nit）：教学示意，用来画「相对 → 显示」的系统伽马弯。
MY_HDR_PEAK = 1000.0
# 系统伽马微调：越大，高光相对中间调越「跳」；1.0 近似更平。
MY_SYSTEM_GAMMA = 1.2
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
BLUEISH = "#3d5a80"

# Rec.2100 / ARIB STD-B67 教学用节点系数
HLG_A = 0.17883277
HLG_B = 1.0 - 4.0 * HLG_A
HLG_C = 0.5 - HLG_A * np.log(4.0 * HLG_A)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def hlg_oetf(E):
    """场景相对光 E → HLG 代码值 E'（约 0～1）。

    E = 1 对应参考白（漫反射白），映到 E' = 0.5。
    E 可到约 12（高光）。教学用 BT.2100 标准式。
    """
    E = np.asarray(E, dtype=float)
    out = np.empty_like(E, dtype=float)
    low = E <= 1.0
    out[low] = 0.5 * np.sqrt(np.clip(E[low], 0.0, None))
    high = ~low
    out[high] = HLG_A * np.log(np.maximum(E[high] - HLG_B, 1e-12)) + HLG_C
    return np.clip(out, 0.0, 1.0)


def hlg_inverse_oetf(Ep):
    """HLG 代码值 E' → 场景相对光 E。"""
    Ep = np.asarray(Ep, dtype=float)
    out = np.empty_like(Ep, dtype=float)
    low = Ep <= 0.5
    out[low] = np.square(2.0 * np.clip(Ep[low], 0.0, None))
    high = ~low
    out[high] = np.exp((Ep[high] - HLG_C) / HLG_A) + HLG_B
    return np.maximum(out, 0.0)


def hlg_system_gamma(Lw):
    """按屏峰粗算系统伽马（BT.2100 教学近似）。

    Lw：显示峰值亮度（nit）。1000 nit 附近约 1.2。
    """
    Lw = max(float(Lw), 1.0)
    return 1.2 + 0.42 * np.log10(Lw / 1000.0)


def hlg_ootf(E, Lw, gamma=None):
    """相对场景光 → 显示端相对亮度（0～1 再乘屏峰）。

    白话：先把场景光按 HLG 编成代码，再按系统伽马弯一下，
    让同一条相对信号在不同峰值的屏上「看起来」合理。
    """
    E = np.asarray(E, dtype=float)
    if gamma is None:
        gamma = hlg_system_gamma(Lw)
    # 教学简化：对归一化场景光做系统伽马，再按峰值缩放
    # 参考白 E=1 大致落在「不炸脸」的区域
    yn = np.power(np.clip(E / 12.0, 0.0, 1.0), float(gamma))
    # 让参考白附近更接近「纸白」量级：缩放使 E=1 对应约 min(100, 0.25*Lw)/Lw
    # 上面按 /12 归一会把白压太暗；改用分段示意：
    #   E≤1：按幂次落到纸白；E>1：吃满高光余量
    paper_frac = min(100.0, 0.25 * float(Lw)) / float(Lw)
    head = max(1.0 - paper_frac, 1e-6)
    base = paper_frac * np.power(np.clip(E, 0.0, None) / 1.0, float(gamma))
    # 高光：相对光到 12 渐近贴满
    excess = np.maximum(E - 1.0, 0.0)
    shoulder = head * (excess / (excess + 3.0))
    y = np.where(E <= 1.0, np.clip(base, 0.0, paper_frac), paper_frac + shoulder)
    return np.clip(y, 0.0, 1.0) * float(Lw)


def sdr_gamma_preview(E):
    """把 HLG 代码值「当 SDR 伽马信号」粗看时的预览亮度（0～100 nit）。

    设计意图示意：下半段像伽马，老电视直接当普通信号播，脸不过分怪。
    """
    Ep = hlg_oetf(E)
    # 粗暴：当 2.2 伽马解码到 100 nit 满白
    lin = np.power(np.clip(Ep, 0.0, 1.0), 2.2)
    return lin * 100.0


def fig_hybrid_shape():
    """图 4-1：Hybrid = 下半伽马感 + 上半对数。"""
    E = np.linspace(0.0, 12.0, 800)
    Ep = hlg_oetf(E)
    # 对照：若全程纯 sqrt（像下半段延伸）
    pure_sqrt = 0.5 * np.sqrt(np.clip(E, 0.0, None))
    pure_sqrt = np.clip(pure_sqrt, 0.0, 1.2)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(E, Ep, color=WAVE, lw=2.6, label="HLG OETF（编码）", zorder=3)
    ax.plot(E, pure_sqrt, color=MUTED, lw=1.4, ls="--", label="若下半 sqrt 一直延伸", zorder=2)
    ax.axvline(1.0, color=TEAL, ls=":", lw=1.5)
    ax.axhline(0.5, color=TEAL, ls=":", lw=1.5)
    ax.scatter([1.0], [0.5], s=60, color=TEAL, zorder=4)
    ax.annotate(
        "参考白 E=1 → 代码 0.5\n（分界：下半像伽马，上半走对数）",
        xy=(1.0, 0.5),
        xytext=(3.2, 0.28),
        fontsize=10,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=TEAL),
    )
    ax.fill_betweenx([0, 0.5], 0, 1, color=TEAL_SOFT, alpha=0.55, zorder=0)
    ax.fill_between([1, 12], 0.5, 1.05, color=SOFT, alpha=0.45, zorder=0)
    ax.text(0.35, 0.12, "下半：sqrt\n像 SDR 伽马感", fontsize=10, color=TEAL)
    ax.text(6.5, 0.78, "上半：对数\n留高光台阶", fontsize=10, color=WAVE)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("场景相对光 E（参考白 = 1，高光可到 ≈12）")
    ax.set_ylabel("HLG 代码值 E′（约 0～1）")
    ax.set_title("Hybrid Log-Gamma：一半像老伽马，一半像对数")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    finish(ax)
    save_fig(fig, "ch04_hybrid_shape.png")


def fig_relative_scene():
    """图 4-2：相对场景光 vs 绝对 nit（对照 PQ 思路）。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))

    # 左：HLG 相对
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("HLG：相对场景光", color=INK, pad=8)
    boxes = [
        (0.6, 6.8, 3.6, 2.0, SOFT, "摄像机\n看见的相对亮暗"),
        (0.6, 3.6, 3.6, 2.0, TEAL_SOFT, "写成 HLG 代码\n（白≈0.5，高光往上）"),
        (0.6, 0.5, 3.6, 2.0, "#fff3d6", "显示端再决定\n「这台屏用多少 nit」"),
    ]
    for x, y, w, h, fc, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=WAVE, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color=INK)
    for y0, y1 in ((6.8, 5.6), (3.6, 2.5)):
        ax.annotate("", xy=(2.4, y1), xytext=(2.4, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
    ax.text(5.2, 5.0, "不钉死\n「代码=多少 nit」", fontsize=10, color=MUTED, ha="left")

    # 右：PQ 绝对（对照，不混称）
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("PQ（对照）：绝对显示光", color=INK, pad=8)
    boxes = [
        (0.6, 6.8, 3.6, 2.0, SOFT, "母带定好\n「这块要几 nit」"),
        (0.6, 3.6, 3.6, 2.0, TEAL_SOFT, "PQ 代码对应 nit\n绝对标定"),
        (0.6, 0.5, 3.6, 2.0, "#fff3d6", "屏不够亮就\n再做色调映射"),
    ]
    for x, y, w, h, fc, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=TEAL, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color=INK)
    for y0, y1 in ((6.8, 5.6), (3.6, 2.5)):
        ax.annotate("", xy=(2.4, y1), xytext=(2.4, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
    ax.text(5.2, 5.0, "代码值本身\n就在说 nit", fontsize=10, color=MUTED, ha="left")

    fig.suptitle("同一句话的两种尺子：相对 vs 绝对（不要混称）", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch04_relative_scene.png")


def fig_sdr_compat():
    """图 4-3：同一路 HLG，SDR 粗看 vs HDR 展开。"""
    x = np.linspace(0, 1, 400)
    # 合成相对场景：室内 + 窗外高光
    indoor = 0.25 + 0.35 * np.sin(2 * np.pi * 2.5 * x) ** 2
    outdoor = 1.2 + 6.5 * np.exp(-((x - 0.72) ** 2) / (2 * 0.04**2))
    outdoor += 3.0 * np.exp(-((x - 0.55) ** 2) / (2 * 0.025**2))
    blend = 1 / (1 + np.exp(-(x - 0.42) * 22))
    E = indoor * (1 - blend) + outdoor * blend

    sdr = sdr_gamma_preview(E)
    hdr = hlg_ootf(E, Lw=1000.0, gamma=1.2)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})

    ax = axes[0]
    ax.plot(x, E, color=MUTED, lw=1.8, label="场景相对光 E")
    ax.axhline(1.0, color=TEAL, ls="--", lw=1.2, label="参考白 E=1")
    ax.set_ylabel("相对光 E")
    ax.set_title("同一条 HLG 信号：场景侧")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    ax = axes[1]
    ax.plot(x, sdr, color=WAVE, lw=2.2, label="当 SDR 粗看（≈100 nit 满白）")
    ax.plot(x, hdr, color=TEAL, lw=2.2, label="HDR 屏展开（峰≈1000 nit）")
    ax.axhline(100, color=GOLD, ls=":", lw=1.2)
    ax.set_ylabel("显示亮度（nit，示意）")
    ax.set_xlabel("室内 → 窗外")
    ax.set_title("兼容意图：老电视能「凑合看」，HDR 电视高光还能再跳")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch04_sdr_compat.png")


def fig_broadcast_why():
    """图 4-4：广播/直播为何爱一条链路两拨观众。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.4, 2.6), 2.8, 2.2, boxstyle="round,pad=0.1", fc=SOFT, ec=WAVE, lw=1.4))
    ax.text(1.8, 3.7, "演播 / 现场\n一路 HLG", ha="center", va="center", fontsize=11, color=INK)

    ax.annotate("", xy=(4.2, 3.7), xytext=(3.3, 3.7), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))
    ax.text(3.75, 4.15, "一条上行", fontsize=9, color=MUTED, ha="center")

    ax.add_patch(FancyBboxPatch((4.3, 2.6), 2.6, 2.2, boxstyle="round,pad=0.1", fc=TEAL_SOFT, ec=TEAL, lw=1.4))
    ax.text(5.6, 3.7, "分发网络\n（少转码）", ha="center", va="center", fontsize=11, color=INK)

    # 分叉
    ax.annotate("", xy=(8.2, 5.2), xytext=(7.0, 4.2), arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5))
    ax.annotate("", xy=(8.2, 2.2), xytext=(7.0, 3.2), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5))

    ax.add_patch(FancyBboxPatch((8.2, 4.4), 3.3, 1.8, boxstyle="round,pad=0.1", fc=SOFT, ec=WAVE, lw=1.3))
    ax.text(9.85, 5.3, "SDR 观众\n直接当「还行的 SDR」看", ha="center", va="center", fontsize=10, color=INK)

    ax.add_patch(FancyBboxPatch((8.2, 1.2), 3.3, 1.8, boxstyle="round,pad=0.1", fc=TEAL_SOFT, ec=TEAL, lw=1.3))
    ax.text(9.85, 2.1, "HDR 观众\n展开高光、更跳", ha="center", va="center", fontsize=10, color=INK)

    ax.text(
        6.0,
        0.45,
        "直播怕的是：同一场要喂两种电视，却来不及做两套母带 / 两套映射。",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    ax.set_title("广播爱 HLG 的直觉：一条信号，两拨观众", color=INK, fontsize=13, pad=6)
    save_fig(fig, "ch04_broadcast_why.png")


def fig_pq_hlg_compare():
    """图 4-5：和 PQ 选型对照（勿混称）。"""
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # 表头
    ax.add_patch(Rectangle((0.4, 8.2), 4.4, 1.2, fc=SOFT, ec=WAVE, lw=1.2))
    ax.add_patch(Rectangle((4.8, 8.2), 4.8, 1.2, fc=TEAL_SOFT, ec=TEAL, lw=1.2))
    ax.text(2.6, 8.8, "HLG", ha="center", va="center", fontsize=14, color=WAVE, fontweight="bold")
    ax.text(7.2, 8.8, "PQ（对照，不是同一种）", ha="center", va="center", fontsize=13, color=TEAL, fontweight="bold")

    rows = [
        (6.6, "尺子类型", "相对场景光", "绝对显示 nit"),
        (5.0, "参考白", "代码约 0.5（E=1）", "节点对应固定 nit"),
        (3.4, "SDR 兼容意图", "老电视常能凑合看", "需映射 / 另出 SDR"),
        (1.8, "典型舞台", "广播、直播、部分手机", "影院片、流媒体 HDR10"),
    ]
    for y, label, left, right in rows:
        ax.add_patch(Rectangle((0.4, y), 1.5, 1.3, fc="#f3eee4", ec="#d9cfb8", lw=1))
        ax.add_patch(Rectangle((1.9, y), 2.9, 1.3, fc=PAPER, ec="#d9cfb8", lw=1))
        ax.add_patch(Rectangle((4.8, y), 4.8, 1.3, fc=PAPER, ec="#d9cfb8", lw=1))
        ax.text(1.15, y + 0.65, label, ha="center", va="center", fontsize=10, color=MUTED)
        ax.text(3.35, y + 0.65, left, ha="center", va="center", fontsize=11, color=INK)
        ax.text(7.2, y + 0.65, right, ha="center", va="center", fontsize=11, color=INK)

    ax.text(
        5.0,
        0.55,
        "口诀：HLG 问「相对谁更亮」；PQ 问「绝对几 nit」。Rec.2100 可二选一打包，但曲线不要混叫。",
        ha="center",
        fontsize=10,
        color=INK,
    )
    ax.set_title("选型对照：同一条 Rec.2100 亮度半边，两种写法", color=INK, fontsize=13, pad=4)
    save_fig(fig, "ch04_pq_hlg_compare.png")


def fig_mine():
    """用户「改这里」输出。"""
    E = np.linspace(0.0, max(MY_SCENE_PEAK_REL, 1.01), 600)
    Ep = hlg_oetf(E)
    gamma = float(MY_SYSTEM_GAMMA)
    hdr = hlg_ootf(E, Lw=MY_HDR_PEAK, gamma=gamma)
    sdr = sdr_gamma_preview(E)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.4))

    ax = axes[0]
    ax.plot(E, Ep, color=WAVE, lw=2.4)
    ax.axvline(1.0, color=TEAL, ls="--", lw=1.2)
    ax.axhline(0.5, color=TEAL, ls="--", lw=1.2)
    ax.scatter([1.0], [0.5], color=TEAL, s=40, zorder=3)
    ax.set_xlim(0, max(MY_SCENE_PEAK_REL, 1.2) * 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("场景相对光 E")
    ax.set_ylabel("代码值 E′")
    ax.set_title(f"你的 HLG 曲线（峰相对光={MY_SCENE_PEAK_REL:g}）")
    finish(ax)

    ax = axes[1]
    ax.plot(E, sdr, color=WAVE, lw=2.0, label="SDR 粗看")
    ax.plot(E, hdr, color=TEAL, lw=2.0, label=f"HDR 峰 {MY_HDR_PEAK:g} nit")
    ax.set_xlabel("场景相对光 E")
    ax.set_ylabel("显示 nit（示意）")
    ax.set_title(f"系统伽马 γ={gamma:g}")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    finish(ax)

    fig.tight_layout()
    save_fig(fig, "ch04_my_hlg.png")


def self_check():
    """固定抽检：参考白、衔接、单调、逆变换。"""
    # 参考白
    assert abs(hlg_oetf(1.0) - 0.5) < 1e-9, "E=1 应映到 0.5"
    # 黑
    assert hlg_oetf(0.0) == 0.0, "E=0 应映到 0"
    # 衔接连续：E=1 两侧
    left = hlg_oetf(1.0 - 1e-6)
    right = hlg_oetf(1.0 + 1e-6)
    assert abs(left - 0.5) < 1e-4 and abs(right - 0.5) < 1e-4, "分界两侧应贴住 0.5"
    # 单调
    E = np.linspace(0.0, 12.0, 500)
    Ep = hlg_oetf(E)
    assert np.all(np.diff(Ep) >= -1e-10), "OETF 应单调不减"
    # 高光明显 > 0.5
    assert hlg_oetf(12.0) > 0.9, "E=12 应接近满码"
    # 逆变换往返
    E2 = hlg_inverse_oetf(Ep)
    assert np.allclose(E2, E, rtol=1e-5, atol=1e-5), "OETF 与逆变换应往返"
    # SDR 预览参考白附近 roughly 中等亮
    sdr_white = sdr_gamma_preview(np.array([1.0]))[0]
    assert 15.0 < sdr_white < 40.0, "参考白当 SDR 粗看应明显低于满白（设计意图：留高光位）"
    # HDR ootf：更高相对光 → 更亮
    y = hlg_ootf(np.array([0.5, 1.0, 4.0, 12.0]), Lw=1000.0, gamma=1.2)
    assert np.all(np.diff(y) > 0), "OOTF 示意应单调"
    assert y[-1] <= 1000.0 + 1e-6
    print("自检通过")


def main():
    use_style()
    fig_hybrid_shape()
    fig_relative_scene()
    fig_sdr_compat()
    fig_broadcast_why()
    fig_pq_hlg_compare()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
