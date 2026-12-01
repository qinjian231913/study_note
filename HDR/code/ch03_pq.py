"""第 3 篇：PQ（SMPTE ST 2084）· 绝对亮度的编码曲线。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch03_pq.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch03_pq.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch03_my_pq.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch03_my_pq.png。
# MY_NIT：想查的场景亮度（nit）。脚本会算出对应的 PQ 代码值（0～1）。
# MY_CODE：想反查的 PQ 归一化代码值（0～1）。脚本会算出对应的 nit。
MY_NIT = 100.0
MY_CODE = 0.75
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"

# ST 2084 标准系数（脚本自检用；正文不必默写）
# m1 = 2610/4096/4；m2 = 2523/4096*128；c1 = 3424/4096；
# c2 = 2413/4096*32；c3 = 2392/4096*32
M1 = 2610.0 / 16384.0
M2 = 2523.0 / 4096.0 * 128.0
C1 = 3424.0 / 4096.0
C2 = 2413.0 / 4096.0 * 32.0
C3 = 2392.0 / 4096.0 * 32.0
L_MAX = 10000.0  # PQ 设计上限：10000 cd/m²


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def pq_from_nit(L):
    """OETF：亮度（nit）→ 归一化 PQ 代码值 N ∈ [0, 1]。

    Y = L / 10000；N = ((c1 + c2·Y^m1) / (1 + c3·Y^m1))^m2
    """
    L = np.asarray(L, dtype=float)
    Y = np.clip(L, 0.0, None) / L_MAX
    Y_m1 = np.power(Y, M1)
    num = C1 + C2 * Y_m1
    den = 1.0 + C3 * Y_m1
    N = np.power(np.clip(num / den, 0.0, None), M2)
    return np.clip(N, 0.0, 1.0)


def nit_from_pq(N):
    """EOTF：归一化 PQ 代码值 → 亮度（nit）。

    L = 10000 · ((max(N^(1/m2) − c1, 0) / (c2 − c3·N^(1/m2)))^(1/m1))
    """
    N = np.asarray(N, dtype=float)
    N = np.clip(N, 0.0, 1.0)
    N_inv = np.power(N, 1.0 / M2)
    num = np.maximum(N_inv - C1, 0.0)
    den = C2 - C3 * N_inv
    # 避免除零；N=0 时 num=0 → L=0
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    Y = np.power(num / den, 1.0 / M1)
    return Y * L_MAX


# 教学关键节点（近似码值用标准公式算出后圆整展示）
NODE_NITS = (0.0, 100.0, 1000.0, 4000.0, 10000.0)


def fig_pq_curve():
    """图 3-1：nit → PQ 代码值曲线，标出关键节点。"""
    L = np.logspace(-2, 4, 800)  # 0.01 ~ 10000
    N = pq_from_nit(L)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.plot(L, N, color=WAVE, lw=2.4, label="PQ（ST 2084）", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 12000)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("亮度 L（nit，对数轴）")
    ax.set_ylabel("归一化代码值 N（0～1）")
    ax.set_title("PQ：把绝对亮度写成代码值")

    marks = [
        (100.0, "≈100 nit\n纸白量级", TEAL),
        (1000.0, "≈1000 nit\n常见高光", GOLD),
        (10000.0, "10000 nit\nPQ 上限", WAVE),
    ]
    for nit, label, color in marks:
        code = float(pq_from_nit(nit))
        ax.scatter([nit], [code], s=48, c=color, zorder=5, edgecolors=INK, linewidths=0.6)
        ax.annotate(
            f"{label}\nN≈{code:.3f}",
            xy=(nit, code),
            xytext=(nit * (0.22 if nit < 5000 else 0.12), code - 0.18),
            fontsize=9,
            color=INK,
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0),
        )

    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(100, color=TEAL, lw=1.0, ls="--", alpha=0.55, zorder=2)
    ax.axvline(1000, color=GOLD, lw=1.0, ls=":", alpha=0.7, zorder=2)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    finish(ax)
    save_fig(fig, "ch03_pq_curve.png")


def fig_key_nodes():
    """图 3-2：0 / 100 / 1000 / 10000 关键节点直觉卡片。"""
    nodes = [
        (0.0, "接近黑", "代码值≈0\n没有光就没有码"),
        (100.0, "纸白量级", "SDR 教学参考白\n大约落在中间码附近"),
        (1000.0, "常见高光", "比纸白「跳」约 10 倍\n码值明显高于 100 nit"),
        (10000.0, "设计上限", "N=1.0 满格\n再亮编码装不下"),
    ]

    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("PQ 关键节点：先记直觉，不必默写整张表", color=INK, fontsize=13, pad=8)

    colors = [MUTED, TEAL, GOLD, WAVE]
    width = 2.1
    gap = 0.25
    x0 = 0.55
    for i, ((nit, title, blurb), color) in enumerate(zip(nodes, colors)):
        x = x0 + i * (width + gap)
        code = float(pq_from_nit(nit))
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.2),
                width,
                3.6,
                boxstyle="round,pad=0.06,rounding_size=0.18",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        ax.text(x + width / 2, 4.35, f"{nit:g} nit", ha="center", va="center", fontsize=14, color=color, fontweight="bold")
        ax.text(x + width / 2, 3.55, title, ha="center", va="center", fontsize=12, color=INK)
        ax.text(x + width / 2, 2.55, f"N ≈ {code:.3f}", ha="center", va="center", fontsize=12, color=TEAL)
        ax.text(x + width / 2, 1.7, blurb, ha="center", va="center", fontsize=9, color=MUTED)

    ax.text(
        5.0,
        0.45,
        "口诀：0→黑；100→正常白；1000→刺眼高光；10000→满格。中间码靠公式算，不用背系数。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc=TEAL_SOFT, ec="none"),
    )
    save_fig(fig, "ch03_nodes.png")


def fig_vs_relative():
    """图 3-3：PQ 绝对标定 vs SDR「相对满格」示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))

    # 左：PQ —— 同一代码值钉死到同一 nit
    ax = axes[0]
    L = np.array([0.0, 100.0, 1000.0, 4000.0, 10000.0])
    N = pq_from_nit(L)
    ax.plot(N, L, color=WAVE, lw=2.4, marker="o", markersize=7, label="PQ：码 → nit")
    for n, l in zip(N, L):
        if l in (100.0, 1000.0, 10000.0):
            ax.annotate(
                f"{l:g} nit",
                xy=(n, l),
                xytext=(n - 0.18, l * 1.05 if l < 8000 else l * 0.78),
                fontsize=9,
                color=INK,
            )
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(-200, 11000)
    ax.set_xlabel("归一化代码值 N")
    ax.set_ylabel("绝对亮度（nit）")
    ax.set_title("PQ：码值钉在绝对 nit 上")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    finish(ax)

    # 右：SDR 相对 —— 「1.0」在不同屏上可以是不同 nit
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("SDR 常见：代码「满格」是相对的", color=INK, fontsize=12, pad=6)

    boxes = [
        (0.6, 5.5, 3.6, 3.2, WAVE, "文件里\n代码值 = 1.0\n（所谓满格白）"),
        (5.6, 6.8, 3.6, 2.2, TEAL, "屏 A：≈80–100 nit"),
        (5.6, 3.8, 3.6, 2.2, GOLD, "屏 B：可能更亮或更暗"),
    ]
    for x, y, w, h, color, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                facecolor=PAPER,
                edgecolor=color,
                linewidth=1.8,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    ax.add_patch(
        FancyArrowPatch(
            (4.3, 7.1),
            (5.5, 7.7),
            arrowstyle="->",
            mutation_scale=12,
            color=INK,
            lw=1.4,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (4.3, 6.5),
            (5.5, 5.0),
            arrowstyle="->",
            mutation_scale=12,
            color=INK,
            lw=1.4,
        )
    )
    ax.text(
        5.0,
        1.4,
        "同一「1.0」，物理亮度可以不一样。\nPQ 反过来：先约定「多少 nit」，再写码。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.4", fc=SOFT, ec="none"),
    )

    fig.suptitle("绝对尺子 vs 相对满格", color=INK, fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, "ch03_absolute_vs_relative.png")


def fig_mastering_not_sdr():
    """图 3-4：适合掌握作；不适合「随便打开就兼容 SDR」。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("PQ 选型直觉：掌握作友好，随手兼容不友好", color=INK, fontsize=13, pad=8)

    # 左：适合
    ax.add_patch(
        FancyBboxPatch(
            (0.4, 1.2),
            5.2,
            4.8,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(3.0, 5.5, "适合", ha="center", fontsize=14, color=TEAL, fontweight="bold")
    ax.text(
        3.0,
        3.5,
        "影院 / 电视片源掌握作\nHDR10 一类「绝对亮度」管线\n需要码值与 nit 对齐的母版\n播放器可按屏峰再做色调映射",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )

    # 右：不适合
    ax.add_patch(
        FancyBboxPatch(
            (6.4, 1.2),
            5.2,
            4.8,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            facecolor=SOFT,
            edgecolor=WAVE,
            linewidth=2.0,
        )
    )
    ax.text(9.0, 5.5, "不太适合", ha="center", fontsize=14, color=WAVE, fontweight="bold")
    ax.text(
        9.0,
        3.5,
        "「随便打开就兼容 SDR」\n没有 HDR 映射的老设备直通\n广播现场要靠相对光、简单下变换\n（那是下一篇 HLG 的强项）",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )

    ax.text(
        6.0,
        0.45,
        "一句话：PQ 先把「多亮」写死；老 SDR 屏若不懂映射，画面会发灰或错位——别指望「免调就能看」。",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    save_fig(fig, "ch03_mastering.png")


def fig_mine():
    """用户「改这里」：正查 + 反查。"""
    nit = float(MY_NIT)
    code_from_nit = float(pq_from_nit(nit))
    code = float(np.clip(MY_CODE, 0.0, 1.0))
    nit_from_code = float(nit_from_pq(code))

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))

    # 左：你的 nit 在曲线上的位置
    ax = axes[0]
    L = np.logspace(-2, 4, 600)
    N = pq_from_nit(L)
    ax.plot(L, N, color=MUTED, lw=1.6, alpha=0.85)
    ax.set_xscale("log")
    ax.scatter([nit], [code_from_nit], s=80, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.8)
    ax.axvline(nit, color=WAVE, ls="--", lw=1.2, alpha=0.7)
    ax.axhline(code_from_nit, color=WAVE, ls=":", lw=1.0, alpha=0.7)
    ax.set_xlim(0.05, 12000)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("亮度（nit）")
    ax.set_ylabel("PQ 代码值 N")
    ax.set_title(f"正查：{nit:g} nit → N ≈ {code_from_nit:.4f}")
    finish(ax)

    # 右：你的代码值反查 nit
    ax = axes[1]
    Ns = np.linspace(0, 1, 500)
    Ls = nit_from_pq(Ns)
    ax.plot(Ns, Ls, color=MUTED, lw=1.6, alpha=0.85)
    ax.scatter([code], [nit_from_code], s=80, c=TEAL, zorder=5, edgecolors=INK, linewidths=0.8)
    ax.axvline(code, color=TEAL, ls="--", lw=1.2, alpha=0.7)
    ax.axhline(nit_from_code, color=TEAL, ls=":", lw=1.0, alpha=0.7)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-200, 10500)
    ax.set_xlabel("PQ 代码值 N")
    ax.set_ylabel("亮度（nit）")
    ax.set_title(f"反查：N = {code:.4f} → ≈ {nit_from_code:.1f} nit")
    finish(ax)

    fig.suptitle("你的 PQ 查表（改顶部参数再跑）", color=INK, fontsize=13)
    fig.tight_layout()
    save_fig(fig, "ch03_my_pq.png")
    print(f"MY_NIT={nit:g} → N≈{code_from_nit:.6f}")
    print(f"MY_CODE={code:.4f} → L≈{nit_from_code:.4f} nit")


def self_check():
    """用标准公式抽检：往返、关键节点、单调性。"""
    # 往返：nit → N → nit
    samples = np.array([0.0, 0.1, 1.0, 10.0, 100.0, 400.0, 1000.0, 4000.0, 10000.0])
    back = nit_from_pq(pq_from_nit(samples))
    assert np.allclose(back, samples, rtol=1e-4, atol=1e-4), "OETF/EOTF 往返应接近原亮度"

    # 关键节点直觉（圆整后仍应落在教学区间）
    n100 = float(pq_from_nit(100.0))
    n1000 = float(pq_from_nit(1000.0))
    n10k = float(pq_from_nit(10000.0))
    assert 0.45 < n100 < 0.55, f"100 nit 码值应在 ~0.5 附近，实际 {n100:.4f}"
    assert 0.70 < n1000 < 0.80, f"1000 nit 码值应在 ~0.75 附近，实际 {n1000:.4f}"
    assert abs(n10k - 1.0) < 1e-6, "10000 nit 应对应 N=1"
    assert float(pq_from_nit(0.0)) < 1e-6, "0 nit 应对应接近 0 的码值"

    # 单调：更亮 → 码值更大
    L = np.logspace(-1, 4, 50)
    N = pq_from_nit(L)
    assert np.all(np.diff(N) >= -1e-12), "PQ 曲线应单调不减"

    # 用户参数可算
    assert 0.0 <= float(pq_from_nit(MY_NIT)) <= 1.0
    assert float(nit_from_pq(np.clip(MY_CODE, 0, 1))) >= 0.0

    print("自检通过")


def main():
    use_style()
    fig_pq_curve()
    fig_key_nodes()
    fig_vs_relative()
    fig_mastering_not_sdr()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
