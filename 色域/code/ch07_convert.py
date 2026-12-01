"""第 7 篇：怎么换空间 · 先线性，再矩阵，再编码。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch07_convert.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch07_convert.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch07_my_convert.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch07_my_convert.png。课文对照图不看这些开关。
# 源编码 RGB（sRGB 曲线下的 0～1），改这三个数看流水线每一步读数。
MY_SRC_R = 0.80
MY_SRC_G = 0.20
MY_SRC_B = 0.10
# 目标空间："p3" 或 "2020"（白点都是 D65，本篇示例不做色适应）
MY_DST = "p3"
# 走到第几步再画标注：0 编码源 / 1 线性源 / 2 XYZ / 3 线性目标 / 4 编码目标
MY_STEP = 4
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"

# 专题锁定原色（CIE 1931 xy）与 D65
SRGB_R = (0.64, 0.33)
SRGB_G = (0.30, 0.60)
SRGB_B = (0.15, 0.06)
P3_R = (0.680, 0.320)
P3_G = (0.265, 0.690)
P3_B = (0.150, 0.060)
REC2020_R = (0.708, 0.292)
REC2020_G = (0.170, 0.797)
REC2020_B = (0.131, 0.046)
D65 = (0.3127, 0.3290)


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def xy_to_xyz(x, y):
    """单位亮度 Y=1 时，xy → XYZ。"""
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=float)


def rgb_to_xyz_matrix(r_xy, g_xy, b_xy, white_xy=D65):
    """由三原色 xy + 白点 xy 构造 RGB→XYZ 矩阵（列向量约定）。"""
    r = xy_to_xyz(*r_xy)
    g = xy_to_xyz(*g_xy)
    b = xy_to_xyz(*b_xy)
    m = np.column_stack([r, g, b])
    w = xy_to_xyz(*white_xy)
    s = np.linalg.solve(m, w)
    return m @ np.diag(s)


# 锁定：三个 D65 空间的 RGB→XYZ
M_SRGB = rgb_to_xyz_matrix(SRGB_R, SRGB_G, SRGB_B)
M_P3 = rgb_to_xyz_matrix(P3_R, P3_G, P3_B)
M_2020 = rgb_to_xyz_matrix(REC2020_R, REC2020_G, REC2020_B)

MATRICES = {
    "srgb": ("sRGB", M_SRGB),
    "p3": ("Display P3", M_P3),
    "2020": ("Rec.2020", M_2020),
}


def srgb_eotf(v):
    """sRGB 解码：编码值 → 相对线性光（Display P3 常用同一条）。"""
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    small = v <= 0.04045
    out[small] = v[small] / 12.92
    out[~small] = ((v[~small] + 0.055) / 1.055) ** 2.4
    return out


def srgb_oetf(L):
    """sRGB 编码：相对线性光 → 编码值。"""
    L = np.asarray(L, dtype=float)
    out = np.empty_like(L)
    small = L <= 0.0031308
    out[small] = 12.92 * L[small]
    out[~small] = 1.055 * np.power(np.clip(L[~small], 0.0, None), 1.0 / 2.4) - 0.055
    return out


def convert_pipeline(src_enc, src_key="srgb", dst_key="p3"):
    """完整五步：编码源 → 线性源 → XYZ → 线性目标 → 编码目标。

    本篇示例假定源/目标白点都是 D65，不做色适应。
    源曲线按 sRGB 分段（Display P3 实务也常这样）；目标同样用 sRGB 编码回去，
    方便对照「换的是原色盒子，不是曲线名字」。
    """
    src_enc = np.asarray(src_enc, dtype=float).reshape(3)
    _, m_src = MATRICES[src_key]
    dst_name, m_dst = MATRICES[dst_key]

    lin_src = srgb_eotf(src_enc)
    xyz = m_src @ lin_src
    lin_dst = np.linalg.solve(m_dst, xyz)
    enc_dst = srgb_oetf(np.clip(lin_dst, 0.0, None))

    return {
        "dst_name": dst_name,
        "src_enc": src_enc,
        "lin_src": lin_src,
        "xyz": xyz,
        "lin_dst": lin_dst,
        "enc_dst": enc_dst,
        "m_src": m_src,
        "m_dst": m_dst,
        "m_direct": np.linalg.solve(m_dst, m_src),  # 线性源 → 线性目标的 3×3
    }


def fmt_vec(v, digits=4):
    return "(" + ", ".join(f"{float(x):.{digits}f}" for x in np.asarray(v).ravel()) + ")"


def self_check():
    """锁住原色、白点、矩阵性质，以及一条同 D65 换算样例。"""
    assert SRGB_R == (0.64, 0.33) and SRGB_G == (0.30, 0.60) and SRGB_B == (0.15, 0.06)
    assert P3_R == (0.680, 0.320) and P3_G == (0.265, 0.690) and P3_B == (0.150, 0.060)
    assert REC2020_R == (0.708, 0.292) and REC2020_G == (0.170, 0.797) and REC2020_B == (0.131, 0.046)
    assert D65 == (0.3127, 0.3290)

    # 白点：线性 RGB=(1,1,1) 必须映射到同一 D65 XYZ
    w = xy_to_xyz(*D65)
    for name, m in (("sRGB", M_SRGB), ("P3", M_P3), ("2020", M_2020)):
        got = m @ np.ones(3)
        assert np.allclose(got, w, rtol=1e-9, atol=1e-9), f"{name} 白点漂移: {got}"

    # 参考：sRGB→XYZ 常见公开矩阵（量级对齐，允许本篇从 xy 推算的微小差）
    ref = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    assert np.allclose(M_SRGB, ref, rtol=2e-3, atol=2e-4), M_SRGB

    # 同色：中灰在 sRGB 与 P3 之间换完，线性值应接近（同一 D65，灰不变色）
    gray = np.array([0.5, 0.5, 0.5])
    pipe = convert_pipeline(gray, "srgb", "p3")
    assert np.allclose(pipe["lin_src"], pipe["lin_dst"], rtol=1e-9, atol=1e-9)

    # 鲜艳红：进更大盒子后，编码 R 往往略降（同一颜色用「更红的钉子」记账，数字更小）
    red = np.array([0.80, 0.10, 0.05])
    pipe_r = convert_pipeline(red, "srgb", "p3")
    assert pipe_r["enc_dst"][0] < red[0]
    assert pipe_r["lin_dst"][0] > 0 and pipe_r["lin_dst"][1] >= -1e-6

    # 直接 3×3 应等于「经 XYZ」两步
    m_direct = pipe_r["m_direct"]
    via = np.linalg.solve(M_P3, M_SRGB @ pipe_r["lin_src"])
    assert np.allclose(m_direct @ pipe_r["lin_src"], via, rtol=1e-9, atol=1e-9)

    # 解码自洽
    assert abs(float(srgb_eotf(0.0))) < 1e-15
    assert abs(float(srgb_oetf(float(srgb_eotf(0.18)))) - 0.18) < 1e-10

    print("D65 XYZ ≈", fmt_vec(w, 6))
    print("sRGB→XYZ 矩阵（本篇推算）=")
    print(np.array2string(M_SRGB, precision=6, suppress_small=True))
    print("样例 sRGB 编码", fmt_vec(red), "→ P3 编码", fmt_vec(pipe_r["enc_dst"]))
    print("自检通过")


def _draw_box(ax, x, y, w, h, title, body, face, edge, active=False):
    lw = 2.4 if active else 1.4
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=2,
        )
    )
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=12, color=edge, fontweight="600", zorder=3)
    ax.text(x + w / 2, y + h / 2 - 0.05, body, ha="center", va="center", fontsize=10, color=INK, linespacing=1.35, zorder=3)


def plot_pipeline():
    """图 7-1：五步流水线总览。"""
    fig, ax = plt.subplots(figsize=(11.2, 4.4), layout="constrained")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.set_title("换空间五步：先线性，再矩阵，再编码", color=INK, pad=6)

    boxes = [
        (0.25, 1.35, 1.85, 1.9, "① 解码", "编码 RGB\n→ 线性 RGB", "#fde8df", WAVE),
        (2.45, 1.35, 1.85, 1.9, "② 源矩阵", "线性 RGB\n→ XYZ", "#e5f3f1", TEAL),
        (4.65, 1.35, 1.85, 1.9, "③ 中转站", "XYZ\n（同白点）", "#f3eee4", INK),
        (6.85, 1.35, 1.85, 1.9, "④ 目标矩阵", "XYZ\n→ 线性 RGB'", "#e5f3f1", TEAL),
        (9.05, 1.35, 1.85, 1.9, "⑤ 编码", "线性 RGB'\n→ 编码 RGB'", "#fde8df", WAVE),
    ]
    for args in boxes:
        _draw_box(ax, *args)

    for x0 in (2.15, 4.35, 6.55, 8.75):
        ax.annotate(
            "",
            xy=(x0 + 0.25, 2.3),
            xytext=(x0 - 0.05, 2.3),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
            zorder=4,
        )

    ax.text(
        5.6,
        0.55,
        "口诀：弯的先拉直 → 用 3×3（常经 XYZ）换盒子 → 再按目标曲线弯回去。\n"
        "同是 D65：②③④ 可以合成一个「线性源 → 线性目标」的 3×3，中间仍是线性光。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch07_pipeline.png")


def plot_same_d65():
    """图 7-2：同 D65 走矩阵；白点不同才插色适应。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), layout="constrained")

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("同白点（本专题默认 D65）", color=INK)
    for x, y, t in (
        (0.4, 4.4, "编码 RGB\n（源曲线）"),
        (0.4, 3.1, "线性 RGB"),
        (0.4, 1.8, "XYZ"),
        (0.4, 0.5, "线性 RGB' → 编码"),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                4.2,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#fffdf8",
                edgecolor=TEAL,
                lw=1.5,
            )
        )
        ax.text(x + 2.1, y + 0.5, t, ha="center", va="center", fontsize=11, color=INK)
    for y0, y1 in ((4.4, 4.1), (3.1, 2.8), (1.8, 1.5)):
        ax.annotate("", xy=(2.5, y1), xytext=(2.5, y0), arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.5))
    ax.text(
        7.2,
        3.1,
        "白点相同\n→ 不需要色适应\n→ 一个 3×3\n就能换原色盒子",
        ha="center",
        va="center",
        fontsize=12,
        color=TEAL,
        linespacing=1.5,
    )

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("白点不同时（本篇只认门牌）", color=INK)
    for x, y, t, edge in (
        (0.4, 4.55, "线性 RGB → XYZ（源白）", TEAL),
        (0.4, 2.85, "色适应：换「哪盏灯下」的 XYZ", WAVE),
        (0.4, 1.15, "XYZ → 线性 RGB'（目标白）", TEAL),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                5.0,
                1.2,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#fde8df" if edge == WAVE else "#fffdf8",
                edgecolor=edge,
                lw=2.0 if edge == WAVE else 1.5,
            )
        )
        ax.text(x + 2.5, y + 0.6, t, ha="center", va="center", fontsize=11, color=INK)
    ax.annotate("", xy=(2.9, 4.05), xytext=(2.9, 4.55), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
    ax.annotate("", xy=(2.9, 2.35), xytext=(2.9, 2.85), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
    ax.text(
        7.6,
        3.2,
        "例：DCI-P3（约 D63）\n<-> Display P3（D65）\n中间多这一步。\n公式细节留给专门资料；\n先记住「何时需要」。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch07_same_d65.png")


def plot_worked_example():
    """图 7-3：固定样例 sRGB→Display P3，逐步数值。"""
    src = np.array([0.80, 0.20, 0.10])
    pipe = convert_pipeline(src, "srgb", "p3")

    fig, ax = plt.subplots(figsize=(10.6, 5.6), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("样例：sRGB 编码 (0.80, 0.20, 0.10) → Display P3", color=INK, pad=4)

    rows = [
        (6.0, "① 源编码 RGB", fmt_vec(pipe["src_enc"]), WAVE),
        (4.7, "② 解码 → 线性 RGB", fmt_vec(pipe["lin_src"]), TEAL),
        (3.4, "③ × M_sRGB → XYZ", fmt_vec(pipe["xyz"]), INK),
        (2.1, "④ inv(M_P3) × XYZ → 线性 P3", fmt_vec(pipe["lin_dst"]), TEAL),
        (0.8, "⑤ 编码 → P3 文件值", fmt_vec(np.clip(pipe["enc_dst"], 0, 1)), WAVE),
    ]
    for y, title, body, edge in rows:
        ax.add_patch(
            FancyBboxPatch(
                (0.5, y),
                9.0,
                1.05,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor="#fffdf8",
                edgecolor=edge,
                lw=1.6,
            )
        )
        ax.text(0.85, y + 0.55, title, ha="left", va="center", fontsize=12, color=edge, fontweight="600")
        ax.text(9.2, y + 0.55, body, ha="right", va="center", fontsize=12, color=INK, family="monospace")

    ax.text(
        5.0,
        0.25,
        "同 D65：颜色「是什么光」经 XYZ 对齐；数字变小/变大，只是记账用的钉子换了。下一篇才谈出界怎么裁。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch07_worked.png")


def plot_matrix_shortcut():
    """图 7-4：经 XYZ 两步 = 一个 3×3 直达。"""
    m = np.linalg.solve(M_P3, M_SRGB)
    fig, ax = plt.subplots(figsize=(9.6, 4.8), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("同 D65 时可合成：线性 sRGB → 线性 P3 的 3×3", color=INK)

    ax.add_patch(
        FancyBboxPatch(
            (0.4, 2.4), 2.6, 1.6, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#e5f3f1", edgecolor=TEAL, lw=1.6
        )
    )
    ax.text(1.7, 3.2, "线性\nsRGB", ha="center", va="center", fontsize=13, color=INK)

    ax.annotate("", xy=(3.5, 3.2), xytext=(3.1, 3.2), arrowprops=dict(arrowstyle="->", color=WAVE, lw=2))

    ax.add_patch(
        FancyBboxPatch(
            (3.6, 1.6), 2.8, 3.2, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#fffdf8", edgecolor=WAVE, lw=1.8
        )
    )
    ax.text(5.0, 4.4, "M = inv(M_P3) · M_sRGB", ha="center", va="center", fontsize=12, color=WAVE, fontweight="600")
    mat_txt = "\n".join("  ".join(f"{v:7.4f}" for v in row) for row in m)
    ax.text(5.0, 2.9, mat_txt, ha="center", va="center", fontsize=11, color=INK, family="monospace", linespacing=1.55)

    ax.annotate("", xy=(6.9, 3.2), xytext=(6.5, 3.2), arrowprops=dict(arrowstyle="->", color=WAVE, lw=2))

    ax.add_patch(
        FancyBboxPatch(
            (7.0, 2.4), 2.6, 1.6, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#e5f3f1", edgecolor=TEAL, lw=1.6
        )
    )
    ax.text(8.3, 3.2, "线性\nDisplay P3", ha="center", va="center", fontsize=13, color=INK)

    ax.text(
        5.0,
        0.7,
        "编码与线性仍要单独做。矩阵只动「已经拉直」的光。\n"
        "本专题 sRGB / Display P3 / Rec.2020 白点都是 D65，互转常用这种直达矩阵。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch07_matrix.png")


def plot_mine():
    """改这里：自定义编码色 + 目标空间 + 停在第几步。"""
    dst_key = MY_DST.strip().lower()
    if dst_key not in ("p3", "2020"):
        dst_key = "p3"
    src = np.clip([MY_SRC_R, MY_SRC_G, MY_SRC_B], 0.0, 1.0)
    pipe = convert_pipeline(src, "srgb", dst_key)
    step = int(np.clip(MY_STEP, 0, 4))

    labels = [
        "① 源编码 RGB",
        "② 线性 RGB（解码后）",
        "③ XYZ（D65）",
        f"④ 线性 {pipe['dst_name']}",
        f"⑤ 编码 {pipe['dst_name']}",
    ]
    values = [
        pipe["src_enc"],
        pipe["lin_src"],
        pipe["xyz"],
        pipe["lin_dst"],
        np.clip(pipe["enc_dst"], 0.0, 1.2),
    ]

    fig, ax = plt.subplots(figsize=(10.4, 5.8), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    ax.set_title(
        f"改这里：sRGB {fmt_vec(src, 2)} → {pipe['dst_name']}　停在第 {step} 步",
        color=INK,
        pad=4,
    )

    for i, (lab, val) in enumerate(zip(labels, values)):
        y = 6.0 - i * 1.15
        active = i == step
        edge = WAVE if active else (TEAL if i in (1, 3) else MUTED)
        face = "#fde8df" if active else "#fffdf8"
        ax.add_patch(
            FancyBboxPatch(
                (0.45, y),
                9.1,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=face,
                edgecolor=edge,
                lw=2.2 if active else 1.3,
            )
        )
        ax.text(0.8, y + 0.5, lab, ha="left", va="center", fontsize=12, color=edge, fontweight="600")
        ax.text(9.2, y + 0.5, fmt_vec(val), ha="right", va="center", fontsize=12, color=INK, family="monospace")

    ax.text(
        5.0,
        0.25,
        f"直接 3×3（线性源→线性目标）第一行 ≈ {fmt_vec(pipe['m_direct'][0], 4)} …　改 MY_* 后只重画本图。",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    save_fig(fig, "ch07_my_convert.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_pipeline()
    plot_same_d65()
    plot_worked_example()
    plot_matrix_shortcut()
    plot_mine()
    print("第 7 篇配图已生成。")


if __name__ == "__main__":
    main()
