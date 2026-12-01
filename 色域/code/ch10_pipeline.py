"""第 10 篇：标签错了会怎样 · 从相机到屏的流水线。

在「色域」文件夹里运行：

    # Windows PowerShell 示例
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch10_pipeline.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch10_pipeline.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch10_my_fail.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from plot_style import INK, MUTED, TEAL, WAVE, use_style

# ===== 改这里 =====
# 只影响 ch10_my_fail.png。
# 选一种翻车（或 correct），看「意图色」与「实际看到」差多少。
# 可选：correct / unlabeled / p3_as_srgb / double
MY_FAIL = "p3_as_srgb"
# 试探色：线性光近似下的「鲜青绿」（示意，非实拍）。
# 改这三个数（0~1），对比正确路径与翻车路径的色块。
MY_R = 0.18
MY_G = 0.78
MY_B = 0.42
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
PURPLE = "#6b4c9a"

# 专题锁定（与 AGENT_CHAPTER_GUIDE 一致）
D65 = (0.3127, 0.3290)
SRGB_R = (0.64, 0.33)
SRGB_G = (0.30, 0.60)
SRGB_B = (0.15, 0.06)
P3_R = (0.680, 0.320)
P3_G = (0.265, 0.690)
P3_B = (0.150, 0.060)

FAIL_LABELS = {
    "correct": "正确：标签一路对齐",
    "unlabeled": "翻车①：未标记 → 当 sRGB",
    "p3_as_srgb": "翻车②：P3 图当 sRGB 画",
    "double": "翻车③：转换了两次",
}


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def xy_to_xyz(x, y, Y=1.0):
    if y <= 0:
        return np.array([0.0, 0.0, 0.0])
    X = Y * x / y
    Z = Y * (1.0 - x - y) / y
    return np.array([X, Y, Z], dtype=float)


def primaries_to_matrix(Rx, Ry, Gx, Gy, Bx, By, wx, wy):
    """由原色 xy + 白点构造 RGB→XYZ 矩阵（线性光）。"""
    rgb_xyz = np.column_stack(
        [xy_to_xyz(Rx, Ry, 1.0), xy_to_xyz(Gx, Gy, 1.0), xy_to_xyz(Bx, By, 1.0)]
    )
    w = xy_to_xyz(wx, wy, 1.0)
    S = np.linalg.solve(rgb_xyz, w)
    return rgb_xyz @ np.diag(S)


M_SRGB = primaries_to_matrix(*SRGB_R, *SRGB_G, *SRGB_B, *D65)
M_P3 = primaries_to_matrix(*P3_R, *P3_G, *P3_B, *D65)


def srgb_eotf(v):
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    small = v <= 0.04045
    out[small] = v[small] / 12.92
    out[~small] = ((v[~small] + 0.055) / 1.055) ** 2.4
    return out


def srgb_oetf(L):
    L = np.asarray(L, dtype=float)
    out = np.empty_like(L)
    small = L <= 0.0031308
    out[small] = 12.92 * L[small]
    out[~small] = 1.055 * np.power(np.clip(L[~small], 0.0, None), 1.0 / 2.4) - 0.055
    return out


def convert_lin(rgb_lin, m_src, m_dst):
    xyz = m_src @ np.asarray(rgb_lin, dtype=float).reshape(3)
    return np.linalg.solve(m_dst, xyz)


def to_display_srgb(rgb_enc_assumed_space, assumed="srgb"):
    """把『某空间编码值』诚实转成 sRGB 编码，便于画在纸上对比。"""
    enc = np.asarray(rgb_enc_assumed_space, dtype=float).reshape(3)
    lin = srgb_eotf(enc)
    if assumed == "p3":
        lin_s = convert_lin(lin, M_P3, M_SRGB)
    else:
        lin_s = lin
    return np.clip(srgb_oetf(np.clip(lin_s, 0.0, None)), 0.0, 1.0)


def simulate_pipeline(rgb_p3_enc, fail="correct"):
    """模拟：真实文件是 Display P3 编码；按不同翻车得到『屏幕上被当成什么』。

    返回 dict：
      intent_srgb  — 正确转换后应看到的 sRGB 色
      seen_srgb    — 翻车后实际看到的 sRGB 色（示意）
      note         — 一句话说明
    """
    enc = np.asarray(rgb_p3_enc, dtype=float).reshape(3)
    intent = to_display_srgb(enc, assumed="p3")

    if fail == "correct":
        seen = intent.copy()
        note = "标签=Display P3，浏览器认标签，按屏转一次。颜色对齐意图。"
    elif fail == "unlabeled":
        # 文件无 ICC：下游当 sRGB 直出。P3 数字被当 sRGB 画 → 通常更「冲」。
        seen = np.clip(enc, 0.0, 1.0)
        note = "没嵌 ICC。系统默认当 sRGB：P3 数字被小盒子直接画，常偏冲、偏艳。"
    elif fail == "p3_as_srgb":
        # 有 P3 标签但显示端忽略，仍按 sRGB 直画（与 unlabeled 观感同类，责任在「无视标签」）。
        seen = np.clip(enc, 0.0, 1.0)
        note = "文件写着 P3，播放器/浏览器当 sRGB 涂色。标签在，但没人读。"
    elif fail == "double":
        # 正确 P3→sRGB 一次后，又被另一层当成 P3 再转一次。
        # 真实链路里第二次常还叠色域映射；这里用「再矩阵 + 略向中灰靠」示意发闷。
        once = intent.copy()
        lin = srgb_eotf(once)
        lin2 = convert_lin(lin, M_P3, M_SRGB)
        again = np.clip(srgb_oetf(np.clip(lin2, 0.0, None)), 0.0, 1.0)
        y = float(again @ np.array([0.2126, 0.7152, 0.0722]))
        seen = np.clip(0.72 * again + 0.28 * y, 0.0, 1.0)
        note = "先诚实转成 sRGB，又被当成 P3 再转（还常叠映射）。鲜色多压一刀 → 发闷。"
    else:
        raise ValueError(f"未知 fail: {fail}")

    # 简单「偏差」：相对意图的均方根
    delta = float(np.sqrt(np.mean((seen - intent) ** 2)))
    return {
        "intent_srgb": intent,
        "seen_srgb": seen,
        "delta": delta,
        "note": note,
        "fail": fail,
    }


def self_check():
    """锁原色、白点、三种翻车相对正确路径的定性行为。"""
    assert SRGB_R == (0.64, 0.33) and SRGB_G == (0.30, 0.60) and SRGB_B == (0.15, 0.06)
    assert P3_R == (0.680, 0.320) and P3_G == (0.265, 0.690) and P3_B == (0.150, 0.060)
    assert D65 == (0.3127, 0.3290)

    w = xy_to_xyz(*D65)
    assert np.allclose(M_SRGB @ np.ones(3), w, rtol=1e-9, atol=1e-9)
    assert np.allclose(M_P3 @ np.ones(3), w, rtol=1e-9, atol=1e-9)

    # 中灰：P3 与 sRGB 同 D65，正确转换应几乎不变
    gray = np.array([0.5, 0.5, 0.5])
    ok = simulate_pipeline(gray, "correct")
    assert np.allclose(ok["intent_srgb"], gray, atol=1e-6)
    assert ok["delta"] < 1e-9

    sample = np.array([0.18, 0.78, 0.42])
    c = simulate_pipeline(sample, "correct")
    u = simulate_pipeline(sample, "unlabeled")
    p = simulate_pipeline(sample, "p3_as_srgb")
    d = simulate_pipeline(sample, "double")

    # 未标记 / 当 sRGB：相对意图应有可见偏差
    assert u["delta"] > 0.02
    assert p["delta"] > 0.02
    # unlabeled 与 p3_as_srgb 在本示意里同为「数字直画」
    assert np.allclose(u["seen_srgb"], p["seen_srgb"], atol=1e-12)
    # 双转换：相对意图应偏，且与「直画」不同；示意上饱和度（max−min）应低于意图
    assert d["delta"] > 0.01
    assert not np.allclose(d["seen_srgb"], u["seen_srgb"], atol=1e-3)

    def _chroma(rgb):
        return float(np.max(rgb) - np.min(rgb))

    assert _chroma(d["seen_srgb"]) < _chroma(c["intent_srgb"]) - 1e-6

    # 正确路径：鲜绿进 sRGB 后与「直画 P3 数字」不同
    assert not np.allclose(c["intent_srgb"], sample, atol=1e-3)

    assert MY_FAIL in FAIL_LABELS

    print("样例 P3 编码", sample, "→ 正确 sRGB", np.round(c["intent_srgb"], 4))
    print("未标记 delta=", round(u["delta"], 4), "双转换 delta=", round(d["delta"], 4))
    print("自检通过")


def _round_box(ax, x, y, w, h, title, body, face, edge, lw=1.6):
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
    ax.text(
        x + w / 2,
        y + h - 0.22,
        title,
        ha="center",
        va="top",
        fontsize=12,
        color=edge,
        fontweight="600",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h / 2 - 0.08,
        body,
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        linespacing=1.35,
        zorder=3,
    )


def plot_pipeline():
    """图 10-1：相机 → 导出 → 浏览器 → 显示器。"""
    fig, ax = plt.subplots(figsize=(11.4, 4.6), layout="constrained")
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.set_title("从相机到屏：四段流水线（每段都可能贴错标签）", color=INK, pad=6)

    boxes = [
        (0.2, 1.45, 2.3, 2.0, "① 拍摄", "相机色彩配置\nDisplay P3 / sRGB\n（决定怎么记账）", SOFT, WAVE),
        (3.0, 1.45, 2.3, 2.0, "② 导出", "嵌入 ICC / 色彩配置\nJPEG、PNG、HEIC\n（把菜谱写进文件）", TEAL_SOFT, TEAL),
        (5.8, 1.45, 2.3, 2.0, "③ 浏览器", "读不读标签？\n色彩管理开不开？\n（决定按哪本菜谱炒）", SOFT, WAVE),
        (8.6, 1.45, 2.3, 2.0, "④ 显示器", "屏本身的色域\nsRGB / P3 / …\n（颜料盒有多大）", TEAL_SOFT, TEAL),
    ]
    for args in boxes:
        _round_box(ax, *args)

    for x0 in (2.55, 5.35, 8.15):
        ax.annotate(
            "",
            xy=(x0 + 0.4, 2.45),
            xytext=(x0, 2.45),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.7),
            zorder=4,
        )

    ax.text(
        5.7,
        0.55,
        "口诀：拍摄定盒子 → 导出贴标签 → 浏览器认标签 → 显示器出真实光。\n"
        "任何一环「标签丢了 / 读错 / 转两次」，同一串 RGB 都会变成另一幅画。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
        linespacing=1.45,
    )
    save_fig(fig, "ch10_pipeline.png")


def _swatch(ax, x, y, w, h, rgb, title, sub, edge=INK):
    show = np.clip(np.asarray(rgb, dtype=float), 0, 1)
    ax.add_patch(Rectangle((x, y), w, h, facecolor=show, edgecolor=edge, lw=1.3, zorder=3))
    ax.text(x + w / 2, y + h + 0.18, title, ha="center", va="bottom", fontsize=11, color=INK)
    ax.text(x + w / 2, y - 0.22, sub, ha="center", va="top", fontsize=9, color=MUTED)


def plot_three_fails():
    """图 10-2：三种翻车 vs 正确路径色块对照。"""
    sample = np.array([0.18, 0.78, 0.42])
    modes = ["correct", "unlabeled", "p3_as_srgb", "double"]
    results = [simulate_pipeline(sample, m) for m in modes]

    fig, ax = plt.subplots(figsize=(11.2, 5.8), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "同一张 Display P3 鲜青绿：正确 vs 三种翻车（画在 sRGB 纸上示意）",
        color=INK,
        pad=8,
    )

    titles = [
        "正确",
        "① 未标记当 sRGB",
        "② P3 当 sRGB 画",
        "③ 转换两次",
    ]
    edges = [TEAL, WAVE, WAVE, PURPLE]
    for i, (res, title, edge) in enumerate(zip(results, titles, edges)):
        x = 0.6 + i * 2.9
        _swatch(
            ax,
            x,
            4.2,
            2.2,
            1.8,
            res["seen_srgb"],
            title,
            f"Δ≈{res['delta']:.3f}",
            edge=edge,
        )
        # 意图对照小条
        ax.add_patch(
            Rectangle(
                (x, 3.35),
                2.2,
                0.45,
                facecolor=np.clip(res["intent_srgb"], 0, 1),
                edgecolor=MUTED,
                lw=1.0,
                zorder=3,
            )
        )
        ax.text(x + 1.1, 3.15, "意图（正确）", ha="center", va="top", fontsize=8, color=MUTED)

    tips = [
        "① 未嵌 ICC：下游默认当 sRGB → P3 数字被小盒子直画，常更冲。",
        "② 有 P3 标签但被忽略：责任在「不读标签」，观感常与①同类。",
        "③ 已转成 sRGB 又被当 P3 再转：鲜色压两次 → 发闷、发灰。",
        "对照条是「诚实 P3→sRGB」后的意图色；Δ 是相对意图的均方根偏差（示意）。",
    ]
    for i, line in enumerate(tips):
        ax.text(0.5, 2.4 - i * 0.55, line, ha="left", fontsize=11, color=INK)

    save_fig(fig, "ch10_three_fails.png")


def plot_compare_table():
    """图 10-3：三种翻车对照表（图示版）。"""
    fig, ax = plt.subplots(figsize=(11.0, 5.2), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    ax.set_title("三种翻车对照：哪里断了、看起来怎样、怎么防", color=INK, pad=6)

    headers = ["翻车", "断在哪", "看起来", "怎么防"]
    rows = [
        [
            "① 未标记",
            "导出没嵌 ICC\n下游当 sRGB",
            "常偏冲 / 偏艳\n（广色域数字直画）",
            "导出勾选嵌入\n配置文件",
        ],
        [
            "② P3 当 sRGB",
            "有标签但\n软件不读",
            "与①类似\n责任在播放端",
            "换认标签的浏览\n器 / 开色彩管理",
        ],
        [
            "③ 转两次",
            "A 已 P3→sRGB\nB 再当 P3 转",
            "发闷、发灰\n层次发黏",
            "流水线只转一次\n看清当前标签",
        ],
    ]
    col_w = [1.6, 2.4, 2.6, 2.6]
    x0 = 0.35
    y_top = 5.5
    row_h = 1.35

    # header
    x = x0
    for h, w in zip(headers, col_w):
        ax.add_patch(
            FancyBboxPatch(
                (x, y_top),
                w - 0.08,
                0.55,
                boxstyle="round,pad=0.02,rounding_size=0.04",
                facecolor=TEAL_SOFT,
                edgecolor=TEAL,
                lw=1.2,
            )
        )
        ax.text(x + (w - 0.08) / 2, y_top + 0.27, h, ha="center", va="center", fontsize=12, color=TEAL, fontweight="600")
        x += w

    faces = [SOFT, "#f3eee4", TEAL_SOFT]
    for r, (row, face) in enumerate(zip(rows, faces)):
        y = y_top - (r + 1) * row_h
        x = x0
        for cell, w in zip(row, col_w):
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    w - 0.08,
                    row_h - 0.12,
                    boxstyle="round,pad=0.02,rounding_size=0.05",
                    facecolor=face,
                    edgecolor="#d9d0c0",
                    lw=1.0,
                )
            )
            ax.text(
                x + (w - 0.08) / 2,
                y + (row_h - 0.12) / 2,
                cell,
                ha="center",
                va="center",
                fontsize=10,
                color=INK,
                linespacing=1.35,
            )
            x += w

    ax.text(
        5.0,
        0.45,
        "记口诀：没标签像匿名快递；有标签不拆像无视面单；转两次像把菜翻炒两遍还当生的。",
        ha="center",
        va="center",
        fontsize=11,
        color=MUTED,
    )
    save_fig(fig, "ch10_compare.png")


def plot_mine():
    """改这里：自选翻车 + 自选试探色。"""
    fail = str(MY_FAIL).strip().lower()
    if fail not in FAIL_LABELS:
        fail = "p3_as_srgb"
    enc = np.array([float(MY_R), float(MY_G), float(MY_B)])
    enc = np.clip(enc, 0.0, 1.0)
    res = simulate_pipeline(enc, fail)
    correct = simulate_pipeline(enc, "correct")

    fig, ax = plt.subplots(figsize=(9.2, 5.4), layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title(f"改这里：{FAIL_LABELS[fail]}", color=INK, pad=8)

    _swatch(ax, 1.2, 3.2, 2.8, 2.2, correct["intent_srgb"], "意图（正确一次转换）", "P3 → sRGB", edge=TEAL)
    _swatch(ax, 5.8, 3.2, 2.8, 2.2, res["seen_srgb"], "你实际看到的", f"Δ≈{res['delta']:.3f}", edge=WAVE)

    ax.annotate(
        "",
        xy=(5.6, 4.3),
        xytext=(4.2, 4.3),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.8),
    )

    ax.text(
        5.0,
        2.2,
        f"试探 P3 编码 RGB = ({enc[0]:.2f}, {enc[1]:.2f}, {enc[2]:.2f})",
        ha="center",
        fontsize=12,
        color=INK,
    )
    ax.text(5.0, 1.45, res["note"], ha="center", fontsize=11, color=MUTED, wrap=True)
    ax.text(
        5.0,
        0.55,
        "改 MY_FAIL / MY_R,G,B 后重跑，只更新本图。",
        ha="center",
        fontsize=10,
        color=GOLD,
    )
    save_fig(fig, "ch10_my_fail.png")


def main():
    use_style()
    FIG.mkdir(parents=True, exist_ok=True)
    self_check()
    plot_pipeline()
    plot_three_fails()
    plot_compare_table()
    plot_mine()
    print("第 10 篇配图已生成。")


if __name__ == "__main__":
    main()
