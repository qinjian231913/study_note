"""第 11 篇：自己算——改基线与屏距看立体强度。

在「3D视频」文件夹里运行：

    $env:MPLCONFIGDIR="d:\\demo\\study_note\\3D视频\\.mpl-cache"
    .\\.venv\\Scripts\\python.exe code\\ch11_calculator.py

课文对照图用固定参数，每次都重画。
顶部「改这里」只影响 ch11_my_calc.png。

公式与第 1、2、6 篇对齐：
  d ≈ f · B / Z
  d_rel = d_zero − d_obj（负=出屏，正=入屏）
  p% = d_rel / W × 100
  舒适预算：近距 −0.5%～+1%，远距 −1%～+2%，中间线性插值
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
# 只影响 ch11_my_calc.png。课文图始终用下面 TEXTBOOK_* 固定参数。
MY_BASELINE_CM = 6.5  # 左右镜头间距（厘米）。约 6～7 接近人眼
MY_FOCAL_PX = 700.0  # 焦距（像素）。也可用视场反推，见 focal_from_fov
MY_OBJECT_M = 1.2  # 目标深度（米）
MY_ZERO_M = 2.0  # 零视差深度：平行=后期贴屏；会聚=会聚距离
MY_MODE = "converge"  # "parallel" 或 "converge"
MY_SCREEN_W_PX = 1920  # 单眼画面宽度（像素）
MY_VIEW_DIST_M = 3.0  # 观看距离（米）：近距约 0.4，客厅约 3
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"

PAPER = "#fffdf8"
PEACH = "#fde8df"
MINT = "#e5f3f1"

# 课文锁定（与第 1、2、6 篇一致）
TEXTBOOK_F_PX = 700.0
TEXTBOOK_B_CM = 6.5
TEXTBOOK_OBJECT_M = 1.2
TEXTBOOK_ZERO_M = 2.0  # 平行后期贴屏 / 会聚交点
TEXTBOOK_SCREEN_W = 1920
TEXTBOOK_VIEW_TV_M = 3.0
TEXTBOOK_VIEW_PHONE_M = 0.4

# 第 6 篇舒适预算锚
NEAR_DIST_M = 0.4
FAR_DIST_M = 3.0
NEAR_NEG_PCT = -0.5
NEAR_POS_PCT = 1.0
FAR_NEG_PCT = -1.0
FAR_POS_PCT = 2.0


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def focal_from_fov(screen_w_px, fov_deg):
    """由屏宽与水平视场反推焦距（像素）：f = (W/2) / tan(θ/2)。"""
    half = np.deg2rad(float(fov_deg) / 2.0)
    if half <= 0 or half >= np.pi / 2:
        raise ValueError("视场必须在 (0, 180) 度之间")
    return (float(screen_w_px) / 2.0) / np.tan(half)


def fov_from_focal(screen_w_px, focal_px):
    """由焦距反推水平视场（度）。"""
    f = float(focal_px)
    if f <= 0:
        raise ValueError("焦距必须大于 0")
    return float(2.0 * np.rad2deg(np.arctan((float(screen_w_px) / 2.0) / f)))


def disparity_abs_px(focal_px, baseline_cm, depth_m):
    """平行光轴近似下的绝对水平视差：d ≈ f · B / Z。"""
    z = float(depth_m)
    if z <= 1e-12:
        raise ValueError("深度必须大于 0")
    return float(focal_px) * (float(baseline_cm) / 100.0) / z


def signed_disparity_px(focal_px, baseline_cm, object_m, zero_m, mode="converge"):
    """相对零视差的水平视差（像素）。

    约定（本专题统一，第 2 篇）：
    - 负：物体比零视差近 → 出屏
    - 正：物体比零视差远 → 入屏
    - 平行：零视差取后期贴屏深度 zero_m
    - 会聚：零视差取会聚距离 zero_m
    两种模式在本计算器里共用同一套 d_rel = d_zero − d_obj；
    差别只在你把 zero_m 理解成「后期对齐」还是「光轴交点」。
    """
    d_obj = disparity_abs_px(focal_px, baseline_cm, object_m)
    d_zero = disparity_abs_px(focal_px, baseline_cm, zero_m)
    # mode 保留接口，便于页面切换文案；数学相同
    _ = mode
    return d_zero - d_obj


def parallax_pct(disparity_px, screen_w_px):
    """屏幕视差百分比 = 视差像素 / 屏宽 × 100（第 6 篇）。"""
    w = float(screen_w_px)
    if w <= 0:
        raise ValueError("屏宽必须大于 0")
    return 100.0 * float(disparity_px) / w


def comfort_limits(view_dist_m):
    """按观看距离在近距/远距两档之间线性插值（第 6 篇）。"""
    d = float(view_dist_m)
    if d <= NEAR_DIST_M:
        t = 0.0
    elif d >= FAR_DIST_M:
        t = 1.0
    else:
        t = (d - NEAR_DIST_M) / (FAR_DIST_M - NEAR_DIST_M)
    neg = NEAR_NEG_PCT + t * (FAR_NEG_PCT - NEAR_NEG_PCT)
    pos = NEAR_POS_PCT + t * (FAR_POS_PCT - NEAR_POS_PCT)
    return neg, pos


def in_comfort(pct, view_dist_m):
    neg, pos = comfort_limits(view_dist_m)
    return neg <= float(pct) <= pos


def compute_all(
    baseline_cm,
    focal_px,
    object_m,
    zero_m,
    screen_w_px,
    view_dist_m,
    mode="converge",
):
    """一口气算出本篇计算器全部读数。"""
    d_obj = disparity_abs_px(focal_px, baseline_cm, object_m)
    d_zero = disparity_abs_px(focal_px, baseline_cm, zero_m)
    d_rel = signed_disparity_px(focal_px, baseline_cm, object_m, zero_m, mode)
    pct = parallax_pct(d_rel, screen_w_px)
    neg, pos = comfort_limits(view_dist_m)
    ok = neg <= pct <= pos
    fov = fov_from_focal(screen_w_px, focal_px)
    if object_m < zero_m - 1e-9:
        side = "出屏"
    elif object_m > zero_m + 1e-9:
        side = "入屏"
    else:
        side = "贴屏"
    return {
        "d_obj": d_obj,
        "d_zero": d_zero,
        "d_rel": d_rel,
        "pct": pct,
        "neg": neg,
        "pos": pos,
        "ok": ok,
        "side": side,
        "fov": fov,
        "z": float(object_m),  # 反查：Z ≈ f·B/d_obj
        "z_check": float(focal_px) * (float(baseline_cm) / 100.0) / d_obj,
    }


def plot_default_overview():
    """图 11-1：默认一组数——从输入走到舒适判语。"""
    use_style()
    r = compute_all(
        TEXTBOOK_B_CM,
        TEXTBOOK_F_PX,
        TEXTBOOK_OBJECT_M,
        TEXTBOOK_ZERO_M,
        TEXTBOOK_SCREEN_W,
        TEXTBOOK_VIEW_TV_M,
        "converge",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")

    # 左：顶视几何
    ax = axes[0]
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.15, 2.6)
    ax.set_aspect("equal")
    b = TEXTBOOK_B_CM / 100.0
    ax.scatter([-b / 2], [0], s=80, c=WAVE, zorder=5, edgecolors=INK, linewidths=0.6)
    ax.scatter([b / 2], [0], s=80, c=TEAL, zorder=5, edgecolors=INK, linewidths=0.6)
    ax.text(-b / 2, -0.1, "L", ha="center", color=WAVE, fontsize=11, fontweight="bold")
    ax.text(b / 2, -0.1, "R", ha="center", color=TEAL, fontsize=11, fontweight="bold")
    ax.annotate(
        "",
        xy=(b / 2, 0.02),
        xytext=(-b / 2, 0.02),
        arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.4),
    )
    ax.text(0, 0.12, f"B={TEXTBOOK_B_CM} cm", ha="center", color=MUTED, fontsize=10)

    # 会聚线交于 2 m
    ax.plot([-b / 2, 0], [0, TEXTBOOK_ZERO_M], color=WAVE, lw=1.2, ls=(0, (4, 3)))
    ax.plot([b / 2, 0], [0, TEXTBOOK_ZERO_M], color=TEAL, lw=1.2, ls=(0, (4, 3)))
    ax.axhline(TEXTBOOK_ZERO_M, color=MUTED, lw=1.0, ls="-", alpha=0.7)
    ax.text(0.28, TEXTBOOK_ZERO_M + 0.08, "零视差 2 m", color=MUTED, fontsize=10)
    ax.scatter([0], [TEXTBOOK_OBJECT_M], s=100, c=WAVE, zorder=6, marker="o", edgecolors=INK)
    ax.text(0.12, TEXTBOOK_OBJECT_M, f"物体 {TEXTBOOK_OBJECT_M} m", color=WAVE, fontsize=10, va="center")
    ax.set_title("会聚拍摄 · 物体比交点近 → 出屏", color=TEAL, fontsize=12)
    ax.set_xlabel("水平（米）")
    ax.set_ylabel("深度（米）")
    finish(ax)

    # 右：读数卡
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("同一组数的读数", color=TEAL, fontsize=12)

    rows = [
        (f"焦距 f = {TEXTBOOK_F_PX:.0f} px　（约 {r['fov']:.1f}° 视场 @ {TEXTBOOK_SCREEN_W} 宽）", INK),
        (f"绝对视差 d_物 ≈ {r['d_obj']:.2f} px　＝ f·B/Z", MUTED),
        (f"绝对视差 d_零 ≈ {r['d_zero']:.2f} px　（零视差处）", MUTED),
        (f"相对视差 d_rel ≈ {r['d_rel']:.2f} px　（负 = 出屏）", WAVE),
        (f"屏幕视差 p% ≈ {r['pct']:.3f}%　＝ d_rel / W × 100", WAVE),
        (
            f"客厅 {TEXTBOOK_VIEW_TV_M:.0f} m 预算 [{r['neg']:.1f}%, +{r['pos']:.1f}%] → "
            + ("落在舒适区内" if r["ok"] else "超出舒适区"),
            TEAL if r["ok"] else WAVE,
        ),
    ]
    y = 8.6
    for text, color in rows:
        ax.add_patch(
            FancyBboxPatch(
                (0.4, y - 0.55),
                9.2,
                1.05,
                boxstyle="round,pad=0.08,rounding_size=0.12",
                facecolor=MINT if color == TEAL else (PEACH if color == WAVE else PAPER),
                edgecolor=color,
                lw=1.2,
            )
        )
        ax.text(0.7, y, text, ha="left", va="center", color=color, fontsize=11)
        y -= 1.35

    ax.text(
        5,
        0.5,
        "反查：Z ≈ f·B / d_物 应回到 1.2 m",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle(
        "默认：B=6.5 cm，f=700 px，物体 1.2 m，会聚/零视差 2 m，屏 1920，客厅 3 m",
        color=INK,
        fontsize=12,
    )
    save_fig(fig, "ch11_default.png")


def plot_modes_compare():
    """图 11-2：同一几何下，改零视差深度（平行贴屏 vs 会聚）符号跟着变。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")

    # 左：深度轴上物体相对零视差
    cases = (
        ("会聚 / 贴屏在 2 m\n物体 1.2 m → 出屏", 1.2, 2.0, WAVE),
        ("会聚 / 贴屏在 2 m\n物体 3.0 m → 入屏", 3.0, 2.0, TEAL),
        ("把零视差挪到 1.2 m\n物体 1.2 m → 贴屏", 1.2, 1.2, MUTED),
    )
    ax = axes[0]
    labels = []
    pcts = []
    colors = []
    for title, obj, zero, color in cases:
        r = compute_all(
            TEXTBOOK_B_CM,
            TEXTBOOK_F_PX,
            obj,
            zero,
            TEXTBOOK_SCREEN_W,
            TEXTBOOK_VIEW_TV_M,
            "converge",
        )
        labels.append(title)
        pcts.append(r["pct"])
        colors.append(color)

    y = np.arange(len(labels))
    ax.barh(y, pcts, color=colors, height=0.55, edgecolor=INK, linewidth=0.6)
    ax.axvline(0, color=INK, lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("屏幕视差百分比 p%")
    ax.set_title("零视差搬家，符号跟着换边", color=TEAL, fontsize=12)
    for yi, p in zip(y, pcts):
        ax.text(
            p + (0.05 if p >= 0 else -0.05),
            yi,
            f"{p:.2f}%",
            va="center",
            ha="left" if p >= 0 else "right",
            color=INK,
            fontsize=10,
        )
    finish(ax)
    ax.set_xlim(-1.2, 0.9)

    # 右：同一组，客厅 vs 手机预算
    ax = axes[1]
    r_tv = compute_all(
        TEXTBOOK_B_CM,
        TEXTBOOK_F_PX,
        TEXTBOOK_OBJECT_M,
        TEXTBOOK_ZERO_M,
        TEXTBOOK_SCREEN_W,
        TEXTBOOK_VIEW_TV_M,
        "converge",
    )
    r_ph = compute_all(
        TEXTBOOK_B_CM,
        TEXTBOOK_F_PX,
        TEXTBOOK_OBJECT_M,
        TEXTBOOK_ZERO_M,
        TEXTBOOK_SCREEN_W,
        TEXTBOOK_VIEW_PHONE_M,
        "converge",
    )
    pct = r_tv["pct"]
    ax.set_xlim(-2.2, 2.6)
    ax.set_ylim(0, 3.2)
    ax.set_yticks([])

    def draw_band(y0, neg, pos, label, ok):
        ax.add_patch(
            Rectangle((neg, y0), pos - neg, 0.7, facecolor=MINT, edgecolor=TEAL, lw=1.2, alpha=0.9)
        )
        ax.axvline(0, color=INK, lw=0.9, ymin=(y0) / 3.2, ymax=(y0 + 0.7) / 3.2)
        ax.plot([pct], [y0 + 0.35], "o", color=WAVE, ms=12, zorder=5)
        status = "区内" if ok else "出区"
        ax.text(
            -2.1,
            y0 + 0.85,
            f"{label}　预算 [{neg:.1f}%, +{pos:.1f}%]　→ {status}",
            color=TEAL if ok else WAVE,
            fontsize=11,
            fontweight="bold",
        )

    draw_band(1.9, r_tv["neg"], r_tv["pos"], "客厅 3 m", r_tv["ok"])
    draw_band(0.5, r_ph["neg"], r_ph["pos"], "手机 0.4 m", r_ph["ok"])
    ax.set_xlabel("屏幕视差百分比 p%（橙点是同一组几何）")
    ax.set_title(f"同一 p%≈{pct:.2f}%：客厅在区内，手机更紧易出区", color=TEAL, fontsize=12)
    finish(ax)

    fig.suptitle("平行后期贴屏与会聚：都用 d_rel = d_零 − d_物；换观看距离改预算松紧", color=INK, fontsize=12)
    save_fig(fig, "ch11_modes.png")


def plot_baseline_sweep():
    """图 11-3：拖基线 / 改深度时，p% 怎么走，何时撞舒适区。"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), layout="constrained")

    baselines = np.linspace(3.0, 14.0, 120)
    pcts = [
        parallax_pct(
            signed_disparity_px(TEXTBOOK_F_PX, b, TEXTBOOK_OBJECT_M, TEXTBOOK_ZERO_M),
            TEXTBOOK_SCREEN_W,
        )
        for b in baselines
    ]
    ax = axes[0]
    ax.plot(baselines, pcts, color=WAVE, lw=2.4)
    ax.axhline(0, color=INK, lw=0.8)
    neg, pos = comfort_limits(TEXTBOOK_VIEW_TV_M)
    ax.axhspan(neg, pos, color=MINT, alpha=0.55, zorder=0)
    ax.axvline(6.5, color=TEAL, lw=1.2, ls=(0, (4, 3)))
    ax.text(6.7, pos - 0.08, "瞳距锚 6.5 cm", color=TEAL, fontsize=10)
    # 标默认点
    p65 = parallax_pct(
        signed_disparity_px(TEXTBOOK_F_PX, 6.5, TEXTBOOK_OBJECT_M, TEXTBOOK_ZERO_M),
        TEXTBOOK_SCREEN_W,
    )
    ax.scatter([6.5], [p65], s=50, c=WAVE, zorder=5, edgecolors=INK)
    ax.set_xlabel("基线 B（cm）")
    ax.set_ylabel("屏幕视差百分比 p%")
    ax.set_title("物体 1.2 m、零视差 2 m：基线越大，出屏越猛", color=TEAL, fontsize=12)
    finish(ax)
    ax.set_xlim(3, 14)

    # 右：固定基线，扫物体深度
    depths = np.linspace(0.7, 5.0, 160)
    pcts2 = [
        parallax_pct(
            signed_disparity_px(TEXTBOOK_F_PX, TEXTBOOK_B_CM, z, TEXTBOOK_ZERO_M),
            TEXTBOOK_SCREEN_W,
        )
        for z in depths
    ]
    ax = axes[1]
    ax.plot(depths, pcts2, color=TEAL, lw=2.4)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhspan(neg, pos, color=MINT, alpha=0.55, zorder=0)
    ax.axvline(TEXTBOOK_ZERO_M, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(TEXTBOOK_ZERO_M + 0.08, pos - 0.08, "零视差", color=MUTED, fontsize=10)
    ax.scatter([TEXTBOOK_OBJECT_M], [p65], s=50, c=WAVE, zorder=5, edgecolors=INK)
    ax.set_xlabel("物体深度 Z（米）")
    ax.set_ylabel("屏幕视差百分比 p%")
    ax.set_title("B=6.5 cm：比零视差近→负（出屏），远→正（入屏）", color=TEAL, fontsize=12)
    finish(ax)
    ax.set_xlim(0.7, 5.0)

    fig.suptitle("绿带 = 客厅 3 m 教学预算 [−1%, +2%]；橙/青曲线是计算器同一套公式", color=INK, fontsize=12)
    save_fig(fig, "ch11_sweep.png")


def plot_mine():
    """改这里：用户参数一张图。"""
    use_style()
    r = compute_all(
        MY_BASELINE_CM,
        MY_FOCAL_PX,
        MY_OBJECT_M,
        MY_ZERO_M,
        MY_SCREEN_W_PX,
        MY_VIEW_DIST_M,
        MY_MODE,
    )
    mode_cn = "平行光轴（零视差=后期贴屏）" if MY_MODE == "parallel" else "会聚光轴（零视差=交点）"

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")

    ax = axes[0]
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.2, max(MY_OBJECT_M, MY_ZERO_M) * 1.25 + 0.3)
    ax.set_aspect("equal")
    b = MY_BASELINE_CM / 100.0
    ax.scatter([-b / 2], [0], s=70, c=WAVE, zorder=5)
    ax.scatter([b / 2], [0], s=70, c=TEAL, zorder=5)
    ax.plot([-b / 2, 0], [0, MY_ZERO_M], color=WAVE, lw=1.1, ls=(0, (3, 2)))
    ax.plot([b / 2, 0], [0, MY_ZERO_M], color=TEAL, lw=1.1, ls=(0, (3, 2)))
    ax.axhline(MY_ZERO_M, color=MUTED, lw=1.0)
    ax.scatter([0], [MY_OBJECT_M], s=90, c=WAVE, zorder=6, edgecolors=INK)
    ax.text(0.08, MY_OBJECT_M, f"Z={MY_OBJECT_M:.2f} m", color=WAVE, fontsize=10, va="center")
    ax.text(0.08, MY_ZERO_M + 0.06, f"零={MY_ZERO_M:.2f} m", color=MUTED, fontsize=10)
    ax.set_title(mode_cn, color=TEAL, fontsize=12)
    ax.set_xlabel("水平（米）")
    ax.set_ylabel("深度（米）")
    finish(ax)

    ax = axes[1]
    neg, pos = r["neg"], r["pos"]
    ax.set_xlim(-2.5, 3.0)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.fill_between(
        np.linspace(neg, pos, 20),
        0,
        1,
        color=MINT,
        alpha=0.9,
        zorder=2,
    )
    ax.axvline(0, color=INK, lw=1.2, zorder=3)
    ax.axvline(r["pct"], color=WAVE, lw=2.2, zorder=4)
    ax.scatter([r["pct"]], [0.5], s=130, c=WAVE, zorder=5, edgecolors=INK)
    finish(ax)
    ax.set_xlabel("屏幕视差百分比 p%")
    status = "落在舒适区内" if r["ok"] else "超出教学预算"
    ax.set_title(
        f"d_rel={r['d_rel']:.2f} px　p%={r['pct']:.3f}%　{r['side']}　{status}",
        color=TEAL if r["ok"] else WAVE,
        fontsize=12,
    )
    ax.text(
        0.02,
        0.9,
        f"预算 [{neg:.2f}%, +{pos:.2f}%] @ {MY_VIEW_DIST_M:.2f} m",
        transform=ax.transAxes,
        color=TEAL,
        fontsize=10,
    )
    ax.text(
        0.02,
        0.08,
        f"f={MY_FOCAL_PX:.0f} px（≈{r['fov']:.1f}°）　B={MY_BASELINE_CM:.1f} cm　W={MY_SCREEN_W_PX}",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
    )

    fig.suptitle("改这里：同一套公式 → 视差像素、百分比、是否舒适", fontsize=11)
    save_fig(fig, "ch11_my_calc.png")
    print(
        f"你的参数：模式={MY_MODE}，B={MY_BASELINE_CM} cm，f={MY_FOCAL_PX} px，"
        f"物体={MY_OBJECT_M} m，零={MY_ZERO_M} m，W={MY_SCREEN_W_PX}，"
        f"观看={MY_VIEW_DIST_M} m → d_rel={r['d_rel']:.4f} px，"
        f"p%={r['pct']:.4f}%，{'在区内' if r['ok'] else '出区'}"
    )


def self_check():
    # 第 1 篇：Z ≈ f·B/d ，d ≈ f·B/Z
    d = disparity_abs_px(700.0, 6.5, 2.0)
    if abs(d - 22.75) > 1e-9:
        raise SystemExit(f"2 m 绝对视差应为 22.75，得到 {d}")
    z = 700.0 * 0.065 / d
    if abs(z - 2.0) > 1e-9:
        raise SystemExit("反查深度应回到 2 m")

    # 第 2 篇：相对视差符号
    d_near = signed_disparity_px(700.0, 6.5, 1.2, 2.0, "converge")
    d_far = signed_disparity_px(700.0, 6.5, 3.0, 2.0, "converge")
    d_flat = signed_disparity_px(700.0, 6.5, 2.0, 2.0, "converge")
    if not (d_near < 0):
        raise SystemExit("近于零视差应为负（出屏）")
    if not (d_far > 0):
        raise SystemExit("远于零视差应为正（入屏）")
    if abs(d_flat) > 1e-9:
        raise SystemExit("贴零视差应约 0")

    # 平行与会聚：同一 zero_m 时数值相同（本计算器约定）
    a = signed_disparity_px(700.0, 6.5, 1.2, 2.0, "parallel")
    b = signed_disparity_px(700.0, 6.5, 1.2, 2.0, "converge")
    if abs(a - b) > 1e-12:
        raise SystemExit("同 zero_m 时平行/会聚相对视差应一致")

    # 默认课文组
    r = compute_all(6.5, 700.0, 1.2, 2.0, 1920, 3.0, "converge")
    expect_d_obj = 700.0 * 0.065 / 1.2
    expect_d_zero = 700.0 * 0.065 / 2.0
    expect_rel = expect_d_zero - expect_d_obj
    expect_pct = 100.0 * expect_rel / 1920.0
    if abs(r["d_obj"] - expect_d_obj) > 1e-9:
        raise SystemExit("默认 d_obj 不对")
    if abs(r["d_rel"] - expect_rel) > 1e-9:
        raise SystemExit("默认 d_rel 不对")
    if abs(r["pct"] - expect_pct) > 1e-9:
        raise SystemExit("默认 p% 不对")
    if not r["ok"]:
        raise SystemExit("默认客厅档应在区内")

    # 同一几何换手机应出区（p%≈−0.79 < −0.5）
    r_ph = compute_all(6.5, 700.0, 1.2, 2.0, 1920, 0.4, "converge")
    if r_ph["ok"]:
        raise SystemExit("默认几何在手机档应出区")

    # 第 6 篇百分比与预算端点
    if abs(parallax_pct(-19.2, 1920) - (-1.0)) > 1e-9:
        raise SystemExit("−19.2/1920 应为 −1%")
    n_neg, n_pos = comfort_limits(0.4)
    f_neg, f_pos = comfort_limits(3.0)
    if abs(n_neg - (-0.5)) > 1e-12 or abs(n_pos - 1.0) > 1e-12:
        raise SystemExit("近距预算端点不对")
    if abs(f_neg - (-1.0)) > 1e-12 or abs(f_pos - 2.0) > 1e-12:
        raise SystemExit("远距预算端点不对")

    # 视场 ↔ 焦距往返（1920 宽、90° → f=960）
    f90 = focal_from_fov(1920, 90)
    if abs(f90 - 960.0) > 1e-9:
        raise SystemExit(f"90° @1920 焦距应为 960，得到 {f90}")
    if abs(fov_from_focal(1920, 960) - 90.0) > 1e-9:
        raise SystemExit("焦距 960 反推视场应为 90°")

    # 用户区往返
    r_my = compute_all(
        MY_BASELINE_CM,
        MY_FOCAL_PX,
        MY_OBJECT_M,
        MY_ZERO_M,
        MY_SCREEN_W_PX,
        MY_VIEW_DIST_M,
        MY_MODE,
    )
    if abs(r_my["z_check"] - MY_OBJECT_M) > 1e-6:
        raise SystemExit("用户参数 Z 反查不一致")

    print("自检通过")
    print(
        f"默认读数：d_obj={r['d_obj']:.4f}，d_rel={r['d_rel']:.4f}，"
        f"p%={r['pct']:.4f}%，客厅{'在区内' if r['ok'] else '出区'}，"
        f"手机{'在区内' if r_ph['ok'] else '出区'}"
    )


def main():
    use_style()
    plot_default_overview()
    plot_modes_compare()
    plot_baseline_sweep()
    plot_mine()
    self_check()


if __name__ == "__main__":
    main()
