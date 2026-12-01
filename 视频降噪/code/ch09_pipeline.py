"""第 9 篇：噪声从哪进门——拍摄到压缩链路。

在「视频降噪」文件夹里运行：

    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch09_pipeline.py

Windows PowerShell：

    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"
    ..\\3D视频\\.venv\\Scripts\\python.exe code\\ch09_pipeline.py

（本主题若已自建 .venv，优先用本目录的 .venv。）

图会保存到 assets/figures/。
顶部「改这里」只影响 ch09_my_pipeline.png；课文对照图按固定参数重画。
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
# 只影响 ch09_my_pipeline.png。
# MY_GAIN：模拟 ISO / 增益（1.0 = 基准；越大噪声与信号一起放大）。
# MY_DENOISE_STAGE：降噪插在哪一段。
#   0 = 传感器后（raw 侧，教学里最干净）
#   1 = ISP 中（成片前）
#   2 = 成片后（二次压缩前）
#   3 = 二次压缩后（最吃亏）
# MY_SHARPEN：成片锐化量（0=不锐；>1.2 容易把残余沙喊回来）。
# MY_RECOMPRESS：二次压缩强度（0=几乎不压；越大块效应越狠）。
# MY_BASE_SIGMA：传感器入口基础噪声标准差（像素 0–1 标度，再经增益放大）。
MY_GAIN = 4.0
MY_DENOISE_STAGE = 0
MY_SHARPEN = 0.6
MY_RECOMPRESS = 0.35
MY_BASE_SIGMA = 0.04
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


def make_clean(h=96, w=160):
    """灰底 + 竖亮条 + 细斜纹 + 右侧棋盘：方便看出糊边 / 丢纹 / 块效应。"""
    img = np.full((h, w), 0.40, dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    stripe = 0.055 * np.sin((xx + yy) * 0.42)
    img = np.clip(img + stripe, 0.0, 1.0)
    img[:, 46:56] = 0.90
    for y in (h // 4, h // 2, 3 * h // 4):
        img[y : y + 1, :] = np.clip(img[y : y + 1, :] * 0.55, 0.0, 1.0)
    tile = 6
    for y0 in range(h // 3, 2 * h // 3, tile):
        for x0 in range(w - 42, w - 8, tile):
            if ((y0 // tile) + (x0 // tile)) % 2 == 0:
                img[y0 : y0 + tile, x0 : x0 + tile] = 0.78
            else:
                img[y0 : y0 + tile, x0 : x0 + tile] = 0.22
    return img


def add_awgn(img, sigma, rng):
    if sigma <= 0:
        return img.copy()
    return np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 1.0)


def box_blur(img, k):
    k = int(k)
    if k <= 1:
        return img.copy()
    if k % 2 == 0:
        k += 1
    pad = k // 2
    padded = np.pad(img, pad, mode="edge")
    integ = np.pad(padded.astype(np.float64), ((1, 0), (1, 0)), mode="constant")
    integ = integ.cumsum(0).cumsum(1)
    h, w = img.shape
    y0 = np.arange(h)[:, None]
    x0 = np.arange(w)[None, :]
    total = (
        integ[y0 + k, x0 + k]
        - integ[y0, x0 + k]
        - integ[y0 + k, x0]
        + integ[y0, x0]
    )
    return (total / (k * k)).astype(np.float64)


def soft_denoise(img, strength=1.4):
    """教学用轻降噪：小核平滑 + 与原图混合，尽量留边。"""
    blur = box_blur(img, 3 if strength < 1.8 else 5)
    alpha = float(np.clip(0.35 + 0.25 * strength, 0.35, 0.85))
    return np.clip((1.0 - alpha) * img + alpha * blur, 0.0, 1.0)


def sharpen(img, amount):
    amount = float(amount)
    if amount <= 0:
        return img.copy()
    blur = box_blur(img, 3)
    return np.clip(img + amount * (img - blur), 0.0, 1.0)


def recompress(img, strength, rng):
    """示意二次压缩：分块量化 + 一点边界噪声。strength 0～1。"""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.02:
        return img.copy()
    h, w = img.shape
    out = img.copy()
    bs = 8
    # 量化台阶：越大越糙
    step = 0.02 + 0.22 * strength
    for y0 in range(0, h, bs):
        for x0 in range(0, w, bs):
            block = out[y0 : y0 + bs, x0 : x0 + bs]
            q = np.round(block / step) * step
            out[y0 : y0 + bs, x0 : x0 + bs] = q
    # 块边界轻微「蚊噪」感
    mosquito = strength * 0.04 * rng.normal(0.0, 1.0, size=out.shape)
    # 只在块缝附近加点扰动
    mask = np.zeros_like(out)
    mask[::bs, :] = 1.0
    mask[:, ::bs] = 1.0
    out = np.clip(out + mosquito * mask, 0.0, 1.0)
    return out


def apply_gain(signal, noise_sigma, gain, rng):
    """
    教学模型（欠曝抬 ISO）：
      暗场 ≈ 干净 / G，先加基础噪声，再 ×G 抬回。
    于是画面亮度大致回来，噪声标准差约变成 σ_基础 × G。
    白话：ISO 拧大，信号被抬亮，沙子也一起变粗。
    """
    g = float(max(gain, 1.0))
    dark = np.clip(signal / g, 0.0, 1.0)
    noisy_dark = add_awgn(dark, float(noise_sigma), rng)
    boosted = np.clip(noisy_dark * g, 0.0, 1.0)
    sigma_eff = float(noise_sigma) * g
    return boosted, sigma_eff


def run_pipeline(
    clean,
    gain,
    denoise_stage,
    sharpen_amt,
    recompress_amt,
    base_sigma,
    seed=0,
):
    """
    简化五段链路：传感器噪声 → 增益 → ISP（含可选降噪/锐化）→ 成片 → 二次压缩。
    denoise_stage: 0 传感器后；1 ISP 中；2 成片后；3 二次压缩后；-1 不降噪。
    返回 dict：各节点图像 + 有效噪声等。
    """
    rng = np.random.default_rng(seed)
    stages = {}

    # 1) 传感器入口：欠曝 + 基础噪声，再增益抬回
    after_gain, sigma_eff = apply_gain(clean, base_sigma, gain, rng)
    stages["sensor_gain"] = after_gain
    stages["sigma_eff"] = sigma_eff

    x = after_gain.copy()
    did_nr = False

    def maybe_denoise(cur, stage_id):
        nonlocal did_nr
        if denoise_stage == stage_id:
            did_nr = True
            # 越早降噪，允许稍强一点（噪声还是「松散」的 AWGN）
            strength = 1.7 if stage_id <= 1 else 1.35
            return soft_denoise(cur, strength=strength)
        return cur

    # 2) 传感器后降噪（raw 侧）
    x = maybe_denoise(x, 0)
    stages["after_raw_nr"] = x.copy()

    # 3) ISP：轻对比 + 可选 ISP 内降噪；锐化量在已降噪时减半（先去沙再轻锐）
    x = np.clip((x - 0.5) * 1.06 + 0.5, 0.0, 1.0)
    x = maybe_denoise(x, 1)
    sharp_use = float(sharpen_amt) * (0.45 if did_nr else 1.0)
    x = sharpen(x, sharp_use)
    stages["after_isp"] = x.copy()

    # 4) 成片（主编码轻压）
    x = recompress(x, strength=0.10, rng=rng)
    x = maybe_denoise(x, 2)
    stages["master"] = x.copy()

    # 5) 二次压缩（上传 / 转码）
    x = recompress(x, strength=recompress_amt, rng=rng)
    x = maybe_denoise(x, 3)
    stages["final"] = x.copy()

    # 同链路、零噪声参考：用来比「结构还在不在」，避免晚降噪靠糊刷方差
    ref = run_pipeline_clean_ref(clean, gain, sharpen_amt, recompress_amt, seed)
    stages["clean_ref"] = ref
    return stages


def run_pipeline_clean_ref(clean, gain, sharpen_amt, recompress_amt, seed):
    """无噪声走完整链路，得到「理想成片」参考。"""
    rng = np.random.default_rng(seed + 99)
    g = float(max(gain, 1.0))
    # 与 apply_gain 同亮度路径，但不加噪
    x = np.clip((clean / g) * g, 0.0, 1.0)
    x = np.clip((x - 0.5) * 1.06 + 0.5, 0.0, 1.0)
    x = sharpen(x, float(sharpen_amt) * 0.45)
    x = recompress(x, strength=0.10, rng=rng)
    x = recompress(x, strength=recompress_amt, rng=rng)
    return x


def plot_pipeline_map():
    """整条链路地图：传感器 → 增益 → ISP → 成片 → 二次压缩。"""
    use_style()
    fig, ax = plt.subplots(figsize=(11.2, 3.8))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("#fbf8f2")

    boxes = [
        (0.3, 1.3, 1.8, 1.4, "① 传感器", "光子 / 读出\n噪声进门", WAVE),
        (2.4, 1.3, 1.8, 1.4, "② 增益", "ISO 拧大\n信号+沙一起放大", WAVE),
        (4.5, 1.3, 1.8, 1.4, "③ ISP", "去马赛克·降噪\n锐化·调色", TEAL),
        (6.6, 1.3, 1.8, 1.4, "④ 成片", "主编码落盘\n噪声已「烤」进文件", TEAL),
        (8.7, 1.3, 1.8, 1.4, "⑤ 二次压缩", "上传 / 转码\n块效应再叠一层", GOLD),
    ]
    for x, y, w, h, title, body, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=PAPER_CARD,
            edgecolor=color,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=12, color=color, fontweight="bold")
        ax.text(x + w / 2, y + 0.55, body, ha="center", va="center", fontsize=10, color=INK)

    for i in range(4):
        x0 = boxes[i][0] + boxes[i][2]
        x1 = boxes[i + 1][0]
        arr = FancyArrowPatch(
            (x0 + 0.05, 2.0),
            (x1 - 0.05, 2.0),
            arrowstyle="-|>",
            mutation_scale=12,
            color=MUTED,
            lw=1.4,
        )
        ax.add_patch(arr)

    ax.text(
        5.6,
        0.55,
        "越往后，噪声越被编码「冻」进像素；越早处理通常越划算",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_SOFT, edgecolor=TEAL, linewidth=1.2),
    )
    ax.set_title("拍摄到压缩：噪声进门的五段链路", fontsize=14, color=INK, pad=8)
    save_fig(fig, "ch09_pipeline_map.png")


def plot_gain_amplify():
    """增益放大：同一暗场，ISO 越大沙子越粗。"""
    use_style()
    clean = make_clean(90, 140)
    gains = [1.0, 2.0, 4.0, 8.0]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.4), layout="constrained")
    for ax, g in zip(axes, gains):
        img, sig = apply_gain(clean, 0.035, g, np.random.default_rng(int(10 + g)))
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"增益 ×{g:g}\nσ≈{sig:.3f}", fontsize=11, color=WAVE if g >= 4 else INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(WAVE if g >= 4 else TEAL)
            spine.set_linewidth(1.3)
    fig.suptitle("增益把信号和噪声一起放大（教学：σ_有效 ≈ σ_基础 × 增益）", fontsize=13, color=INK)
    save_fig(fig, "ch09_gain_amplify.png")


def plot_where_denoise():
    """同一噪声链路，降噪插在不同段落的终局对比。"""
    use_style()
    clean = make_clean(90, 140)
    labels = ["传感器后", "ISP 中", "成片后", "二次压缩后"]
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.5), layout="constrained")
    for ax, stage, lab in zip(axes, (0, 1, 2, 3), labels):
        st = run_pipeline(
            clean,
            gain=4.0,
            denoise_stage=stage,
            sharpen_amt=0.5,
            recompress_amt=0.45,
            base_sigma=0.04,
            seed=7 + stage,
        )
        ax.imshow(st["final"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        err = float(np.mean((st["final"] - st["clean_ref"]) ** 2))
        color = TEAL if stage <= 1 else (GOLD if stage == 2 else WAVE)
        ax.set_title(f"{lab}\n对参考MSE≈{err:.4f}", fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.4)
    fig.suptitle("降噪放哪一段？越早处理，终局通常更干净（同一增益与二次压缩）", fontsize=13, color=INK)
    save_fig(fig, "ch09_where_denoise.png")


def plot_isp_bake():
    """ISP 把噪声「烤」进成片：raw 有沙 → ISP 锐化后更「脏亮」。"""
    use_style()
    clean = make_clean(96, 150)
    rng = np.random.default_rng(3)
    after_gain, _ = apply_gain(clean, 0.04, 5.0, rng)
    isp_soft = np.clip((after_gain - 0.5) * 1.1 + 0.5, 0.0, 1.0)
    isp_sharp = sharpen(isp_soft, 1.6)
    master = recompress(isp_sharp, 0.2, rng)

    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.5), layout="constrained")
    imgs = [clean, after_gain, isp_sharp, master]
    titles = ["理想干净", "传感器+增益", "ISP 猛锐后", "成片落盘"]
    colors = [TEAL, WAVE, WAVE, GOLD]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("ISP / 成片会把噪声「烤」进文件：越晚处理，越像在救已被编码的沙", fontsize=13, color=INK)
    save_fig(fig, "ch09_isp_bake.png")


def plot_recompress_stack():
    """二次压缩叠在残余噪声上：块效应 + 蚊噪。"""
    use_style()
    clean = make_clean(96, 150)
    st_early = run_pipeline(clean, 4.0, 0, 0.4, 0.55, 0.04, seed=11)
    st_late = run_pipeline(clean, 4.0, 3, 0.4, 0.55, 0.04, seed=11)
    st_none = run_pipeline(clean, 4.0, -1, 0.4, 0.55, 0.04, seed=11)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    imgs = [st_none["final"], st_late["final"], st_early["final"]]
    titles = ["不降噪再压", "压完再降噪", "早降噪再压"]
    colors = [WAVE, GOLD, TEAL]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.5)
    fig.suptitle("二次压缩：块效应叠在沙上更难受；早降噪再压，通常更划算", fontsize=13, color=INK)
    save_fig(fig, "ch09_recompress_stack.png")


def plot_sharpen_vs_nr():
    """别和锐化死磕：降噪未净 + 猛锐 → 沙回潮。"""
    use_style()
    clean = make_clean(96, 150)
    rng = np.random.default_rng(21)
    after, _ = apply_gain(clean, 0.045, 4.0, rng)
    mild = soft_denoise(after, 1.2)
    light = sharpen(mild, 0.45)
    hard = sharpen(mild, 2.4)

    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.5), layout="constrained")
    imgs = [after, mild, light, hard]
    titles = ["含噪成片前", "轻度降噪", "降噪+轻锐", "降噪+猛锐"]
    colors = [MUTED, TEAL, TEAL, WAVE]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[3].text(
        0.5,
        -0.14,
        "残余沙被锐化喊回来",
        transform=axes[3].transAxes,
        ha="center",
        fontsize=10,
        color=WAVE,
    )
    fig.suptitle("链路里别和锐化死磕：沙还在时猛锐 = 把高频噪声一起放大", fontsize=13, color=INK)
    save_fig(fig, "ch09_sharpen_vs_nr.png")


def plot_formula_card():
    """增益与有效噪声的教学卡片。"""
    use_style()
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    fig.patch.set_facecolor("#fbf8f2")

    card = FancyBboxPatch(
        (0.4, 0.5),
        9.2,
        4.2,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        facecolor=PAPER_CARD,
        edgecolor=TEAL,
        linewidth=2.0,
    )
    ax.add_patch(card)
    ax.text(5.0, 4.2, "教学公式卡 · 增益与有效噪声", ha="center", fontsize=14, color=TEAL, fontweight="bold")
    ax.text(5.0, 3.45, r"$\sigma_{\mathrm{eff}} \approx \sigma_{\mathrm{base}} \times G$", ha="center", fontsize=18, color=INK)
    ax.text(5.0, 2.85, "有效噪声标准差 ≈ 基础噪声标准差 × 增益 G", ha="center", fontsize=12, color=TEAL)
    ax.text(
        5.0,
        2.15,
        "白话：基础噪声标准差 × 增益 ≈ 你在画面上看到的沙子粗细。\n"
        "G 拧大，亮了，沙也粗了——不是「多了一种新噪声」，是旧噪声被一起抬高。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.text(
        5.0,
        1.15,
        "落地：能靠补光 / 稳住曝光少抬 ISO，往往比后期猛降噪更划算。",
        ha="center",
        fontsize=11,
        color=WAVE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=SOFT, edgecolor=WAVE, linewidth=1.2),
    )
    save_fig(fig, "ch09_formula_card.png")


def plot_my_pipeline():
    """改这里：按用户旋钮跑一条链路，四列对照。"""
    use_style()
    clean = make_clean(96, 150)
    stage = int(MY_DENOISE_STAGE)
    st = run_pipeline(
        clean,
        gain=float(MY_GAIN),
        denoise_stage=stage,
        sharpen_amt=float(MY_SHARPEN),
        recompress_amt=float(MY_RECOMPRESS),
        base_sigma=float(MY_BASE_SIGMA),
        seed=42,
    )
    stage_names = {0: "传感器后", 1: "ISP中", 2: "成片后", 3: "二次压缩后", -1: "不降噪"}
    name = stage_names.get(stage, f"stage={stage}")

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6), layout="constrained")
    imgs = [clean, st["sensor_gain"], st["after_isp"], st["final"]]
    titles = [
        "干净参考",
        f"增益后\nG={MY_GAIN:g} σ≈{st['sigma_eff']:.3f}",
        f"ISP后\n锐化={MY_SHARPEN:g}",
        f"终局\n降噪@{name}\n再压={MY_RECOMPRESS:g}",
    ]
    colors = [TEAL, WAVE, GOLD, INK]
    for ax, img, title, color in zip(axes, imgs, titles, colors):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(1.3)

    fig.suptitle("我的链路对照（只受「改这里」影响）", fontsize=13, color=INK)
    save_fig(fig, "ch09_my_pipeline.png")


def self_check():
    clean = make_clean(64, 96)

    # 1) 增益越大，有效 σ 越大，增益后 MSE 对干净图更大（暗场抬亮后夹断也会差，但沙应更明显）
    img1, s1 = apply_gain(clean, 0.04, 1.0, np.random.default_rng(1))
    img4, s4 = apply_gain(clean, 0.04, 4.0, np.random.default_rng(1))
    assert s4 > s1 * 3.5, (s1, s4)
    # 平坦区方差：高增益应更大
    flat = (slice(8, 24), slice(8, 40))
    assert float(np.var(img4[flat])) > float(np.var(img1[flat])) * 1.5

    # 2) 相对「同链路无噪参考」，早降噪终局误差应小于晚降噪
    #    （晚降噪容易靠糊抹块效应，对干净图方差可能假好看，故不比平坦方差）
    st_e = run_pipeline(clean, 4.0, 0, 0.5, 0.55, 0.05, seed=9)
    st_l = run_pipeline(clean, 4.0, 3, 0.5, 0.55, 0.05, seed=9)
    mse_early = float(np.mean((st_e["final"] - st_e["clean_ref"]) ** 2))
    mse_late = float(np.mean((st_l["final"] - st_l["clean_ref"]) ** 2))
    assert mse_early < mse_late, (mse_early, mse_late)

    # 3) 猛锐相对轻锐：在「轻度降噪后」高频能量更高（残余沙被放大）
    rng = np.random.default_rng(5)
    after, _ = apply_gain(clean, 0.05, 4.0, rng)
    mild = soft_denoise(after, 1.2)
    light = sharpen(mild, 0.4)
    hard = sharpen(mild, 2.2)
    # 用与模糊的残差能量近似「高频」
    def hf_energy(img):
        return float(np.mean((img - box_blur(img, 3)) ** 2))

    assert hf_energy(hard) > hf_energy(light) * 1.8

    # 4) 二次压缩强度上升 → 与压缩前差异变大
    base = mild.copy()
    soft_c = recompress(base, 0.1, np.random.default_rng(8))
    hard_c = recompress(base, 0.7, np.random.default_rng(8))
    d_soft = float(np.mean((soft_c - base) ** 2))
    d_hard = float(np.mean((hard_c - base) ** 2))
    assert d_hard > d_soft * 2.0, (d_soft, d_hard)

    print(
        f"自检：增益1→4 σ {s1:.4f}→{s4:.4f}；"
        f"对参考 MSE 早={mse_early:.5f} < 晚={mse_late:.5f}；"
        f"猛锐HF={hf_energy(hard):.5f} > 轻锐HF={hf_energy(light):.5f}；"
        f"重压差={d_hard:.5f} > 轻压差={d_soft:.5f}"
    )
    print("自检通过")


def main():
    use_style()
    plot_pipeline_map()
    plot_formula_card()
    plot_gain_amplify()
    plot_isp_bake()
    plot_where_denoise()
    plot_recompress_stack()
    plot_sharpen_vs_nr()
    plot_my_pipeline()
    self_check()


if __name__ == "__main__":
    main()
