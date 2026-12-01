"""第 9 篇：Live Photo · 封面静图 + 一两秒短视频。

在「HDR」文件夹里运行：

    # Windows PowerShell
    $env:MPLCONFIGDIR="$env:TEMP\\mpl-cache"; python code/ch09_livephoto.py

    # 若有主题内 .venv
    MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/ch09_livephoto.py

图会保存到 assets/figures/。
顶部「改这里」只影响 ch09_my_livephoto.png；课文对照图按固定参数重画。
"""

from pathlib import Path

SHOW_WINDOW = False

import matplotlib

if not SHOW_WINDOW:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Arc

from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style

# ===== 改这里 =====
# 只影响 ch09_my_livephoto.png。
# 平台："apple" = 双文件（静图 + MOV）；"android" = 单文件嵌视频 + XMP。
MY_PLATFORM = "apple"
# 短视频时长（秒）。常见 Live / Motion 大约 1.5～3 秒。
MY_CLIP_SECONDS = 1.5
# 封面关键帧落在整段视频的相对位置：0 = 开头，0.5 = 正中间，1 = 结尾。
MY_KEYFRAME_T = 0.5
# 是否「长按播放」：True = 播短视频；False = 只显示封面静图。
MY_LONG_PRESS = True
# ==================

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "assets" / "figures"
PAPER = "#fffdf8"
SOFT = "#fde8df"
TEAL_SOFT = "#e5f3f1"
GOLD = "#b8860b"
GOLD_SOFT = "#f7efd6"
OK_GREEN = "#2f6f4e"
PURPLE_SOFT = "#efe8f6"
PURPLE = "#6b4f8a"


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {path}")


def live_payload(platform, clip_seconds, keyframe_t, long_press):
    """教学模型：Live / Motion Photo 由封面 + 短视频组成。

    返回 dict，方便自检与「改这里」出图。
    """
    platform = str(platform).lower().strip()
    if platform not in ("apple", "android"):
        raise ValueError("platform 只能是 apple 或 android")
    clip = float(clip_seconds)
    if clip <= 0:
        raise ValueError("clip_seconds 必须 > 0")
    t = float(np.clip(keyframe_t, 0.0, 1.0))
    key_time = t * clip
    if platform == "apple":
        packing = "双文件：静图（HEIC/JPG）+ 短视频（MOV）"
        files = 2
    else:
        packing = "单文件：JPEG/HEIC 里嵌视频，用 XMP 指路"
        files = 1
    mode = "播放短视频" if long_press else "只显示封面静图"
    return {
        "platform": platform,
        "packing": packing,
        "files": files,
        "clip_seconds": clip,
        "keyframe_t": t,
        "key_time": key_time,
        "long_press": bool(long_press),
        "mode": mode,
    }


def fig_cover_clip():
    """图 9-1：Live Photo = 封面静图 + 一两秒短视频。"""
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # cover
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 1.8),
            3.6,
            3.4,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=WAVE,
            linewidth=2.0,
        )
    )
    ax.text(2.3, 4.6, "封面静图", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(2.3, 3.7, "相册列表里\n你最先看见的\n那一张「照片」", ha="center", fontsize=11, color=INK)
    ax.text(2.3, 2.4, "像明信片封面", ha="center", fontsize=10, color=MUTED)

    # plus
    ax.text(4.55, 3.5, "+", ha="center", va="center", fontsize=28, color=WAVE, fontweight="bold")

    # clip strip
    ax.add_patch(
        FancyBboxPatch(
            (5.2, 1.8),
            4.3,
            3.4,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(7.35, 4.6, "短视频（约 1～3 秒）", ha="center", fontsize=13, color=INK, fontweight="bold")
    # mini frames
    for i, x in enumerate((5.55, 6.55, 7.55, 8.55)):
        ax.add_patch(
            Rectangle((x, 2.6), 0.7, 1.1, facecolor=PAPER, edgecolor=TEAL, linewidth=1.4)
        )
        ax.text(x + 0.35, 3.15, f"帧{i+1}", ha="center", fontsize=9, color=TEAL)
    ax.text(7.35, 2.2, "常带一点环境声", ha="center", fontsize=10, color=MUTED)

    ax.text(
        5.0,
        0.7,
        "生活类比：相册缩略图是「明信片封面」；长按才翻开后面那几页动起来的画面。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    ax.set_title("Live / Motion Photo ≈ 封面 + 一两秒视频", color=INK, pad=8)
    save_fig(fig, "ch09_cover_clip.png")


def fig_apple_pair():
    """图 9-2：Apple Live Photo 双文件配对。"""
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    boxes = [
        (0.6, 2.4, 3.8, 2.6, SOFT, WAVE, "静图文件\n.HEIC 或 .JPG\n（封面）"),
        (5.6, 2.4, 3.8, 2.6, TEAL_SOFT, TEAL, "视频文件\n.MOV\n（短片段）"),
    ]
    for x, y, w, h, face, edge, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.08,rounding_size=0.12",
                facecolor=face,
                edgecolor=edge,
                linewidth=2.0,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12, color=INK)

    # link
    ax.annotate(
        "",
        xy=(5.6, 3.7),
        xytext=(4.4, 3.7),
        arrowprops=dict(arrowstyle="<->", color=GOLD, lw=2.2),
    )
    ax.text(5.0, 4.35, "内容标识配对", ha="center", fontsize=11, color=GOLD, fontweight="bold")

    ax.add_patch(
        FancyBboxPatch(
            (1.5, 0.55),
            7.0,
            1.35,
            boxstyle="round,pad=0.06,rounding_size=0.1",
            facecolor=GOLD_SOFT,
            edgecolor=GOLD,
            linewidth=1.6,
        )
    )
    ax.text(
        5.0,
        1.2,
        "Apple Live Photo：两份文件「手挽手」。\n只拷走 JPG、丢掉 MOV → 封面还在，长按不再动。",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    ax.set_title("Apple：HEIC/JPG + MOV 成对出现", color=INK, pad=6)
    save_fig(fig, "ch09_apple_pair.png")


def fig_android_embed():
    """图 9-3：Android Motion Photo 单文件嵌视频 + XMP。"""
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    # outer file
    ax.add_patch(
        FancyBboxPatch(
            (1.0, 0.8),
            8.0,
            5.6,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=PAPER,
            edgecolor=INK,
            linewidth=2.0,
        )
    )
    ax.text(5.0, 6.05, "一个 .JPG / .HEIC 文件（Motion Photo）", ha="center", fontsize=12, color=INK, fontweight="bold")

    layers = [
        (1.5, 4.35, 7.0, 1.35, GOLD_SOFT, GOLD, "XMP 元数据小纸条\n写着：视频从文件第几字节开始、多长"),
        (1.5, 2.7, 7.0, 1.35, SOFT, WAVE, "前半段：普通静图像素（封面）\n老看图软件只读这一段"),
        (1.5, 1.05, 7.0, 1.35, TEAL_SOFT, TEAL, "后半段：嵌进去的短视频字节\n支持的相册按 XMP 指路去播"),
    ]
    for x, y, w, h, face, edge, text in layers:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.1",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.8,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=INK)

    ax.set_title("Android Motion Photo：静图 + 视频塞进「同一个文件」", color=INK, pad=4)
    save_fig(fig, "ch09_android_embed.png")


def fig_longpress():
    """图 9-4：长按为什么能动。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (1.2, 2.2),
            7.6,
            6.0,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=WAVE,
            linewidth=2.0,
        )
    )
    ax.text(5, 7.2, "轻点 / 浏览", ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(5, 5.5, "只显示封面静图\n（关键帧那一格）", ha="center", fontsize=12, color=INK)
    ax.text(5, 3.2, "像翻相册卡片", ha="center", fontsize=11, color=MUTED)
    ax.set_title("默认：静", color=INK)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (1.2, 2.2),
            7.6,
            6.0,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(5, 7.2, "长按 / 3D Touch 一类", ha="center", fontsize=13, color=INK, fontweight="bold")
    # filmstrip
    for i, x in enumerate((1.8, 3.5, 5.2, 6.9)):
        ax.add_patch(Rectangle((x, 4.2), 1.3, 1.8, facecolor=PAPER, edgecolor=TEAL, lw=1.4))
        ax.text(x + 0.65, 5.1, f"{i+1}", ha="center", fontsize=10, color=TEAL)
    ax.annotate(
        "",
        xy=(8.3, 5.1),
        xytext=(1.7, 5.1),
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.6),
    )
    ax.text(5, 3.2, "按时间轴播那一两秒视频", ha="center", fontsize=11, color=MUTED)
    ax.set_title("长按：动", color=INK)

    fig.suptitle("长按不是「让照片自己长脚」，是切换到附带的短视频轨道", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch09_longpress.png")


def fig_timeline():
    """图 9-5：封面关键帧落在短视频时间轴上。"""
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    clip = 1.5
    t = 0.5
    key = t * clip

    ax.set_xlim(-0.15, clip + 0.25)
    ax.set_ylim(0, 3.2)
    # timeline bar
    ax.add_patch(FancyBboxPatch((0, 1.35), clip, 0.55, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=TEAL_SOFT, edgecolor=TEAL, lw=2))
    ax.plot([0, clip], [1.62, 1.62], color=TEAL, lw=2)
    ax.scatter([0, clip], [1.62, 1.62], s=40, color=TEAL, zorder=3)
    ax.text(0, 0.85, "0 s\n开始", ha="center", fontsize=10, color=MUTED)
    ax.text(clip, 0.85, f"{clip} s\n结束", ha="center", fontsize=10, color=MUTED)

    # keyframe
    ax.axvline(key, color=WAVE, ls="--", lw=1.6)
    ax.scatter([key], [1.62], s=120, color=WAVE, zorder=4, edgecolors=INK, linewidths=0.8)
    ax.annotate(
        "封面关键帧\n（相册里那张静图）",
        xy=(key, 1.9),
        xytext=(key, 2.7),
        ha="center",
        fontsize=11,
        color=WAVE,
        arrowprops=dict(arrowstyle="->", color=WAVE, lw=1.4),
    )
    ax.text(
        clip / 2,
        0.25,
        "长按时：从附近往前/往后播完这一小段；松手又回到关键帧。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    ax.set_title("关键帧：静图对应视频里的「定格时刻」", color=INK)
    ax.axis("off")
    save_fig(fig, "ch09_timeline.png")


def fig_orthogonal():
    """图 9-6：与增益图正交——亮度轴 vs 时间轴。"""
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # axes metaphor
    ax.annotate("", xy=(9.2, 1.4), xytext=(1.2, 1.4),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.8))
    ax.annotate("", xy=(1.2, 6.4), xytext=(1.2, 1.4),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.8))
    ax.text(9.2, 1.05, "时间 / 会不会动", ha="right", fontsize=11, color=MUTED)
    ax.text(0.35, 6.4, "亮度 /\n够不够 HDR", ha="center", fontsize=11, color=MUTED)

    # gainmap card (up)
    ax.add_patch(
        FancyBboxPatch(
            (1.8, 4.0),
            3.4,
            2.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=SOFT,
            edgecolor=WAVE,
            linewidth=2.0,
        )
    )
    ax.text(3.5, 5.4, "增益图 / UHDR", ha="center", fontsize=12, color=WAVE, fontweight="bold")
    ax.text(3.5, 4.6, "管「哪里再亮」\n第 7–8 篇", ha="center", fontsize=11, color=INK)

    # live card (right)
    ax.add_patch(
        FancyBboxPatch(
            (5.4, 1.9),
            3.6,
            2.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            linewidth=2.0,
        )
    )
    ax.text(7.2, 3.3, "Live / Motion", ha="center", fontsize=12, color=TEAL, fontweight="bold")
    ax.text(7.2, 2.5, "管「会不会动」\n本篇", ha="center", fontsize=11, color=INK)

    # both corner
    ax.add_patch(
        FancyBboxPatch(
            (5.4, 4.0),
            3.6,
            2.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=PURPLE_SOFT,
            edgecolor=PURPLE,
            linewidth=2.0,
        )
    )
    ax.text(7.2, 5.4, "可以叠在一起", ha="center", fontsize=12, color=PURPLE, fontweight="bold")
    ax.text(7.2, 4.6, "HDR 封面 + 短视频\n概念仍要分开记", ha="center", fontsize=11, color=INK)

    ax.text(
        5.0,
        0.55,
        "正交口诀：增益图 ≠ Live Photo。一个改亮暗，一个加时间。下一篇再讲两者同存时谁先丢。",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    ax.set_title("两条轴：亮度（增益图）与时间（动图）", color=INK, pad=6)
    save_fig(fig, "ch09_orthogonal.png")


def fig_compare_table():
    """图 9-7：Apple vs Android 对照表（教学）。"""
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.axis("off")

    col_labels = ["", "Apple Live Photo", "Android Motion Photo"]
    rows = [
        ["文件怎么装", "静图 + MOV 成对", "单文件嵌视频"],
        ["指路纸条", "配对内容标识", "XMP 写偏移/长度"],
        ["老软件看见", "那张静图", "那张静图"],
        ["长按做什么", "播配对 MOV", "按 XMP 抽出视频播"],
        ["常见翻车", "只拷静图丢 MOV", "另存剥掉尾部视频"],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.02, 0.08, 0.96, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e6dccb")
        cell.set_linewidth(1.0)
        if r == 0:
            cell.set_facecolor(TEAL_SOFT if c else PAPER)
            cell.set_text_props(color=INK, fontweight="bold")
        elif c == 0:
            cell.set_facecolor(SOFT)
            cell.set_text_props(color=INK, fontweight="bold")
        else:
            cell.set_facecolor(PAPER)
            cell.set_text_props(color=INK)
        cell.set_height(0.14)

    ax.set_title("两边名字不同，核心一样：封面 + 短视频", color=INK, pad=8)
    save_fig(fig, "ch09_compare.png")


def fig_mine():
    """改这里 → ch09_my_livephoto.png。"""
    info = live_payload(MY_PLATFORM, MY_CLIP_SECONDS, MY_KEYFRAME_T, MY_LONG_PRESS)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    face = TEAL_SOFT if info["platform"] == "android" else SOFT
    edge = TEAL if info["platform"] == "android" else WAVE
    ax.add_patch(
        FancyBboxPatch(
            (0.5, 4.0),
            9.0,
            3.4,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=face,
            edgecolor=edge,
            lw=2,
        )
    )
    title = "Apple Live Photo" if info["platform"] == "apple" else "Android Motion Photo"
    ax.text(5, 6.7, title, ha="center", fontsize=13, color=INK, fontweight="bold")
    ax.text(5, 5.7, info["packing"], ha="center", fontsize=11, color=INK)
    ax.text(
        5,
        4.7,
        f"文件数示意：{info['files']}　·　时长 {info['clip_seconds']:.1f} s",
        ha="center",
        fontsize=11,
        color=MUTED,
    )

    ax.add_patch(
        FancyBboxPatch(
            (0.5, 0.5),
            9.0,
            3.0,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=GOLD_SOFT if info["long_press"] else PAPER,
            edgecolor=GOLD if info["long_press"] else MUTED,
            lw=1.8,
        )
    )
    ax.text(
        5,
        2.0,
        f"交互：{info['mode']}\n关键帧约在 t = {info['key_time']:.2f} s"
        f"（相对位置 {info['keyframe_t']:.2f}）",
        ha="center",
        va="center",
        fontsize=12,
        color=INK,
    )

    ax = axes[1]
    clip = info["clip_seconds"]
    key = info["key_time"]
    ax.set_xlim(-0.1 * clip, clip * 1.15)
    ax.set_ylim(0, 3)
    ax.add_patch(
        FancyBboxPatch(
            (0, 1.2),
            clip,
            0.6,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=TEAL_SOFT,
            edgecolor=TEAL,
            lw=1.8,
        )
    )
    ax.axvline(key, color=WAVE, ls="--", lw=1.5)
    ax.scatter([key], [1.5], s=100, color=WAVE, zorder=3, edgecolors=INK)
    if info["long_press"]:
        # highlight playback span
        ax.add_patch(Rectangle((0, 1.2), clip, 0.6, facecolor=TEAL, alpha=0.25))
        ax.text(clip / 2, 2.4, "正在播整段短视频", ha="center", fontsize=11, color=TEAL)
    else:
        ax.text(clip / 2, 2.4, "只钉在封面关键帧", ha="center", fontsize=11, color=WAVE)
    ax.text(0, 0.5, "0", ha="center", fontsize=10, color=MUTED)
    ax.text(clip, 0.5, f"{clip:.1f}s", ha="center", fontsize=10, color=MUTED)
    ax.set_title("时间轴示意")
    ax.axis("off")

    fig.suptitle("改这里：平台 / 时长 / 关键帧 / 是否长按", color=INK, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "ch09_my_livephoto.png")


def self_check():
    """固定抽检：包装、关键帧、长按模式。"""
    a = live_payload("apple", 1.5, 0.5, False)
    assert a["files"] == 2
    assert "双文件" in a["packing"]
    assert abs(a["key_time"] - 0.75) < 1e-9
    assert a["mode"] == "只显示封面静图"

    b = live_payload("android", 2.0, 0.25, True)
    assert b["files"] == 1
    assert "XMP" in b["packing"]
    assert abs(b["key_time"] - 0.5) < 1e-9
    assert b["mode"] == "播放短视频"

    # 边界：关键帧钳制到 [0,1]
    c = live_payload("apple", 3.0, 2.5, False)
    assert abs(c["keyframe_t"] - 1.0) < 1e-9
    assert abs(c["key_time"] - 3.0) < 1e-9

    mine = live_payload(MY_PLATFORM, MY_CLIP_SECONDS, MY_KEYFRAME_T, MY_LONG_PRESS)
    assert mine["clip_seconds"] == float(MY_CLIP_SECONDS)
    assert 0.0 <= mine["keyframe_t"] <= 1.0
    if MY_LONG_PRESS:
        assert "短视频" in mine["mode"]
    else:
        assert "封面" in mine["mode"]

    print("自检通过")


def main():
    use_style()
    fig_cover_clip()
    fig_apple_pair()
    fig_android_embed()
    fig_longpress()
    fig_timeline()
    fig_orthogonal()
    fig_compare_table()
    fig_mine()
    self_check()


if __name__ == "__main__":
    main()
