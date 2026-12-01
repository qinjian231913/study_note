# 3D 视频专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文结构（不要抄它的投影内容）：`投影模型/00-why.html` 与 `投影模型/code/ch00_why.py`。样式已在 `3D视频/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）
- `assets/images/` 下本篇导出图（若用 OpenCV）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-one-eye.html` | `code/ch00_one_eye.py` |
| 1 | `01-disparity.html` | `code/ch01_disparity.py` |
| 2 | `02-baseline.html` | `code/ch02_baseline.py` |
| 3 | `03-packing.html` | `code/ch03_packing.py` |
| 4 | `04-per-eye-res.html` | `code/ch04_per_eye_res.py` |
| 5 | `05-depth-map.html` | `code/ch05_depth_map.py` |
| 6 | `06-comfort.html` | `code/ch06_comfort.py` |
| 7 | `07-display.html` | `code/ch07_display.py` |
| 8 | `08-2d-to-3d.html` | `code/ch08_2d_to_3d.py` |
| 9 | `09-codec.html` | `code/ch09_codec.py` |
| 10 | `10-vr-stereo.html` | `code/ch10_vr_stereo.py` |
| 11 | `11-calculator.html` | `code/ch11_calculator.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌 SVG 与其他专题相同，旁边文字是「3D 视频 · 双目立体」。
- 导航：目录 `index.html`、上一篇、本篇 `aria-current="page"`、下一篇。
- 有 `kicker`、`h1`、`lede`、`meta`+`pill`、`nav.toc`。
- 顺序：现象 → 白话概念 → 至少一图（`assets/figures/...`，图注「图 N-k　……」）→ 公式（`p.formula`，旁边白话）→ 至少一处交互（`div.playground` 里 canvas + 滑块，读数写到 `p.readout`）→ 「跑一下」`callout.run` → 「改这里」`callout.try` → `details.quiz` 至少 3 题 → 下一篇段落 → `nav.crumbs`。
- 第 0 篇上一篇指向 `index.html`。下一篇用上表文件名，不要写「待写」。
- 交互用页面内 `<script>`，颜色 WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。不要引入外部库。

## 脚本

在 `3D视频/` 目录运行：

```
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/chNN_*.py
```

Windows 本机可用主题内 `.venv` 的 `python`，并设好 `MPLCONFIGDIR`。不要把 `.venv` 提交进仓库，也不要提交指向别的目录的符号链接。

- 顶部 `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。课文对照图用固定参数，每次都重画。
- `SHOW_WINDOW = False`，再 `matplotlib.use("Agg")`。
- `from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style`。
- 颜色：WAVE `#c24d28`，TEAL `#0e6b66`。OpenCV 用 BGR，交给 Matplotlib 前 `[:, :, ::-1]`。
- `self_check()` 断言关键公式，打印「自检通过」。跑完必须看到这五个字。
- 图注与网页一致，dpi 140，`bbox_inches="tight"`。

## 和投影模型的边界

- **本专题**：双眼视差从哪来、怎么拍、怎么包装、舒适区、显示与编码、2D 转 3D。
- **投影模型**：360 片源采到眼缓冲、像素/度、FOV、各类全景投影。立体只作为「左右/上下把单眼分辨率砍半」出现。
- 第 4、第 10 篇引用投影模型的口径时，不要另算一套像素/度公式。左右 SBS：参与横向的宽度 = 片源宽 / 2；上下 TB：参与纵向的高度 = 片源高 / 2。

## 全专题建议锁定的直觉数（正文可细化）

- 人眼瞳距大约 6～7 cm；讲解基线时以此为「接近真实」的锚。
- 舒适区常用「屏幕宽度的视差百分比」来谈，近距与客厅距离给不同预算（正文给可拖示意，勿只丢一个死数）。
- 第 11 篇计算器：基线、目标深度、屏宽、观看距离 → 视差像素与是否出舒适区；与第 1、2、6 篇公式一致。
