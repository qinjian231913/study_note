# 色域专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文结构（不要抄它的 VR/拼接内容）：`投影模型/00-why.html` 与同主题 `code/ch00_*.py`；或 `傅里叶变换/` 里带 playground 的篇章。样式已在 `色域/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）
- `assets/images/` 下本篇导出图（若用 OpenCV）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-same-rgb.html` | `code/ch00_same_rgb.py` |
| 1 | `01-gamut-vs-space.html` | `code/ch01_gamut_vs_space.py` |
| 2 | `02-cie-diagram.html` | `code/ch02_cie_diagram.py` |
| 3 | `03-srgb-709.html` | `code/ch03_srgb_709.py` |
| 4 | `04-display-p3.html` | `code/ch04_display_p3.py` |
| 5 | `05-rec2020.html` | `code/ch05_rec2020.py` |
| 6 | `06-white-transfer.html` | `code/ch06_white_transfer.py` |
| 7 | `07-convert.html` | `code/ch07_convert.py` |
| 8 | `08-gamut-map.html` | `code/ch08_gamut_map.py` |
| 9 | `09-bitdepth-hdr.html` | `code/ch09_bitdepth_hdr.py` |
| 10 | `10-pipeline.html` | `code/ch10_pipeline.py` |
| 11 | `11-playground.html` | `code/ch11_playground.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌 SVG 与其他专题相同，旁边文字是「色域 · 颜色的盒子」。
- 导航：目录 `index.html`、上一篇、本篇 `aria-current="page"`、下一篇。
- 有 `kicker`、`h1`、`lede`、`meta`+`pill`、`nav.toc`。
- 顺序：现象 → 白话概念 → 至少一图（`assets/figures/...`，图注「图 N-k　……」）→ 公式（`p.formula`，旁边白话）→ 至少一处交互（`div.playground` 里 canvas + 滑块，读数写到 `p.readout`）→ 「跑一下」`callout.run` → 「改这里」`callout.try` → `details.quiz` 至少 3 题 → 下一篇段落 → `nav.crumbs`。
- 第 0 篇上一篇指向 `index.html`。下一篇用上表文件名，不要写「待写」。
- 交互用页面内 `<script>`，颜色 WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。不要引入外部库。

## 脚本

在 `色域/` 目录运行（Windows 可用主题内 `.venv` 或系统 Python，并设好 `MPLCONFIGDIR`）：

```
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/chNN_*.py
```

不要把 `.venv` 提交进仓库，也不要提交指向别的目录的符号链接。

- 顶部 `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。课文对照图用固定参数，每次都重画。
- `SHOW_WINDOW = False`，再 `matplotlib.use("Agg")`。
- `from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style`。
- 颜色：WAVE `#c24d28`，TEAL `#0e6b66`。
- `self_check()` 断言关键原色坐标或矩阵性质，打印「自检通过」。
- 图注与网页一致，dpi 140，`bbox_inches="tight"`。

## 全专题锁定的约定（不要另算一套）

- 色度图统一用 CIE 1931 xy（不是 u′v′），除非某篇明确对比感知均匀。
- 白点默认 D65：`x=0.3127, y=0.3290`（Display P3、sRGB、Rec.709、Rec.2020）。
- DCI-P3 白点若出现，单独标明，不要和 Display P3 混称。
- 原色表（xy）固定如下，正文与脚本共用：

| 空间 | R (x,y) | G (x,y) | B (x,y) |
| --- | --- | --- | --- |
| sRGB / Rec.709 | (0.64, 0.33) | (0.30, 0.60) | (0.15, 0.06) |
| Display P3 | (0.680, 0.320) | (0.265, 0.690) | (0.150, 0.060) |
| Rec.2020 | (0.708, 0.292) | (0.170, 0.797) | (0.131, 0.046) |

- 本专题不展开 PQ/HLG 公式细节；第 9 篇只区分「色域轴」与「亮度轴」。
- Adobe RGB、ProPhoto、ACES 若提及，一笔带过用途，不单开篇，除非用户后续要求加篇。
