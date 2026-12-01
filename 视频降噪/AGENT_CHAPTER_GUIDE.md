# 视频降噪专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文：`HDR/` 或 `色域/` 带 playground 的篇章。样式已在 `视频降噪/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）
- `assets/images/` 下本篇导出图（若用）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-grain.html` | `code/ch00_grain.py` |
| 1 | `01-noise-model.html` | `code/ch01_noise_model.py` |
| 2 | `02-spatial-temporal.html` | `code/ch02_spatial_temporal.py` |
| 3 | `03-spatial-filters.html` | `code/ch03_spatial_filters.py` |
| 4 | `04-temporal-avg.html` | `code/ch04_temporal_avg.py` |
| 5 | `05-flow-fuse.html` | `code/ch05_flow_fuse.py` |
| 6 | `06-bm3d-family.html` | `code/ch06_bm3d_family.py` |
| 7 | `07-failure-modes.html` | `code/ch07_failure_modes.py` |
| 8 | `08-metrics.html` | `code/ch08_metrics.py` |
| 9 | `09-pipeline.html` | `code/ch09_pipeline.py` |
| 10 | `10-deep-overview.html` | `code/ch10_deep_overview.py` |
| 11 | `11-playground.html` | `code/ch11_playground.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌 SVG 与其他专题相同，旁边文字是「视频降噪 · 去沙留纹」。
- 导航：目录 `index.html`、上一篇、本篇 `aria-current="page"`、下一篇。
- 有 `kicker`、`h1`、`lede`、`meta`+`pill`、`nav.toc`。
- 顺序：现象 → 白话概念 → 至少一图（图注「图 N-k　……」）→ 公式（`p.formula` + 白话）→ 至少一处交互（`div.playground`）→ `callout.run` → `callout.try` → `details.quiz` ≥3 → 下一篇 → `nav.crumbs`。
- 第 0 篇上一篇指向 `index.html`。第 11 篇下一篇回 `index.html`。
- 交互用页面内 `<script>`，颜色 WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。不要引入外部库。

## 脚本

在 `视频降噪/` 目录运行；不要提交 `.venv`。

- 顶部 `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。
- `SHOW_WINDOW = False` + Agg；`from plot_style import ...`；`self_check()` 打印「自检通过」。
- dpi 140，`bbox_inches="tight"`。
- 合成噪声默认用 **加性高斯白噪声（AWGN）**，强度用 σ（相对 0–1 或 0–255 时在文中写清）。
- OpenCV 用 BGR；交给 Matplotlib 前 `[:, :, ::-1]`。

## 全专题锁定的约定

- 教学噪声模型默认 **AWGN**；泊松 / 色度 / 压缩噪声可展示，但公式不抢戏。
- 时域平均教学口诀：独立噪声、N 帧平均，标准差约降为 **1/√N**（理想静止对齐时）。
- 光流：本专题只讲「对齐再用」；推导与实现细节指向 `视频图片拼接防抖/`，不要另起一套光流教材。
- BM3D / VBM4D：讲清「分组 → 联合滤波 → 聚合」三步；不必嵌入完整参考实现，可用示意 + 简化实验。
- 第 10 篇深度方法：**不写训练代码、不要求下载大权重**；概念与对比即可。
- 与锐化：降噪后再猛锐会把残余噪声放大——第 7 / 9 篇点到即可。
