# HDR 专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文：`色域/` 或 `投影模型/` 带 playground 的篇章。样式已在 `HDR/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）
- `assets/images/` 下本篇导出图（若用）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-window.html` | `code/ch00_window.py` |
| 1 | `01-nits.html` | `code/ch01_nits.py` |
| 2 | `02-tonemap.html` | `code/ch02_tonemap.py` |
| 3 | `03-pq.html` | `code/ch03_pq.py` |
| 4 | `04-hlg.html` | `code/ch04_hlg.py` |
| 5 | `05-hdr10-meta.html` | `code/ch05_hdr10_meta.py` |
| 6 | `06-photo-vs-video.html` | `code/ch06_photo_vs_video.py` |
| 7 | `07-gainmap.html` | `code/ch07_gainmap.py` |
| 8 | `08-uhdr-compat.html` | `code/ch08_uhdr_compat.py` |
| 9 | `09-livephoto.html` | `code/ch09_livephoto.py` |
| 10 | `10-motion-hdr.html` | `code/ch10_motion_hdr.py` |
| 11 | `11-playground.html` | `code/ch11_playground.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌 SVG 与其他专题相同，旁边文字是「HDR · 亮暗与动图」。
- 导航：目录 `index.html`、上一篇、本篇 `aria-current="page"`、下一篇。
- 有 `kicker`、`h1`、`lede`、`meta`+`pill`、`nav.toc`。
- 顺序：现象 → 白话概念 → 至少一图（图注「图 N-k　……」）→ 公式（`p.formula` + 白话）→ 至少一处交互（`div.playground`）→ `callout.run` → `callout.try` → `details.quiz` ≥3 → 下一篇 → `nav.crumbs`。
- 第 0 篇上一篇指向 `index.html`。第 11 篇下一篇回 `index.html`。
- 交互用页面内 `<script>`，颜色 WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。不要引入外部库。

## 脚本

在 `HDR/` 目录运行；不要提交 `.venv`。

- 顶部 `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。
- `SHOW_WINDOW = False` + Agg；`from plot_style import ...`；`self_check()` 打印「自检通过」。
- dpi 140，`bbox_inches="tight"`。

## 全专题锁定的约定

- 与色域专题分工：本专题主攻**亮度轴**；色域主攻色度三角。Rec.2100 两边都提，但 PQ/HLG 细节只在本专题展开。
- SDR 参考白示意约 **100 nit**（教学用圆整，不纠结演播室精确标准）。
- PQ：按 ST 2084 教学节点讲解（如 0 / 100 / 1000 nit 对应的直觉），不必默写全部系数；脚本可用标准公式自检。
- HLG：强调「相对 / 兼容 SDR」选型差异，不与 PQ 混称。
- Ultra HDR = 静图增益图路线（ISO 21496-1 / Android Ultra HDR）；**不是** HDR10。
- Live Photo / Motion Photo = 封面 + 短视频；与增益图正交，可同文件叠加但概念分开讲。
- 不展开杜比视界私有码流细节；第 5 篇只到「动态元数据」白话。
