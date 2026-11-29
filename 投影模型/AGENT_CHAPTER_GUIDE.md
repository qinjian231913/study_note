# 投影模型专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文结构（不要抄它的拼接内容）：`视频图片拼接防抖/09-projection.html` 与 `视频图片拼接防抖/code/ch09_projection.py`。样式已在 `投影模型/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）
- `assets/images/` 下本篇导出图（若用 OpenCV）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-why.html` | `code/ch00_why.py` |
| 1 | `01-three-resolutions.html` | `code/ch01_pipeline.py` |
| 2 | `02-ppd.html` | `code/ch02_ppd.py` |
| 3 | `03-erp.html` | `code/ch03_erp.py` |
| 4 | `04-case-8k.html` | `code/ch04_case_8k.py` |
| 5 | `05-case-5k.html` | `code/ch05_case_5k.py` |
| 6 | `06-perspective.html` | `code/ch06_perspective.py` |
| 7 | `07-family.html` | `code/ch07_family.py` |
| 8 | `08-resample.html` | `code/ch08_resample.py` |
| 9 | `09-lens.html` | `code/ch09_lens.py` |
| 10 | `10-player.html` | `code/ch10_player.py` |
| 11 | `11-calculator.html` | `code/ch11_calculator.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌 SVG 与拼接专题相同，旁边文字是「投影模型 · VR 全景」。
- 导航：目录 `index.html`、上一篇、本篇 `aria-current="page"`、下一篇。
- 有 `kicker`、`h1`、`lede`、`meta`+`pill`、`nav.toc`。
- 顺序：现象 → 白话概念 → 至少一图（`assets/figures/...`，图注「图 N-k　……」）→ 公式（`p.formula`，旁边白话）→ 至少一处交互（`div.playground` 里 canvas + 滑块，读数写到 `p.readout`）→ 「跑一下」`callout.run` → 「改这里」`callout.try` → `details.quiz` 至少 3 题 → 下一篇段落 → `nav.crumbs`。
- 第 0 篇上一篇指向 `index.html`。下一篇用上表文件名，不要写「待写」。
- 交互用页面内 `<script>`，颜色 WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。不要引入外部库。

## 脚本

在 `投影模型/` 目录运行：

```
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python code/chNN_*.py
```

本机若已有虚拟环境，用上面的命令。不要把 `.venv` 提交进仓库，也不要提交指向别的目录的符号链接：GitHub Pages 的 Jekyll 会跟随它，目标不在仓库里时整站构建失败。若沙箱里 matplotlib 崩溃，用不受限权限重跑。

- 顶部 `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。课文对照图用固定参数，每次都重画。
- `SHOW_WINDOW = False`，再 `matplotlib.use("Agg")`。
- `from plot_style import INK, MUTED, TEAL, WAVE, finish, use_style`。
- 颜色：WAVE `#c24d28`，TEAL `#0e6b66`。OpenCV 用 BGR，交给 Matplotlib 前 `[:, :, ::-1]`。
- `self_check()` 断言关键公式，打印「自检通过」。跑完必须看到这五个字。
- 图注与网页一致，dpi 140，`bbox_inches="tight"`。

## 全专题锁定的数（不要另算一套）

等距柱状图覆盖 360°×180°。像素/度 = 宽/360 = 高/180。

- 7680×3840：21.333 像素/度。透视中心焦距 f = 21.333×180/π ≈ 1222 像素。屏幕 1920 宽时，中心 1:1 的视场 = 2·arctan(960/1222) ≈ 76°。像素沿角度铺匀则是 1920/21.333 = 90°。
- 5248×2624：正好 2:1，14.578 像素/度。f ≈ 835 像素。中心 1:1 视场 ≈ 98°。
- 1920 屏幕、透视投影、只看中心：90° 约 16.8 像素/度，100° 约 14.1，110° 约 11.7。公式：f = (宽/2)/tan(视场/2)，中心像素/度 = f×π/180。
- 眼缓冲余量大约 1.0～1.3 倍屏幕，留给滤波和镜片再采样。再大就是浪费。软件 FOV 不要为了清晰改得比镜片窄，那是把画面放大去填镜片，会更糊。
- 90° 时，8K 窗口里按中心密度大约有 2445 个真实像素宽，屏幕只有 1920，片源略富余。5248 在 90° 窗口里大约只有 1670，画到 1920 会略糊。

第 0–2 篇不要把第 4、5 篇的完整算例提前讲完。可以提到「后面会把 7680 和 5248 代进去」，但本篇把现象、三条分辨率、像素/度讲透。
