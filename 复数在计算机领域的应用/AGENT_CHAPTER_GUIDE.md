# 复数在计算机领域的应用 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文：`四元数与欧拉角/` 第 1 篇（二维角）或 `傅里叶变换/` 前几篇。样式在 `复数在计算机领域的应用/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-why-complex.html` | `code/ch00_why_complex.py` |
| 1 | `01-complex-plane.html` | `code/ch01_complex_plane.py` |
| 2 | `02-arithmetic.html` | `code/ch02_arithmetic.py` |
| 3 | `03-polar.html` | `code/ch03_polar.py` |
| 4 | `04-euler.html` | `code/ch04_euler.py` |
| 5 | `05-2d-rotation.html` | `code/ch05_2d_rotation.py` |
| 6 | `06-phasor.html` | `code/ch06_phasor.py` |
| 7 | `07-spectrum-complex.html` | `code/ch07_spectrum_complex.py` |
| 8 | `08-playground.html` | `code/ch08_playground.py` |

本专题共 **9 篇（第 0–8）**，不要擅自扩成 12 篇。

## 页面骨架

- `<html lang="zh-CN">`，品牌文字：「复数 · 计算机里的用处」。
- 导航：目录、上一篇、本篇 `aria-current`、下一篇。
- 顺序：现象 → 白话 → 至少一图（图注「图 N-k」）→ 公式白话 → playground → run → try → quiz≥3 → 下一篇 → crumbs。
- 第 0 篇上一篇 `index.html`；第 8 篇下一篇回 `index.html`。
- 交互颜色：WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。无外部库。

## 脚本

在 `复数在计算机领域的应用/` 运行；不提交 `.venv`。

- `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。
- `SHOW_WINDOW = False` + Agg；`self_check()` 打印「自检通过」。
- dpi 140。

## 全专题锁定的约定

- 虚数单位写 \(i\)（工程里也有人写 \(j\)，callout 点一句即可，正文统一 \(i\)）。
- 复数默认 \(z = a + bi\)；极式 \(z = r e^{i\theta}\)；\(\theta\) 交互用**度**，公式旁注弧度。
- 二维旋转：点 \(z\)，\(z' = e^{i\theta} z\)（逆时针为正，与四元数专题平面约定一致）。
- **不抢题**：不写完整 DFT/FFT 教程（第 7 篇只解释「桶为什么是复数」并链接傅里叶专题）；不写 3D 四元数（第 5 篇只做 2D 并链接四元数专题）；不做复分析 / 留数 / 分形专章。
- 第 6 篇相量默认**同频率**；不同频叠加点到「不能只用一个箭头」。
