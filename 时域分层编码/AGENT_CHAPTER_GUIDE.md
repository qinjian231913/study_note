# 时域分层编码专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比。简体中文。宁可写长，不要跳步。

范文：`视频降噪/` 或 `HDR/` 带 playground 的篇章。样式已在 `时域分层编码/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-drop-frames.html` | `code/ch00_drop_frames.py` |
| 1 | `01-ipb.html` | `code/ch01_ipb.py` |
| 2 | `02-orders.html` | `code/ch02_orders.py` |
| 3 | `03-gop.html` | `code/ch03_gop.py` |
| 4 | `04-hierarchical-b.html` | `code/ch04_hierarchical_b.py` |
| 5 | `05-temporal-id.html` | `code/ch05_temporal_id.py` |
| 6 | `06-extraction.html` | `code/ch06_extraction.py` |
| 7 | `07-latency.html` | `code/ch07_latency.py` |
| 8 | `08-qp-cascade.html` | `code/ch08_qp_cascade.py` |
| 9 | `09-usecases.html` | `code/ch09_usecases.py` |
| 10 | `10-h264-vs-h265.html` | `code/ch10_h264_vs_h265.py` |
| 11 | `11-playground.html` | `code/ch11_playground.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌文字：「时域分层 · 可砍的帧率」。
- 导航：目录、上一篇、本篇 `aria-current`、下一篇。
- 顺序：现象 → 白话 → 至少一图（图注「图 N-k」）→ 公式白话 → playground → run → try → quiz≥3 → 下一篇 → crumbs。
- 第 0 篇上一篇 `index.html`；第 11 篇下一篇回 `index.html`。
- 交互颜色：WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。无外部库。

## 脚本

在 `时域分层编码/` 运行；不提交 `.venv`。

- `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。
- `SHOW_WINDOW = False` + Agg；`self_check()` 打印「自检通过」。
- dpi 140。

## 全专题锁定的约定

- 教学默认用 **二进（dyadic）分层 B** 小例子：GOP 大小 4 或 8。
- **子表示到 Tid=k 包含层 0…k**，不是只含 k。
- 抽取规则口诀：**低层不得参考更高时间层**；抽掉高层后仍应可解。
- 帧率口诀（二进）：每去掉最高一层，帧率大约 **减半**。
- TemporalId 教学编号从 **0** 起。
- 延迟：分层 B 编码等待与 GOP 相关；给数量级直觉即可。
- 不展开 CABAC / 变换量化细节；空间/质量可伸缩只对比一句。
- **不展开 VVC 全文**；对照锁定 H.264 与 H.265。

## H.264 vs H.265（写作必须对齐的差异）

正文与配图统一用下列口径；第 5–6 篇可点到，**第 10 篇必须整表对照**，第 11 篇交互可切换标注模式。

| 点 | H.264/AVC（时间可伸缩） | H.265/HEVC |
| --- | --- | --- |
| 层号在哪 | 纯 Annex A 的 VCL 头**不带**时间层号；SVC 用 **prefix NAL**（及可伸缩片）里的 `temporal_id`；也可用 SEI 子序列等约定 | 每个 VCL NAL 头：`TemporalId = nuh_temporal_id_plus1 − 1`（plus1 不可为 0） |
| 抽层 | 分层预测结构可做时间可伸缩；要「按层号剥」，常依赖 SVC 信令或额外约定 | 规范内子码流抽取；网元可读 NAL 头 Tid 丢弃高层 |
| 兼容 | SVC 时间基层可保持 AVC 兼容（老解码器忽略前缀） | 主档时间子层是常规能力，不必先上完整空间/质量可伸缩 |
| 上切层 | 不按 HEVC 的 TSA/STSA 同一套名字讲 | **TSA / STSA** 指示可从较低时间子层往上切 |

注意：分层 B **预测结构**两边都能用；差异主要在**信令与抽取是否开箱**，不要写成「只有 H.265 才能分层 B」。
