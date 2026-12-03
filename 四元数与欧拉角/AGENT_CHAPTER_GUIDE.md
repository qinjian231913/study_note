# 四元数与欧拉角专题 · 章节写作约定

读者是零基础。短句，先现象后公式，公式旁必有白话，多用生活类比（手机翻面、飞机姿态、VR 抬头）。简体中文。宁可写长，不要跳步。

范文：`投影模型/` 或 `色域/` 带 playground 的篇章。样式已在 `四元数与欧拉角/assets/style.css`，不要改这个文件，也不要改 `index.html` 和其他篇章。

## 本篇只许改这些

- 本篇 HTML（文件名见下表）
- `code/chNN_*.py`（只此一课）
- `assets/figures/chNN_*.png`（脚本生成）

不要改 `plot_style.py`、`index.html`、`assets/style.css`、其他章节。

## 文件名

| 篇 | HTML | 脚本 |
| --- | --- | --- |
| 0 | `00-why-orientation.html` | `code/ch00_why_orientation.py` |
| 1 | `01-2d-angle.html` | `code/ch01_2d_angle.py` |
| 2 | `02-3d-axes.html` | `code/ch02_3d_axes.py` |
| 3 | `03-rotation-matrix.html` | `code/ch03_rotation_matrix.py` |
| 4 | `04-euler-angles.html` | `code/ch04_euler_angles.py` |
| 5 | `05-gimbal-lock.html` | `code/ch05_gimbal_lock.py` |
| 6 | `06-axis-angle.html` | `code/ch06_axis_angle.py` |
| 7 | `07-quaternion.html` | `code/ch07_quaternion.py` |
| 8 | `08-quat-rotate.html` | `code/ch08_quat_rotate.py` |
| 9 | `09-conversions.html` | `code/ch09_conversions.py` |
| 10 | `10-slerp.html` | `code/ch10_slerp.py` |
| 11 | `11-playground.html` | `code/ch11_playground.py` |

## 页面骨架

- `<html lang="zh-CN">`，品牌文字：「四元数 · 欧拉角」。
- 导航：目录、上一篇、本篇 `aria-current`、下一篇。
- 顺序：现象 → 白话 → 至少一图（图注「图 N-k」）→ 公式白话 → playground → run → try → quiz≥3 → 下一篇 → crumbs。
- 第 0 篇上一篇 `index.html`；第 11 篇下一篇回 `index.html`。
- 交互颜色：WAVE `#c24d28`、TEAL `#0e6b66`、INK `#1c1915`。无外部库。

## 脚本

在 `四元数与欧拉角/` 运行；不提交 `.venv`。

- `# ===== 改这里 =====` 只影响 `chNN_my_*.png`。
- `SHOW_WINDOW = False` + Agg；`self_check()` 打印「自检通过」。
- dpi 140。
- 3D 图可用 Matplotlib `Axes3D`；颜色 WAVE / TEAL。

## 全专题锁定的约定

- **右手坐标系**；正旋转方向按右手定则。
- **主动旋转**（转物体 / 转向量）：教学默认。被动（转坐标系）若出现，必须显式标明，且与主动差一个转置/逆。
- **欧拉角默认顺序 ZYX**：先绕 Z（yaw 偏航），再绕 Y（pitch 俯仰），再绕 X（roll 滚转）。正文写清「先应用谁」；若展示其他顺序，用对照表，不要默默换。
- 角度：交互控件用**度**；公式可写弧度，旁注 \(\pi\) rad = 180°。
- **单位四元数**：\(\|q\|=1\)；同一姿态 \(q\) 与 \(-q\) 等价，插值/跟踪前要处理符号连续。
- 四元数分量顺序教学默认 **\((w,x,y,z)\)**（标量在前）。若提库差异（如某些 API 用 `xyzw`），用 callout 点一句即可。
- 轴角：单位轴 \(\hat{n}\)，角 \(\theta\)；与四元数 \(q = (\cos(\theta/2),\,\hat{n}\sin(\theta/2))\)。
- **不展开**：李群/李代数长文、完整刚体动力学、万向节机械结构工程图细节（死锁只讲自由度丢失直觉）。
- **不抢题**：复数深度留给「复数在计算机领域的应用」；陀螺积分链路留给拼接防抖 22–23，本专题只教表示与换算。
