# 🛰️ 深圳前海 Sentinel-2 双时相地表变化自动检测（v1.0）

> **空天地协同场景**：面向大湾区高强度城市更新区域，利用免费开源的 10 m 分辨率 Sentinel-2 L2A 卫星影像实现广域地表变化自动筛查、假变化抑制与高优先级热点排序，为**低空经济无人机精准巡检**提供「卫星广域预警 → 低空定点详查」的前端感知基线。

![Week 2 vs Week 3 空间对比](outputs/figures/04_ml_vs_baseline_map.png)

---

## 核心成果速览（`2023-11-20` → `2026-01-08`，深圳前海 106.75 km²）

- **全流程纯 Python 可复现**：不依赖 GPU 或深度学习，从原始 Sentinel-2 L2A GeoTIFF 到全部报告图表、定量指标与可缩放交互地图一条命令复现。
- **真实 200 点盲标定量验证**：4 层分层随机抽样（最小间距 ≥ 120 m 防空间自相关、盲序打乱），经人工目视判读获得 `199` 个有效样本（`19` 变化 / `180` 未变化，`1` 待定剔除），采用 **5 折分层交叉验证（零数据泄漏，默认 `p = 0.50`）** 同台评测：

| 模型 / 方法 | Precision | Recall | **F1-Score** | **PR-AUC** | **ROC-AUC** | 混淆矩阵 `TP / FP / FN / TN` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Week 2 朴素基线 `\|ΔNDVI\| ≥ 0.20` | `0.317` | `0.684` | `0.433` | `0.513` | `0.848` | `13 / 28 / 6 / 152` |
| Week 2 去水体基线 `\|ΔNDVI\| ≥ 0.20` | `0.480` | `0.632` | `0.545` | `0.631` | `0.850` | `12 / 13 / 7 / 167` |
| Week 3 逻辑回归（17 维单像元） | `0.405` | **`0.789`** | `0.536` | `0.566` | `0.910` | `15 / 22 / 4 / 158` |
| Week 3 随机森林（17 维单像元） | `0.636` | `0.368` | `0.467` | `0.611` | `0.909` | `7 / 4 / 12 / 176` |
| **Week 3 随机森林（22 维：光谱 + 3×3 空间邻域）** | **`0.706`** | `0.632` | **`0.667`** | **`0.681`** | **`0.943`** | **`12 / 5 / 7 / 175`** |

- **变化面积统计与无偏交叉验证**：
  - 随机森林全区推理 + ≥ 0.25 ha 连通域滤波总变化面积：**`4.67 km²`**（占研究区 **`4.37%`**，417 个斑块）——其中毁绿/清表施工 `1.73 km²`、竣工绿化/公园 `1.72 km²`、**裸土→建筑/硬化 `1.22 km²`**（弥补单指标 `ΔNDVI` 盲区）；
  - 恒定水体假变化面积由 Week 2 的 `3.94 km²`（占基线 49.7%）降至 **`0.275 km²`**（**-93.0%**）；
  - 基于 199 点分层样本的 **Olofsson (2014) 无偏面积估计（95% CI）**：**`6.28 ± 2.82 km²`**（`[3.46, 9.10] km²`），模型制图面积稳健落入无偏置信区间。

![定量评估与特征重要性](outputs/figures/04_model_comparison_metrics.png)

---

## 一键复现

```powershell
# 1. 克隆仓库并安装依赖（推荐虚拟环境；全流水线亦内置纯 NumPy/PIL 零 GDAL 备选后端）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 获取两期 Sentinel-2 L2A 影像（二选一）
# 方式 A：在线 STAC 自动检索并按 ROI 裁剪下载
python scripts/00_search_scenes.py
python scripts/01_download_roi.py --roi qianhai --item-t1 <ITEM_ID_1> --item-t2 <ITEM_ID_2>
# 方式 B：浏览器从 malagis STAC Downloader / 地理空间数据云下载 T1/T2 的 B02,B03,B04,B08,B11,B12,SCL
#        分别放入 data/raw/t1/ 与 data/raw/t2/

# 3. 一键复现全部图表、定量指标与可缩放交互地图
python run_all.py
```

*(若需亲自重标或复核 200 个样本点，运行 `python scripts/05_label_app.py --port 5055` 并访问 `http://127.0.0.1:5055`。)*

---

## 复用到你的城市（AI-Ready 模板工作流）

本仓库已抽象为一套**可跨城市复用的标准 AI 协同工作流**。只需点击 GitHub 页面右上角 **`Use this template`**（或 `git clone`），配合以下 3 份标准化文档即可让你的 AI 编程助手（Antigravity / Cursor / Claude Code 等）带你从零复刻到任意城市：

- **[`AGENTS.md`](AGENTS.md)**：给 AI 看的工程宪章（固化 `-1000` 辐射定标检查、ROI 级 SCL 云量校验、≥120 m 空间分层盲标、零泄漏 5 折 CV、Web 墨卡托重投影等 6 条红线）。
- **[`docs/AI_PLAYBOOK.md`](docs/AI_PLAYBOOK.md)**：人机协同 4 阶段标准 SOP、通关验收 Gate 与国内网络/断点下载急救包。
- **[`docs/PROMPTS.md`](docs/PROMPTS.md)**：开箱即用的 4 阶段结构化 Prompt 模板（填入 `[ROI_KEY]`、`[BBOX]`、`[T1/T2 日期]` 即可逐步执行）。

---

## 交付物导航

| 交付物 | 路径 | 说明 |
| --- | --- | --- |
| **可缩放交互地图** | `outputs/maps/qianhai_change_map.html` | 双击浏览器打开；含精确 Web 墨卡托对齐、T1↔T2 真彩色淡入/闪烁、RF vs 基线切换、Top-15 热点低空巡检建议弹窗与 199 验证点图层 |
| **1 页技术报告** | `reports/technical_report_v1.md` / `.html` | 完整技术报告（HTML 版本支持浏览器 `Ctrl+P` 一键导出 A4 PDF 放进 Portfolio） |
| **关键配图** | `outputs/figures/` | 第 1 周真彩色对比、第 2 周 `ΔNDVI` 基线与 6 组验错切片、第 3 周模型评估总表与 4 大地标局部验证图 |
| **定量指标与标注** | `outputs/metrics/` & `data/labels/qianhai_200pts_labels.csv` | 全部可溯源 JSON 指标与 200 点人工判读数据集 |

---

## 关键工程避坑与误差复盘

1. **Sentinel-2 PB ≥ 04.00 辐射定标偏移（`-1000` 坑）**：Collection 1 L2A COG 内嵌 `SCALE=0.0001, OFFSET=-0.1`。实测未减 1000 时植被 NDVI 中位数会从 `0.751` 错误压扁至 `0.439`。本项目在导入阶段自动解析 GeoTIFF `GDALMetadata` 与 SAFE XML，并输出定标前后 NDVI 合理性对拍。
2. **为何单指标 `ΔNDVI` 远远不够**：
   - **误检端**：前海湾悬浮泥沙/光照变化与锚地移动货轮导致 `3.94 km²` 水体假变化（占基线 `49.7%`）；冬至前后低太阳高度角导致超高层/山体阴影拉长误报为毁绿；
   - **漏检端**：大铲湾腾讯「企鹅岛」等大量**裸土→建筑/混凝土**建设区两期 NDVI 均在 `0.05–0.15`，`ΔNDVI ≈ 0` 几乎隐身。
3. **22 维多特征 + 空间邻域为何有效**：`CVA`（6 波段光谱变化模长）与 `|ΔBrightness|` 精准捕获裸土建楼，配合 `3×3` 邻域均值过滤单像元阴影边与反光噪声，使随机森林在 5 折 CV 上 F1 较 17 维单像元版本跃升 `+0.200`。

---

## 仓库结构

```text
.
├── run_all.py                          # 一键复现全流水线入口
├── configs/
│   └── roi.json                        # 前海 & 光明科学城 10×10 km 坐标配置
├── data/
│   ├── labels/
│   │   ├── qianhai_200pts_labels.csv   # 200 点盲序人工目视判读真实标签（入库）
│   │   └── sampling_metadata.json      # 分层抽样权重与参数（入库）
│   └── manifests/
│       └── selected_pair.json          # 两期影像元信息、对齐网格与定标校验清单
├── scripts/
│   ├── geotiff_lite.py                 # 轻量 GeoTIFF 编解码 + UTM/WGS84 精确投影
│   ├── 00_search_scenes.py             # STAC 在线检索与 ROI 级 SCL 无云率统计
│   ├── 01_download_roi.py              # STAC 在线裁剪下载与辐射定标校验
│   ├── 01_ingest_local.py              # 本地手动下载影像裁剪对齐（兼容 .tif/.SAFE/.jp2）
│   ├── 02_quicklook_preview.py         # 第 1 周真彩色与 SCL 校验图
│   ├── 03_ndvi_baseline.py             # 第 2 周 ΔNDVI 最小基线、连通域滤波与验错切片
│   ├── 04_build_features_and_samples.py# 第 3 周 17 维特征栈与 200 点分层随机抽样
│   ├── 05_label_app.py                 # 本地 Flask 极速目视判读标注台
│   ├── 06_train_and_eval.py            # 5 折 CV 逻辑回归/随机森林训练、推理与指标评估
│   └── 07_build_interactive_map.py     # 第 4 周 Web 墨卡托对齐可缩放交互地图生成
├── outputs/
│   ├── figures/                        # 报告与 README 高清配图
│   ├── metrics/                        # 第 2 周 & 第 3 周完整定量指标 JSON
│   └── maps/                           # 可缩放交互地图 HTML
└── reports/
    ├── technical_report_v1.md          # 1 页技术报告（Markdown）
    └── technical_report_v1.html        # 1 页技术报告（A4 打印/PDF 版）
```
