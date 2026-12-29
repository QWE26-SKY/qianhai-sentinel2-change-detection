# 分阶段 AI 提示词模板包（Copy-Paste Prompt Pack）

使用前，先将下面 4 个占位符替换成你自己的信息，然后按 **Stage 1 → Stage 4** 依次发给你的 AI 编程助手（确保 AI 已阅读根目录的 `AGENTS.md`）：

- `[ROI_KEY]`：你在 `configs/roi.json` 里的英文键名（如 `guangming`）
- `[ROI_NAME]`：中文地名（如 `深圳光明科学城`）
- `[BBOX]`：约 10×10 km 经纬度范围 `[west, south, east, north]`
- `[T1_DATE]` / `[T2_DATE]`：两期影像日期（同季节优先，如 `2023-11-20` 与 `2026-01-08`）

---

## Stage 1：数据接入、对齐与辐射定标校验

```text
请先阅读仓库根目录的 AGENTS.md，并严格遵守其中的所有科学规范。
我现在要开展新研究区 [ROI_NAME]（key: [ROI_KEY]，bbox: [BBOX]，T1=[T1_DATE]，T2=[T2_DATE]）的 Sentinel-2 L2A 地表变化检测。

请你完成 Stage 1：
1. 更新 configs/roi.json，加入 [ROI_KEY] 配置；检查本地 Python 环境与可用依赖。
2. 我已经（或即将）把两期 7 个波段（B02/B03/B04/B08/B11/B12/SCL）放入 data/raw/t1 和 data/raw/t2（若尚未下载，请先指导我检索/下载）。
3. 运行 scripts/01_ingest_local.py（或 01_download_roi.py）将两期裁剪对齐到统一 UTM 网格，并校验 PB>=04.00 的 -1000（offset=-0.1）辐射定标。
4. 运行 scripts/02_quicklook_preview.py 生成真彩色对比图和 6 格校验图，并亲自查看图片核验：
   - ROI 覆盖率是否 100%、云/云影率是否 < 2%；
   - 定标前后植被/水体 NDVI 是否正常；
   - 肉眼可见有哪些显著地表变化。
```

---

## Stage 2：最小 `ΔNDVI` 基线与假变化误差诊断

```text
Stage 1 的真彩色和定标校验已确认无误。现在请推进 Stage 2：
1. 适配并运行 scripts/03_ndvi_baseline.py（注意输出文件名和参数适配 [ROI_KEY]），完成 SCL 去云、ΔNDVI 计算、|ΔNDVI|>=0.20 阈值分割与 8 邻域连通域（>=0.25 ha）滤波。
2. 输出多阈值敏感性表（0.15/0.20/0.25/0.30）、T1->T2 的 SCL 地类转移面积统计，以及 6 组局部放大验错图。
3. 请你直接查看生成的总览图与局部放大图，帮我用定量数据 + 物理成因回答：
   - 基线在哪里分对了？
   - 假变化主要来自哪里（水体浊度/船只/阴影/季节植被）？占总检出面积的百分比是多少？
   - 有没有明显肉眼可见但 ΔNDVI 漏检的“裸土->建筑”区域？
```

---

## Stage 3：多特征栈、200 点人工盲标与监督模型评估

### Stage 3A：构建特征栈并启动标注台
```text
基于 Stage 2 暴露出的误差来源，现在请推进 Stage 3A：
1. 运行 scripts/04_build_features_and_samples.py（适配 [ROI_KEY]），构建 17 维 10m 光谱变化特征栈（含 20m SWIR 双线性升采样与 6 波段 CVA 模长），并按 4 层分层随机抽样 200 个点（点距 >=120m，盲序打乱，严禁 AI 代标）。
2. 查看样本分布图和示例切片准星是否清晰，然后启动 scripts/05_label_app.py 本地标注台（端口 5055），把访问地址和标注口径发给我。
```

*(此时你打开浏览器花 5–10 分钟标完 200 个点，然后对 AI 回复「标完了」，再发 Stage 3B。)*

### Stage 3B：训练评估与空间对比
```text
200 个点我已经全部标注完成。现在请推进 Stage 3B：
1. 核查我标注结果的类别分布与待定点数量。
2. 运行 scripts/06_train_and_eval.py：叠加 5 维 3×3 空间邻域特征（共 22 维），采用 5 折分层交叉验证（默认均衡阈值 p=0.50，零阈值泄漏）同台对比 Stage 2 基线、逻辑回归与随机森林。
3. 输出混淆矩阵、Precision/Recall/F1、PR-AUC/ROC-AUC、Top 特征重要性、全区变化面积分解，以及 Olofsson (2014) 分层无偏面积 95% 置信区间。
4. 亲自查看生成的指标图、全区对比图和局部放大图，确认排版无遮挡、水体假变化是否显著下降。
```

---

## Stage 4：交互地图、1 页技术报告与一键复现封版

```text
Stage 3 的模型指标和图件已确认无误。现在请完成 Stage 4 最终交付封装：
1. 运行 scripts/07_build_interactive_map.py 生成精确重投影到 Web 墨卡托的独立可缩放交互地图 HTML（含 T1/T2 对比、RF vs 基线切换、Top-15 变化热点与低空巡检建议弹窗、验证点图层）。
2. 基于本项目真实运行数据，撰写 1 页技术报告（Markdown 版 + 可直接 Ctrl+P 导出 A4 PDF 的 HTML 版），确保“一句话问题定义”和“一句话误差来源”清晰有力。
3. 更新 run_all.py 与 README.md，端到端实测一遍 `python run_all.py` 确认一键零报错复现，并整理 git commit 与 v1.0.0 tag。
```
