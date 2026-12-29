# AI 协同复现标准指南（AI-Ready Playbook）

本指南帮助任何人借助 AI 编程助手（Antigravity / Cursor / Claude Code 等），在 **1–2 天内** 将本项目的「Sentinel-2 双时相地表变化检测流水线」完整复刻到**任意目标城市或园区**（例如深圳光明科学城、香港北部都会区、雄安新区、上海临港等）。

---

## 1. 人机分工原则（谁做什么最稳）

| 阶段 | 人类负责（决策与真值） | AI 负责（工程、计算与可视化） | 通关验收标准（Gate） |
| --- | --- | --- | --- |
| **Stage 0: 建库与选区** | 确定目标城市、研究意义与 ~10×10 km 经纬度范围 | 更新 `configs/roi.json`、检查 Python 环境与依赖 | `configs/roi.json` 新增 ROI 键值，环境可运行 |
| **Stage 1: 数据与定标** | 确认 T1/T2 季节（优先冬旱季）；若网络受阻则用浏览器下载 7 个波段 | 运行检索/对齐脚本，校验 `-1000` 偏移并出真彩色图 | ROI 覆盖率 `100%`、云量 `< 2%`、定标后植被 NDVI ≈ `0.7+` |
| **Stage 2: 基线与验错** | 与 AI 一起肉眼核对局部放大图，总结假变化原因 | 运行 `03_ndvi_baseline.py`，统计阈值敏感性与 SCL 转移 | 说清基线“哪里分对了、哪 3 类错得最严重” |
| **Stage 3: 盲标与建模** | **亲自在标注台完成 200 点目视判读（约 5–10 分钟）** | 构建 22 维特征栈、启动标注台、跑 5 折 CV 与全区推理 | 有效样本 ≈ 200，产出混淆矩阵、P/R/F1/AUC 与无偏面积 |
| **Stage 4: 交付与发布** | 审阅 1 页报告与交互地图，推送 GitHub 并开启 Pages | 生成 Web 墨卡托交互地图、报告、跑通 `run_all.py` 与打 tag | `python run_all.py` 一键零报错复现全套图表与地图 |

> **最重要的一条铁律**：第 3 阶段的 200 个验证点**必须由你本人对着双视野切片亲手标注**，绝对不能让 AI 伪造标签。正是这 8 分钟的真实人工判读，让你的精度表、混淆矩阵和误差分析在导师和面试官面前 100% 站得住脚。

---

## 2. 快速迁移到新城市的 5 步操作

### Step 1：使用模板并初始化
1. 在 GitHub 点击 **`Use this template`**（或 `git clone` 本仓库）创建你自己的新仓库，并用 AI IDE 打开。
2. 直接让 AI 读取根目录的 [`AGENTS.md`](../AGENTS.md)，理解全套科学红线。

### Step 2：定义你的研究区与两期时间
打开 [`configs/roi.json`](../configs/roi.json)，仿照 `qianhai` 或 `guangming` 添加你的研究区（经纬度跨度约 `0.10° × 0.09°` ≈ `10 × 10 km`）：
```json
"your_city": {
  "name": "你的研究区中文名",
  "name_en": "Your ROI Name",
  "bbox": [west_lon, south_lat, east_lon, north_lat],
  "notes": "关注的变化类型（如填海、科学城建设、矿区复绿等）"
}
```
> **选景避坑**：两期尽量选**同一季节（如均选 11 月–次年 2 月晴天）**，减少植被落叶/返青造成的季节假变化；尽量选同一 MGRS 瓦片号。

### Step 3：获取两期 7 个波段
- **方式 A（网络直连 AWS STAC 畅通）**：使用 `scripts/00_search_scenes.py` 与 `scripts/01_download_roi.py`。
- **方式 B（国内网络更稳，推荐）**：打开 [MalaGIS STAC Downloader](https://tools.malagis.com/zh/stac-downloader) 或 [地理空间数据云](https://www.gscloud.cn/)，下载 T1 与 T2 的 `B02, B03, B04, B08, B11, B12, SCL` 共 14 个文件，分别放入 `data/raw/t1/` 与 `data/raw/t2/`，再运行 `scripts/01_ingest_local.py`。

### Step 4：按 [`PROMPTS.md`](PROMPTS.md) 分阶段推进
不要一次性对 AI 说“帮我做完整个项目”，而是按 `PROMPTS.md` 里的 **Stage 1 → Stage 2 → Stage 3 → Stage 4** 分 4 次下发指令，每完成一个 Stage 核验一次输出图与指标。

### Step 5：验证「三条硬指标」并发布
在终端执行：
```powershell
python run_all.py
```
确认以下三条全部达标后，`git commit` + `git tag v1.0.0` + `git push --tags`，并在 GitHub 开启 **Pages** 展示你的 `outputs/maps/<roi>_change_map.html`：
1. **别人 `git clone` 后一条命令能复现出图**；
2. **有真实定量指标（P / R / F1 / AUC + Olofsson 无偏面积置信区间）**；
3. **能一句话说清问题定义、一句话说清误差来源**。

---

## 3. 常见卡点急救包（实操踩坑总结）

- **`pip install rasterio` 在国内镜像超时 / SSL 报错**：不用死磕 GDAL，本仓库内置了 [`scripts/geotiff_lite.py`](../scripts/geotiff_lite.py) 与纯 NumPy 模型，只需 `numpy + pillow + flask` 即可跑通全流程。
- **浏览器下载 `B08.tif`（~200 MB）中途断开**：只要已下载的前半部分包含了目标 ROI 所在的 COG 瓦片（用 `geotiff_lite.read_geotiff_info` 校验即可），就能直接无损截取出完整 ROI 区域，无需重下。
- **Windows PowerShell 7 闪退（`totalWidth '-17'`）**：切换到 `cmd` 或 `Windows PowerShell 5.1` 执行 `git` 与 `python` 命令即可。
- **计算 NDVI 发现森林只有 `0.4` 左右**：说明忘了扣除 Sentinel-2 PB ≥ 04.00 的 `1000` 偏移（`offset = -0.1`），检查 `metadata.json` 中的 `radiometric_sanity_check`。
