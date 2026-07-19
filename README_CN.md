# 光控神经形态事件感知后端验证

> **科学边界：**仓库自带结果全部是合成演示，不是实验结果。软件 surrogate 不是 NbO₂ 器件模型。没有实测供电电压/电流或平均功率时，硬件 Energy/event 始终为 `N/A`。

## 项目动机与科学问题

本项目验证一个系统级假设：具有状态依赖非线性响应的 NbO₂–浮栅晶体管抑制反馈回路，能否放大动态视觉事件流中的微小时间异常，使后端在保持或提高异常检测能力的同时，减少传输字节数和决策延迟。项目不会预设硬件优势，而是用相同数据划分、相同分类器和相同随机种子公平比较原始事件、软件事件特征、回路特征和融合特征。

```mermaid
flowchart LR
  A["视觉事件流/脉冲"] --> B["校验与按 recording 分组窗口"]
  A --> C["NbO₂ 抑制反馈回路"]
  C --> D["实测 Out1/Out2"]
  B --> E["原始事件与软件特征"]
  D --> F["时域/频域/非线性/耦合特征"]
  E --> G["复杂度匹配的异常模型"]
  F --> G
  G --> H["仅用验证集选择阈值"]
  H --> I["异常结果与 Agent JSON"]
  I --> J["AUPRC/延迟/压缩/实测能耗"]
  K["合成事件 + 明确标记 surrogate"] -. "仅软件测试" .-> B
  K -. "仅软件测试" .-> F
```

## 30 秒说明

- 生成周期运动场景并插入十类微异常。
- 按对数亮度变化超过阈值的事件相机机制产生 ON/OFF 事件。
- 用明确标记为 surrogate 的双变量非线性系统完成软件链路测试。
- 提取事件、波形、频域、非线性动力学和 Out1/Out2 耦合特征。
- 按 `recording_id` 分组划分，禁止相邻时间窗泄漏。
- 在同一 Logistic Regression/Random Forest 流程下比较四种表示。
- 优先报告 AUPRC，并报告延迟、压缩、置信区间和完整来源。
- 只有实测 `V(t) × I(t)` 或实测平均功率才能计算能耗。
- 提供流式检测和可选 FastAPI Agent 接口。

## 5 分钟快速开始

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml
```

### Linux/macOS

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
make test
make demo
```

## 四种表示与公平比较

| 表示 | 内容 | 用途 |
|---|---|---|
| `raw_event` | 正负极性粗粒度事件张量 | 原始事件基线 |
| `software_event_features` | 计数、间隔、极性、空间与熵特征 | 软件基线 |
| `circuit_features` | Out1/Out2 时域、频域、非线性与耦合特征 | 回路表示 |
| `circuit_event_fusion` | 事件与回路特征融合 | 融合表示 |

四种表示共享完全相同的 recording 级划分、缺失值处理、验证集阈值、模型和随机种子。标签不会进入特征提取、归一化或阈值选择。

## 数据格式

事件流标准字段：

```text
timestamp_us, x, y, polarity, sample_id, run_id, recording_id, label, anomaly_type
```

回路波形标准字段：

```text
timestamp_us, vin_v, out1_v, out2_v, sample_id, run_id, recording_id,
label, anomaly_type, operating_voltage_v, v_supply_v, i_supply_a, power_w
```

功率字段允许为空。真实原始数据只读，处理结果写入 `data/interim/` 或 `data/processed/`。

## 主要命令

```powershell
python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli prepare --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli extract-features --config configs/feature_extraction.yaml
python -m neuromorphic_event_backend.cli train --config configs/classical_models.yaml --representation circuit_features
python -m neuromorphic_event_backend.cli benchmark --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli ablation --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli serve --config configs/online_inference.yaml
```

## 导入示波器数据并替换真实波形

1. 将厂商 CSV 放入 `data/raw/oscilloscope/`，该目录不会提交到 Git。
2. 只修改 `configs/measured_data.yaml` 的列映射、时间单位、分隔符、跳过行数、触发阈值、触发不应期和同步偏移。
3. 适配器按触发上升沿切分样本，并记录来源文件。
4. 对齐误差超过容差时程序会明确失败，不会静默继续。
5. 提供具有相同 `run_id`/`recording_id` 的真实 Out1/Out2 后，无需修改核心特征或模型代码；元数据必须写 `data_source: measured`、`is_synthetic: false`。

## 指标与结果目录

AUPRC 是主要指标；同时报告 AUROC、F1、precision、recall、specificity、balanced accuracy、MCC、低 FPR recall、误报率、延迟和压缩指标。五个随机种子保存全部原始重复结果、均值/标准差、bootstrap 95% 区间和配对 Wilcoxon 检验。

每次运行在 `reports/runs/<timestamp>_<experiment>/` 保存配置、环境、Git commit、数据哈希、划分清单、特征清单、预测、延迟、压缩、能耗状态、统计检验、图和 `summary.md`。完整配置导出 PNG/SVG/PDF。

## Agent API

提供 `POST /infer/window`、`POST /infer/file`、`GET /health`、`GET /model-info` 和 `GET /metrics`。接口只把传感结果转换为结构化信息，不连接外部 LLM，也不包含 API Key。没有 checkpoint 时会明确标记 `synthetic_demo_heuristic_not_validated`。

## 当前限制

- surrogate 未用 NbO₂ 实测数据拟合，不能证明硬件优势。
- 动力学状态需要独立标注的实测波形，不能用电压区间代替标签。
- 没有真实关闭反馈数据时，不能声称完成 no-feedback 硬件消融。
- 没有实测供电数据时，硬件 Energy/event 为 `N/A`。
- RAPL/NVML 后端能耗是可选、平台相关模块。
- TCN/GRU 需要安装 `sequence` 可选依赖；默认使用 CPU 经典模型。

更多内容见 `docs/`：科学假设、架构、数据格式、硬件接入、实验协议、防泄漏、指标、复现和结果解释边界。

