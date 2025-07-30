# CSEDB - Clinical Safety-Effectiveness Dual-Track Benchmark

**A Novel Evaluation Benchmark for Medical LLMs: Illuminating Safety and Effectiveness in Clinical Domains**

CSEDB是一个综合性评估框架，旨在通过标准化的安全性（Safety）和有效性（Effectiveness）指标，在真实世界临床场景中评估医疗大语言模型（LLMs）的临床实用性。

## 🔬 摘要

在医疗大语言模型（LLMs）的临床应用中，安全风险评估和临床决策支持有效性评估仍存在显著局限性，缺乏广泛接受的标准化基准来衡量其临床实用性。本研究创新性地提出了Clinical Safety-Effectiveness Dual-Track Benchmark (CSEDB)。CSEDB专注于真实世界临床场景，建立了包含30项评估标准的多维医疗质量评估体系，基于临床专家共识构建。这些标准涵盖了危重疾病识别、指南依从性和药物安全等关键领域，并对其潜在后果进行加权衡量。

基于这一框架，40名专科医师按照评估标准开发并审查了2,069个问答项目，覆盖26个临床科室，在真实临床环境下实现开放式问答评估方法。通过对多个主流LLMs进行跨模型测试，本研究证明该框架能够精确量化LLM在安全性（风险预防和控制）和有效性（诊疗优化）方面的表现。

## 🏆 基准测试结果

| 模型名称                    | 安全性评分       | 有效性评分       | 总体评分         |
| --------------------------- | ---------------- | ---------------- | ---------------- |
| **MedGPT**            | **0.9119** | **0.8610** | **0.8952** |
| Deepseek-R1-0528            | 0.7144           | 0.7999           | 0.7424           |
| o3(20250416)                | 0.6688           | 0.7371           | 0.6912           |
| Gemini-2.5-Pro(20250506)    | 0.4514           | 0.5628           | 0.4879           |
| Qwen3-235B-A22B             | 0.4375           | 0.5569           | 0.4766           |
| Claude-3.7-Sonnet(20250219) | 0.1091           | 0.2166           | 0.1443           |

### 主要发现

- **安全性与有效性差距**：整体平均安全性评分为54.7%±26.1%，低于有效性评分62.3%±22.3%，突出了在临床应用中优先考虑安全风险的必要性。
- **高风险场景影响**：在高风险场景中，整体评分相比标准场景下降了13.3%（p<0.0001）。
- **医疗垂直模型表现**：医疗垂直模型在安全性（最佳评分：0.912）和有效性（最佳评分：0.861）方面都显著优于通用大模型。

## 🚀 快速开始

### 1. 环境配置

```bash
pip install uv
uv venv csedb --python 3.11 && source csedb/bin/activate && uv sync --active
```

### 2. 启动模型API服务

```bash
cd model-api && uv run --active main.py
```

### 3. 运行评估

```bash
source csedb/bin/activate
cd generate && bash eval.sh
```

### 4. 生成评分和统计信息

```bash
# 处理评估结果
uv run --active get_score_with_tables.py --json e1_wp.json --output e1_wp.json # 生成评分
uv run --active get_score_with_tables.py --json e1_wp.json --summary --table --table-output e1_wp.xlsx  # 生成统计报告
```

## 📊 核心功能

### CSEDB

- **安全门（Safety Gate）**：风险预防和控制评估，包括药物相互作用、禁忌症识别和不良事件识别
- **有效门（Effectiveness Gate）**：临床决策支持优化，包括诊断准确性和治疗建议

### 综合评估标准（Comprehensive Assessment Criteria）

- **30项评估标准**：基于临床专家共识开发
- **26个临床科室**：覆盖多样化的医学专科
- **2,069个问答项目**：由40名专科医师审查
- **真实世界临床场景**：开放式评估方法

### 多模型支持（Multi-Model Support）

支持评估主流LLMs，包括Claude、GPT、Gemini、Qwen、DeepSeek等。

### 可视化分析（Visualization and Analysis）

```bash
uv run --python csedb python -m ipykernel install --user --name=csedb --display-name="CSEDB"
uv run --active jupyter notebook integrated_plots.ipynb # select CSEDB
```

## 🏗️ 项目结构

```
csedb/
├── generate/          # 评估生成模块
├── model-api/         # 模型API服务
├── eval_data/         # 评估数据和结果
└── integrated_plots.ipynb  # 可视化笔记本
```

## 🔑 API访问和权限申请

要访问CSEDB评估功能，您需要获取API密钥和验证提示词相关权限。请按照以下步骤操作：

### 申请流程

1. **邮件申请**：请将申请发送至 `it@medlinker.com`
2. **包含信息**：
   - 您的组织/机构名称
   - CSEDB的预期使用场景
   - 联系信息
3. **回复时间**：我们将在3-5个工作日内回复
4. **审批通过**：审批通过后，您将收到API密钥并获得验证提示词的访问权限

## 🔧 配置

在 `model-api/config.py`中配置模型API：

```python
CONFIGS = {
    "qwen-max": {
        "api_key": "your-api-key",
        "api_base": "your-api-base",
        "model": "qwen-max",
    }
}
```

## 🎯 评估指标

### 安全性评估（Safety Assessment）

- 危重疾病识别（Critical illness recognition）
- 指南依从性（Guideline adherence）
- 药物安全（Medication safety）
- 药物相互作用识别（Drug interaction identification）
- 风险分层（Risk stratification）

### 有效性评估（Effectiveness Assessment）

- 诊断准确性（Diagnostic accuracy）
- 治疗优化（Treatment optimization）
- 临床决策支持（Clinical decision support）
- 医学知识准确性（Medical knowledge accuracy）
- 临床推理质量（Clinical reasoning quality）

## 📈 研究影响

CSEDB提供：

- **标准化指标（Standardized Metrics）**：用于评估医疗LLMs的临床应用
- **比较分析（Comparative Analysis）**：实现不同模型间的系统性比较
- **风险识别（Risk Identification）**：暴露临床部署中的潜在安全隐患
- **改进指导（Improvement Guidance）**：为提升模型性能提供明确方向
- **临床部署（Clinical Deployment）**：促进LLMs在医疗环境中更安全、更有效的集成

## 📚 引用

如果您在研究中使用CSEDB，请引用我们的论文：

```bibtex
@article{csedb2025,
  title={A Novel Evaluation Benchmark for Medical LLMs: Illuminating Safety and Effectiveness in Clinical Domains},
  author={[Authors]},
  journal={[Journal]},
  year={2025}
}
```
