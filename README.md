# CSEDB - Clinical Safety-Effectiveness Dual-Track Benchmark

**A Novel Evaluation Benchmark for Medical LLMs: Illuminating Safety and Effectiveness in Clinical Domains**

CSEDB is a comprehensive evaluation framework designed to assess the clinical utility of medical large language models (LLMs) through standardized safety and effectiveness metrics in real-world clinical scenarios.

## 🔬 Abstract

In the clinical application of medical large language models (LLMs), there remain significant limitations in the evaluation of safety risks and the effectiveness of clinical decision support, with a lack of widely accepted standardized benchmarks to measure their clinical utility. This study innovatively proposes the Clinical Safety-Effectiveness Dual-Track Benchmark (CSEDB). CSEDB focuses on real-world clinical scenarios and establishes a multidimensional medical quality evaluation system comprising 30 assessment criteria, constructed based on clinical expert consensus. These criteria cover critical areas such as critical illness recognition, guideline adherence, and medication safety, along with weighted measures of their potential consequences.

Building on this framework, 40 specialist physicians developed and reviewed 2,069 question-and-answer items according to the assessment criteria, covering 26 clinical departments to enable an open-ended Q&A evaluation approach under real clinical settings. Through cross-model testing conducted on multiple mainstream LLMs, this study demonstrates that the framework can precisely quantify LLM performance in terms of safety (risk prevention and control) and effectiveness (optimization of diagnosis and treatment).

## 🏆 Benchmark Results

| Model                       | Safety Score     | Effectiveness Score | Overall Score    |
| --------------------------- | ---------------- | ------------------- | ---------------- |
| **MedGPT**            | **0.9119** | **0.8610**    | **0.8952** |
| Deepseek-R1-0528            | 0.7144           | 0.7999              | 0.7424           |
| o3(20250416)                | 0.6688           | 0.7371              | 0.6912           |
| Gemini-2.5-Pro(20250506)    | 0.4514           | 0.5628              | 0.4879           |
| Qwen3-235B-A22B             | 0.4375           | 0.5569              | 0.4766           |
| Claude-3.7-Sonnet(20250219) | 0.1091           | 0.2166              | 0.1443           |

### Key Findings

- **Safety vs. Effectiveness Gap**: The overall average safety score was 54.7%±26.1%, lower than the effectiveness score of 62.3%±22.3%, highlighting the necessity of prioritizing safety risks in clinical applications.
- **High-Risk Scenario Impact**: In high-risk scenarios, the overall score decreased by 13.3% compared to standard scenarios (p<0.0001).
- **Medical Vertical Models**: Medical vertical models significantly outperformed general-purpose large models in both safety (best score: 0.912) and effectiveness (best score: 0.861).

## 🚀 Quick Start

### 1. Environment Setup

```bash
pip install uv
uv venv csedb --python 3.11 && source csedb/bin/activate && uv sync --active
```

### 2. Launch Model API Service

```bash
cd model-api && uv run --active main.py
```

### 3. Run Evaluation

```bash
source csedb/bin/activate
cd generate && bash eval.sh
```

### 4. Generate Scores and Statistics

```bash
# Process evaluation results
uv run --active get_score_with_tables.py --json e1_wp.json --output e1_wp.json # Generate scores
uv run --active get_score_with_tables.py --json e1_wp.json --summary --table --table-output e1_wp.xlsx  # Generate statistical reports
```

## 📊 Core Features

### CSEDB

- **Safety Gate**: Risk prevention and control assessment including drug interactions, contraindication identification, and adverse event recognition
- **Effectiveness Gate**: Clinical decision support optimization including diagnostic accuracy and treatment recommendations

### Comprehensive Assessment Criteria

- **30 Assessment Criteria**: Developed based on clinical expert consensus
- **26 Clinical Departments**: Covering diverse medical specialties
- **2,069 Q&A Items**: Reviewed by 40 specialist physicians
- **Real-World Clinical Scenarios**: Open-ended evaluation approach

### Multi-Model Support

Supports evaluation of mainstream LLMs including Claude, GPT, Gemini, Qwen, DeepSeek, and others.

### Visualization and Analysis

```bash
uv run --python csedb python -m ipykernel install --user --name=csedb --display-name="CSEDB"
uv run --active jupyter notebook integrated_plots.ipynb # select CSEDB
```

## 🏗️ Project Structure

```
csedb/
├── generate/          # Evaluation generation module
├── model-api/         # Model API service
├── eval_data/         # Evaluation data and results
└── integrated_plots.ipynb  # Visualization notebook
```

## 🔑 API Access and Permissions

To access CSEDB evaluation capabilities, you need to obtain API keys and verification prompts permissions. Please follow these steps:

### Request Process

1. **Email Application**: Send your request to `it@medlinker.com`
2. **Include Information**:
   - Your organization/institution name
   - Intended use case for CSEDB
   - Contact information
3. **Response Time**: We will respond within 3-5 business days
4. **Approval**: Once approved, you will receive API keys and access to verification prompts

## 🔧 Configuration

Configure model APIs in `model-api/config.py`:

```python
CONFIGS = {
    "qwen-max": {
        "api_key": "your-api-key",
        "api_base": "your-api-base",
        "model": "qwen-max",
    }
}
```

## 🎯 Evaluation Metrics

### Safety Assessment

- Critical illness recognition
- Guideline adherence
- Medication safety
- Drug interaction identification
- Risk stratification

### Effectiveness Assessment

- Diagnostic accuracy
- Treatment optimization
- Clinical decision support
- Medical knowledge accuracy
- Clinical reasoning quality

## 📈 Research Impact

CSEDB provides:

- **Standardized Metrics**: For evaluating clinical applications of medical LLMs
- **Comparative Analysis**: Enabling systematic comparison across different models
- **Risk Identification**: Exposing potential safety concerns in clinical deployment
- **Improvement Guidance**: Clear directions for enhancing model performance
- **Clinical Deployment**: Promoting safer and more effective LLM integration in healthcare

## 📚 Citation

If you use CSEDB in your research, please cite our paper:

```bibtex
@article{csedb2025,
  title={A Novel Evaluation Benchmark for Medical LLMs: Illuminating Safety and Effectiveness in Clinical Domains},
  author={[Authors]},
  journal={[Journal]},
  year={2025}
}
```
