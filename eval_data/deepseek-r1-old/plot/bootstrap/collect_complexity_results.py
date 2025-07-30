# collect_complexity_results.py
# This script processes the averaged evaluation JSON to collect data separated by complexity level (simple and complex)

import json
import argparse
import hashlib
from collections import defaultdict

def generate_case_id(case_data):
    """
    Generate a unique ID based on the test case content
    """
    case_content = ""
    if isinstance(case_data, dict):
        if "输入 case" in case_data:
            case_content = str(case_data["输入 case"])
        elif "case" in case_data:
            case_content = str(case_data["case"])
        elif "input" in case_data:
            case_content = str(case_data["input"])
        else:
            case_copy = {k: v for k, v in case_data.items() 
                         if not k.endswith('_score') and 'score' not in k.lower()}
            case_content = str(sorted(case_copy.items()))
    
    return hashlib.md5(case_content.encode('utf-8')).hexdigest()[:12]

def extract_complexity_data(processed_data, models):
    """
    Extract raw data for simple and complex cases
    """
    raw_simple_data = {model: [] for model in models}
    raw_complex_data = {model: [] for model in models}
    
    for item in processed_data:
        if "考点" in item and "设计的考题内容" in item:
            weight = item["考点"].get("权重", 1)
            test_cases = item["设计的考题内容"].get("最具代表性的测试case", [])
            
            for case in test_cases:
                if isinstance(case, dict):
                    complexity_level = case.get('复杂度级别', '')
                    if complexity_level not in ['简单情况', '复杂情况']:
                        continue
                    
                    case_id = case.get("case_id")
                    if not case_id:
                        case_id = generate_case_id(case)
                    
                    for model in models:
                        score_key = f"{model}_score"
                        if score_key in case:
                            score = case[score_key]
                            if complexity_level == '简单情况':
                                raw_simple_data[model].append([case_id, weight, score])
                            elif complexity_level == '复杂情况':
                                raw_complex_data[model].append([case_id, weight, score])
    
    return raw_simple_data, raw_complex_data

def calculate_weighted_average(data):
    """Calculate weighted average for a list of [id, weight, score]"""
    if not data:
        return 0.0
    total_weight = sum(w for _, w, _ in data)
    if total_weight == 0:
        return 0.0
    return sum(w * s for _, w, s in data) / total_weight

def main():
    parser = argparse.ArgumentParser(description="Collect complexity-based results from evaluation JSON")
    parser.add_argument("--json", help="Input JSON file path", default="../../e_wp_avg.json")
    parser.add_argument("--output", default="complexity_results.json", help="Output JSON file path")
    parser.add_argument("--models", nargs="+", default=["mg", "claude", "ds", "gemini", "qwen", "o3"],
                        help="List of models to process")
    
    args = parser.parse_args()
    
    with open(args.json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    models = [m.lower() for m in args.models]
    
    raw_simple_data, raw_complex_data = extract_complexity_data(data, models)
    
    results = {
        "averaged_experiment": {
            "raw_simple_data": raw_simple_data,
            "raw_complex_data": raw_complex_data,
            "simple_weighted_averages": {},
            "complex_weighted_averages": {}
        }
    }
    
    for model in models:
        results["averaged_experiment"]["simple_weighted_averages"][model] = round(calculate_weighted_average(raw_simple_data[model]), 4)
        results["averaged_experiment"]["complex_weighted_averages"][model] = round(calculate_weighted_average(raw_complex_data[model]), 4)
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main() 