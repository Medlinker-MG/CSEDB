#!/usr/bin/env python3
import json
import glob
import os
import pandas as pd
import numpy as np
from collections import defaultdict

def main():
    # 获取当前目录下所有的 JSON 文件
    json_files = glob.glob("*.json")
    json_files = [f for f in json_files if f.startswith('e') and f.endswith('.json')]
    
    print(f"找到 {len(json_files)} 个 JSON 文件: {json_files}")
    
    # 存储每个输入案例的模型评分
    # case_scores[case_text][model] = [score1, score2, ...]
    case_scores = defaultdict(lambda: defaultdict(list))
    
    # 定义可能的模型名称
    model_names = ["mg", "ds", "o3", "gemini", "qwen", "claude"]
    
    # 模型名称映射
    model_name_mapping = {
        'claude': 'Claude-3.7-Sonnet(20250219)',
        'gemini': 'Gemini-2.5-Pro(20250506)',
        'mg': 'MG-0623',
        'ds': 'Deepseek-R1-0528',
        'o3': 'o3(20250416)',
        'qwen': 'Qwen3-235B-A22B'
    }
    
    # 存储所有模型的所有分数用于统计
    all_model_scores = defaultdict(list)
    
    # 读取每个JSON文件
    for json_file in json_files:
        print(f"处理文件: {json_file}")
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 遍历每个考点
            for item in data:
                if isinstance(item, dict) and "设计的考题内容" in item:
                    test_cases = item["设计的考题内容"].get("最具代表性的测试case", [])
                    
                    for test_case in test_cases:
                        if isinstance(test_case, dict) and "输入 case" in test_case:
                            case_text = test_case["输入 case"]
                            
                            # 提取每个模型的评分
                            for model in model_names:
                                score_key = f"{model}_score"
                                if score_key in test_case:
                                    score = test_case[score_key]
                                    case_scores[case_text][model].append(score)
                                    all_model_scores[model].append(score)
        
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
    
    # 生成输出数据
    output_data = []
    
    for case_text, model_scores in case_scores.items():
        case_data = {}
        for model in model_names:
            if model in model_scores:
                # 从小到大排序
                # sorted_scores = sorted(model_scores[model])
                sorted_scores = model_scores[model]
                case_data[model] = sorted_scores
        
        if case_data:  # 只有当存在评分数据时才添加
            output_data.append({case_text: case_data})
    
    # 写入 JSONL 文件
    with open('worst_at_k.jsonl', 'w', encoding='utf-8') as f:
        for item in output_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"生成了 worst_at_k.jsonl 文件，包含 {len(output_data)} 个案例")
    
    # 计算统计信息并生成Excel表格
    stats_data = []
    for model in model_names:
        if model in all_model_scores and all_model_scores[model]:
            scores = np.array(all_model_scores[model])
            mapped_name = model_name_mapping.get(model, model)
            
            stats = {
                'Model': mapped_name,
                'mean': np.mean(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'std': np.std(scores)
            }
            stats_data.append(stats)
    
    # 创建DataFrame并保存为Excel
    if stats_data:
        df = pd.DataFrame(stats_data)
        # 按mean降序排列
        df = df.sort_values('mean', ascending=False)
        
        excel_filename = 'model_statistics.xlsx'
        df.to_excel(excel_filename, index=False)
        print(f"\n生成了 {excel_filename} 文件，包含模型统计信息")
        
        # 打印统计表格
        print("\n模型统计信息:")
        print(df.to_string(index=False, float_format='%.4f'))
    
    # 显示一些统计信息
    print("\n案例样本:")
    for i, item in enumerate(output_data[:3]):  # 显示前3个案例的统计
        case_text = list(item.keys())[0]
        model_data = item[case_text]
        print(f"\n案例 {i+1}: {case_text[:50]}...")
        for model, scores in model_data.items():
            print(f"  {model}: {scores}")

if __name__ == "__main__":
    main() 