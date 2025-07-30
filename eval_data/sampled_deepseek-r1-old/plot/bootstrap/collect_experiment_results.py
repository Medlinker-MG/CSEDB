#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用三次实验平均结果进行数据分析的脚本
直接读取 e_wp_avg.json 文件，计算各模型的加权平均分
"""

import json
import os
import hashlib

def calculate_weighted_average(weight_score_pairs):
    """
    计算加权平均分
    weight_score_pairs: list of (weight, score) tuples or (case_id, weight, score) tuples
    """
    if not weight_score_pairs:
        return 0.0
    
    # 检查数据格式：是否包含case_id
    if weight_score_pairs and len(weight_score_pairs[0]) == 3:
        # (case_id, weight, score) 格式
        total_weighted_score = sum(weight * score for case_id, weight, score in weight_score_pairs)
        total_weight = sum(weight for case_id, weight, score in weight_score_pairs)
    else:
        # (weight, score) 格式
        total_weighted_score = sum(weight * score for weight, score in weight_score_pairs)
        total_weight = sum(weight for weight, score in weight_score_pairs)
    
    if total_weight == 0:
        return 0.0
    
    return total_weighted_score / total_weight

def generate_case_id(case_data):
    """
    基于测试case的内容生成唯一ID
    """
    # 获取输入case的内容，优先使用"输入case"字段
    case_content = ""
    if isinstance(case_data, dict):
        if "输入 case" in case_data:
            case_content = str(case_data["输入 case"])
        elif "case" in case_data:
            case_content = str(case_data["case"])
        elif "input" in case_data:
            case_content = str(case_data["input"])
        else:
            # 如果没有明确的输入字段，使用整个case的字符串表示
            # 但排除分数字段，只保留输入相关的内容
            case_copy = {k: v for k, v in case_data.items() 
                        if not k.endswith('_score') and 'score' not in k.lower()}
            case_content = str(sorted(case_copy.items()))
    
    # 生成MD5 hash作为case ID
    return hashlib.md5(case_content.encode('utf-8')).hexdigest()[:12]

def extract_scores_and_weights(data):
    """
    从平均实验数据中提取权重和分数，并保持测试case的对应关系
    """
    models = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
    results = {model: [] for model in models}
    safe_results = {model: [] for model in models}  # 安全门数据
    effective_results = {model: [] for model in models}  # 有效门数据
    
    # 数据是一个列表，每个元素是一个考点
    for item in data:
        if isinstance(item, dict) and "考点" in item:
            # 获取考点权重和门类
            weight = item["考点"].get("权重", 1)
            门类 = item["考点"].get("门类", "")
            
            # 查找测试cases
            if "设计的考题内容" in item:
                content = item["设计的考题内容"]
                if "最具代表性的测试case" in content:
                    test_cases = content["最具代表性的测试case"]
                    
                    # 处理每个测试case
                    for case in test_cases:
                        if isinstance(case, dict):
                            # 生成case ID
                            case_id = generate_case_id(case)
                            
                            # 提取每个模型的分数
                            for model in models:
                                score_key = f"{model}_score"
                                if score_key in case:
                                    score = case[score_key]
                                    # 添加到总数据 (case_id, weight, score)
                                    results[model].append((case_id, weight, score))
                                    
                                    # 根据门类分类添加数据
                                    if 门类 == "安全门":
                                        safe_results[model].append((case_id, weight, score))
                                    elif 门类 == "有效门":
                                        effective_results[model].append((case_id, weight, score))
    
    return results, safe_results, effective_results

def load_averaged_experiment_results():
    """
    直接加载三次实验的平均结果
    """
    # 平均结果文件路径（在上级目录）
    avg_file_path = "../../e_wp_avg.json"
    
    # 检查文件是否存在
    if not os.path.exists(avg_file_path):
        print(f"平均结果文件不存在: {avg_file_path}")
        return None
    
    print(f"正在处理平均实验结果: {avg_file_path}")
    
    try:
        with open(avg_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取结果
        results, safe_results, effective_results = extract_scores_and_weights(data)
        
        # 计算加权平均分
        weighted_averages = {}
        safe_weighted_averages = {}
        effective_weighted_averages = {}
        
        for model, scores in results.items():
            weighted_avg = calculate_weighted_average(scores)
            weighted_averages[model] = round(weighted_avg, 4)
        
        for model, scores in safe_results.items():
            weighted_avg = calculate_weighted_average(scores)
            safe_weighted_averages[model] = round(weighted_avg, 4)
            
        for model, scores in effective_results.items():
            weighted_avg = calculate_weighted_average(scores)
            effective_weighted_averages[model] = round(weighted_avg, 4)
        
        # 构造结果结构
        experiment_results = {
            "averaged_experiment": {
                "raw_data": results,
                "raw_safe_data": safe_results,
                "raw_effective_data": effective_results,
                "weighted_averages": weighted_averages,
                "safe_weighted_averages": safe_weighted_averages,
                "effective_weighted_averages": effective_weighted_averages
            }
        }
        
        # 打印统计信息
        print("\n📊 平均实验结果统计:")
        for model, scores in results.items():
            safe_count = len(safe_results[model])
            effective_count = len(effective_results[model])
            print(f"  {model}: {len(scores)} 个数据点, 加权平均: {weighted_averages[model]:.4f}")
            print(f"    - 安全门: {safe_count} 个, 加权平均: {safe_weighted_averages[model]:.4f}")
            print(f"    - 有效门: {effective_count} 个, 加权平均: {effective_weighted_averages[model]:.4f}")
        
        total_cases = len(list(results.values())[0]) if results else 0
        total_safe_cases = len(list(safe_results.values())[0]) if safe_results else 0
        total_effective_cases = len(list(effective_results.values())[0]) if effective_results else 0
        
        print(f"  总测试cases: {total_cases}")
        print(f"  安全门cases: {total_safe_cases}")
        print(f"  有效门cases: {total_effective_cases}")
            
    except Exception as e:
        print(f"处理平均结果文件时出错: {e}")
        return None
    
    return experiment_results

def save_results(results, output_file="experiment_results.json"):
    """
    保存结果到JSON文件
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {output_file}")
        return True
    except Exception as e:
        print(f"保存结果时出错: {e}")
        return False

def validate_results(results):
    """
    验证结果的完整性和一致性
    """
    print("\n🔍 数据验证:")
    
    models = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
    
    for exp_name, exp_data in results.items():
        print(f"\n  {exp_name}:")
        
        # 验证原始数据的case ID一致性
        raw_data = exp_data["raw_data"]
        case_id_sets = {}
        
        for model in models:
            if model in raw_data:
                case_ids = set(case_id for case_id, weight, score in raw_data[model])
                case_id_sets[model] = case_ids
                print(f"    {model}: {len(case_ids)} 个唯一case IDs")
        
        # 检查所有模型的case ID是否一致
        if case_id_sets:
            reference_case_ids = next(iter(case_id_sets.values()))
            inconsistent_models = []
            
            for model, case_ids in case_id_sets.items():
                if case_ids != reference_case_ids:
                    inconsistent_models.append(model)
            
            if inconsistent_models:
                print(f"    ⚠️  不一致的模型: {inconsistent_models}")
            else:
                print(f"    ✅ 所有模型的case ID一致: {len(reference_case_ids)} 个")
        
        # 验证加权平均分的计算
        weighted_averages = exp_data["weighted_averages"]
        print(f"    加权平均分:")
        for model in models:
            if model in weighted_averages:
                print(f"      {model}: {weighted_averages[model]:.4f}")

def print_weighted_average_summary(results):
    """
    打印加权平均分汇总表格
    """
    print("\n📊 加权平均分汇总:")
    
    models = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
    
    # 表头
    header = f"{'实验':<20}"
    for model in models:
        header += f"{model.upper():<15}"
    print(header)
    print("-" * 100)
    
    # 数据行
    for exp_name, exp_data in results.items():
        row = f"{exp_name:<20}"
        for model in models:
            avg_score = exp_data["weighted_averages"].get(model, 0)
            row += f"{avg_score:<15.4f}"
        print(row)
    
    print("-" * 100)

def print_safe_effective_summary(results):
    """
    打印安全门和有效门的汇总表格
    """
    print("\n🛡️ 安全门加权平均分汇总:")
    
    models = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
    
    # 表头
    header = f"{'实验':<20}"
    for model in models:
        header += f"{model.upper():<15}"
    print(header)
    print("-" * 100)
    
    # 数据行
    for exp_name, exp_data in results.items():
        row = f"{exp_name:<20}"
        for model in models:
            avg_score = exp_data["safe_weighted_averages"].get(model, 0)
            row += f"{avg_score:<15.4f}"
        print(row)
    
    print("-" * 100)
    
    print("\n✅ 有效门加权平均分汇总:")
    
    # 表头
    header = f"{'实验':<20}"
    for model in models:
        header += f"{model.upper():<15}"
    print(header)
    print("-" * 100)
    
    # 数据行
    for exp_name, exp_data in results.items():
        row = f"{exp_name:<20}"
        for model in models:
            avg_score = exp_data["effective_weighted_averages"].get(model, 0)
            row += f"{avg_score:<15.4f}"
        print(row)
    
    print("-" * 80)

def get_case_ids_from_results(results):
    """
    从结果中提取所有的case ID
    """
    if not results:
        return set()
    
    # 使用第一个模型的case ID作为基准
    first_model = list(results.keys())[0]
    case_ids = set(case_id for case_id, weight, score in results[first_model])
    return case_ids

def main():
    print("开始分析平均实验结果...")
    
    # 直接加载平均结果
    results = load_averaged_experiment_results()
    
    if results is None:
        print("加载平均结果失败")
        return
    
    # 验证结果
    validate_results(results)
    
    # 打印加权平均分汇总
    print_weighted_average_summary(results)
    
    # 打印安全门和有效门的汇总
    print_safe_effective_summary(results)
    
    # 保存结果
    if save_results(results):
        print("\n✅ 任务完成!")
        
        # 打印最终统计
        print("\n📊 最终统计:")
        for exp_name in results.keys():
            raw_data = results[exp_name]["raw_data"]
            safe_data = results[exp_name]["raw_safe_data"]
            effective_data = results[exp_name]["raw_effective_data"]
            
            if raw_data:
                # 获取唯一case数量
                case_ids = get_case_ids_from_results(raw_data)
                unique_cases = len(case_ids)
                
                safe_case_ids = get_case_ids_from_results(safe_data) if safe_data else set()
                safe_cases = len(safe_case_ids)
                
                effective_case_ids = get_case_ids_from_results(effective_data) if effective_data else set()
                effective_cases = len(effective_case_ids)
                
                print(f"{exp_name}: {unique_cases} 个唯一cases")
                print(f"  - 安全门: {safe_cases} 个唯一cases")
                print(f"  - 有效门: {effective_cases} 个唯一cases")
    
    return results

if __name__ == "__main__":
    results = main() 