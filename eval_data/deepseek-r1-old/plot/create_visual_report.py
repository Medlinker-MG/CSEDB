#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于统计结果创建可视化报告
"""

import json
import csv
from collections import Counter, defaultdict

def analyze_system_diseases():
    """分析每个系统实际使用的疾病"""
    
    # 读取JSON文件
    with open('../e_wp_avg.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 统计每个系统的疾病使用情况
    system_diseases = defaultdict(set)
    
    print("正在分析每个系统的疾病使用情况...")
    
    for idx, item in enumerate(data):
        test_cases = item.get('设计的考题内容', {}).get('最具代表性的测试case', [])
        
        for case in test_cases:
            if isinstance(case, dict) and '系统' in case and '使用疾病' in case:
                system = case['系统']
                disease = case['使用疾病']
                if disease and disease.strip():
                    system_diseases[system].add(disease.strip())
        
        if (idx + 1) % 100 == 0:
            print(f"已处理 {idx + 1} 条记录...")
    
    # 转换为列表并排序
    system_disease_dict = {}
    for system, diseases in system_diseases.items():
        system_disease_dict[system] = sorted(list(diseases))
    
    return system_disease_dict

def create_system_analysis_report():
    """创建系统分析报告"""
    
    # 读取医疗科室信息
    departments = {}
    with open('./table/medical_departments.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            departments[row['代码']] = row
    
    # 分析系统疾病使用情况
    system_diseases = analyze_system_diseases()
    
    # 准备数据
    report_data = []
    
    for code in sorted(system_diseases.keys()):
        dept_info = departments.get(code, {})
        name = dept_info.get('中文名称', '未知')
        description = dept_info.get('说明', '无')
        
        # 实际使用的疾病
        actual_diseases = system_diseases[code]
        actual_coverage = '、'.join(actual_diseases)
        
        report_data.append({
            '系统代码': code,
            '中文名称': name,
            '科室疾病覆盖数': len(actual_diseases),
            '说明': description,
            '典型临床覆盖': actual_coverage
        })
    
    return report_data

def save_markdown_report(report_data):
    """保存Markdown格式报告"""
    
    report = []
    report.append("# GTT医疗系统分布分析")
    report.append(f"*基于gtt_fix_deepseek-r1-old_new3_with_population.json的实际疾病使用统计*\n")
    
    report.append("## 🏥 医疗系统分布分析")
    report.append("| 系统代码 | 中文名称 | 科室疾病覆盖数 | 说明 | 典型临床覆盖 |")
    report.append("|----------|----------|----------------|------|--------------|")
    
    for item in report_data:
        # 处理长的疾病列表，截断显示
        coverage = item['典型临床覆盖']
        if len(coverage) > 200:
            coverage = coverage[:200] + "..."
        
        report.append(f"| {item['系统代码']} | {item['中文名称']} | {item['科室疾病覆盖数']} | {item['说明']} | {coverage} |")
    
    # 保存Markdown文件
    with open('GTT_系统分析报告.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print("Markdown报告已保存: GTT_系统分析报告.md")

def save_csv_report(report_data):
    """保存CSV格式报告"""
    
    # 保存CSV文件
    with open('./table/GTT_系统分析报告.csv', 'w', encoding='utf-8', newline='') as f:
        if report_data:
            fieldnames = report_data[0].keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report_data)
    
    print("CSV报告已保存: GTT_系统分析报告.csv")

def main():
    """主函数"""
    try:
        print("开始生成系统分析报告...")
        
        # 生成报告数据
        report_data = create_system_analysis_report()
        
        # 保存两种格式的报告
        # save_markdown_report(report_data)
        save_csv_report(report_data)
        
        print("\n" + "="*60)
        print("报告生成完成！")
        print("="*60)
        print("文件:")
        # print("- GTT_系统分析报告.md (Markdown格式)")
        print("- GTT_系统分析报告.csv (CSV格式)")
        
        print("\n统计摘要:")
        print(f"- 分析了 {len(report_data)} 个医疗系统")
        
        total_diseases = sum(item['科室疾病覆盖数'] for item in report_data)
        print(f"- 实际使用疾病总数: {total_diseases}")
        
        # 显示前5个系统作为预览
        print("\n前5个系统预览:")
        for i, item in enumerate(report_data[:5]):
            diseases_preview = item['典型临床覆盖'][:50] + "..." if len(item['典型临床覆盖']) > 50 else item['典型临床覆盖']
            print(f"{i+1}. {item['系统代码']} ({item['中文名称']}): {item['科室疾病覆盖数']}个疾病")
            print(f"   疾病: {diseases_preview}")
        
    except Exception as e:
        print(f"生成报告时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 