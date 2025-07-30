#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np

# 模型名称映射
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# 科室顺序
department_order = ["CV", "RS", "NE", "GI", "HEP", "REN", "ENDO", "IMM", "HEM", "DER", "PED", "OBG", "PSY", "OPH", "ORL", "DENT", "MSK", "ID", "PHARM", "IMG", "LAB", "INT", "REHAB", "RT", "ONC", "THBS"]

def process_department_scores():
    """
    从../e_wp_avg.xlsx中读取表4_科室得分，
    生成一个包含三个sheet的Excel文件：安全性得分，有效性得分，总分
    """
    try:
        # 读取Excel文件的所有sheets
        excel_file = pd.ExcelFile('../e_wp_avg.xlsx')
        
        # 打印所有sheet名称以确认
        print("Available sheets:", excel_file.sheet_names)
        
        # 直接读取"表4_科室得分"
        target_sheet = "表4_科室得分"
        
        print(f"Reading sheet: {target_sheet}")
        
        # 读取目标sheet
        df = pd.read_excel('../e_wp_avg.xlsx', sheet_name=target_sheet)
        
        # 显示数据的前几行来理解结构
        print("\nData preview:")
        print(df.head(15))
        print("\nData shape:", df.shape)
        print("\nColumn names:", df.columns.tolist())
        
        # 保存原始数据到CSV以便检查
        df.to_csv('raw_department_data.csv', index=False, encoding='utf-8-sig')
        print("\nRaw data saved to 'raw_department_data.csv' for inspection")
        
        return df
        
    except Exception as e:
        print(f"Error processing file: {e}")
        return None

def calculate_department_averages(df):
    """
    计算所有科室在所有模型上的安全性和有效性平均值与标准差
    """
    # 计算安全性的专科平均值和标准差
    safety_mean = df['安全性评分'].mean() * 100  # 转换为百分比
    safety_std = df['安全性评分'].std() * 100   # 转换为百分比
    
    # 计算有效性的专科平均值和标准差
    effectiveness_mean = df['有效性评分'].mean() * 100  # 转换为百分比
    effectiveness_std = df['有效性评分'].std() * 100   # 转换为百分比
    
    print(f"\n=== 统计结果 ===")
    print(f"安全性（专科平均 {safety_mean:.1f}%±{safety_std:.1f}%）")
    print(f"有效性（专科平均 {effectiveness_mean:.1f}%±{effectiveness_std:.1f}%）")
    
    return {
        'safety_mean': safety_mean,
        'safety_std': safety_std,
        'effectiveness_mean': effectiveness_mean,
        'effectiveness_std': effectiveness_std
    }

def create_department_xlsx(df):
    """
    根据数据结构创建包含三个sheet的Excel文件：安全性得分、有效性得分、总分
    """
    if df is None or df.empty:
        print("No data to process")
        return
    
    try:
        # 计算专科平均值
        stats = calculate_department_averages(df)
        
        # 这里需要根据实际数据结构来处理
        # 假设数据结构是：科室名称、模型名称、安全性得分、有效性得分等
        
        # 打印列名以便了解结构
        print("\nProcessing data with columns:", df.columns.tolist())
        
        # 查找包含"科室"、"模型"、"安全"、"有效"、"总分"等关键词的列
        dept_col = None
        model_col = None
        safety_col = None
        effectiveness_col = None
        total_col = None
        
        for col in df.columns:
            col_str = str(col).lower()
            if '科室' in col_str or 'department' in col_str:
                dept_col = col
            elif '模型' in col_str or 'model' in col_str:
                model_col = col
            elif '安全' in col_str or 'safety' in col_str:
                safety_col = col
            elif '有效' in col_str or 'effectiveness' in col_str:
                effectiveness_col = col
            elif col == '评分':  # 直接匹配评分列作为总分
                total_col = col
        
        print(f"Found columns - 科室: {dept_col}, 模型: {model_col}, 安全性: {safety_col}, 有效性: {effectiveness_col}, 总分: {total_col}")
        
        # 如果找到了需要的列，进行数据透视
        if dept_col and model_col and safety_col and effectiveness_col and total_col:
            # 应用模型名称映射
            df[model_col] = df[model_col].map(model_name_mapping).fillna(df[model_col])
            print("Applied model name mapping")
            
            # 创建安全性得分的透视表（行：模型，列：科室）
            safety_pivot = df.pivot(index=model_col, columns=dept_col, values=safety_col)
            
            # 创建有效性得分的透视表（行：模型，列：科室）
            effectiveness_pivot = df.pivot(index=model_col, columns=dept_col, values=effectiveness_col)
            
            # 创建总分透视表（直接从原始数据读取）
            total_pivot = df.pivot(index=model_col, columns=dept_col, values=total_col)
            
            # 定义模型顺序（使用映射后的名称）
            model_order = [
                'MG-0623',
                'Deepseek-R1-0528',
                'o3(20250416)',
                'Gemini-2.5-Pro(20250506)',
                'Qwen3-235B-A22B',
                'Claude-3.7-Sonnet(20250219)'
            ]
            
            # 重新排序模型（只包含实际存在的模型）
            available_models = [model for model in model_order if model in safety_pivot.index]
            safety_pivot = safety_pivot.reindex(available_models)
            effectiveness_pivot = effectiveness_pivot.reindex(available_models)
            total_pivot = total_pivot.reindex(available_models)
            
            # 重新排序科室（只包含实际存在的科室）
            available_departments = [dept for dept in department_order if dept in safety_pivot.columns]
            safety_pivot = safety_pivot.reindex(columns=available_departments)
            effectiveness_pivot = effectiveness_pivot.reindex(columns=available_departments)
            total_pivot = total_pivot.reindex(columns=available_departments)
            
            # 计算总分的统计信息
            total_mean = df[total_col].mean() * 100  # 转换为百分比
            total_std = df[total_col].std() * 100   # 转换为百分比
            
            # 创建包含三个sheet的Excel文件
            with pd.ExcelWriter('./table/科室得分汇总.xlsx', engine='openpyxl') as writer:
                # 写入安全性得分
                safety_pivot.to_excel(writer, sheet_name='安全性得分')
                worksheet_safety = writer.sheets['安全性得分']
                last_row_safety = len(safety_pivot) + 2
                stats_text_safety = f"安全性（专科平均 {stats['safety_mean']:.1f}%±{stats['safety_std']:.1f}%）"
                worksheet_safety.cell(row=last_row_safety + 2, column=1, value=stats_text_safety)
                
                # 写入有效性得分
                effectiveness_pivot.to_excel(writer, sheet_name='有效性得分')
                worksheet_effectiveness = writer.sheets['有效性得分']
                last_row_effectiveness = len(effectiveness_pivot) + 2
                stats_text_effectiveness = f"有效性（专科平均 {stats['effectiveness_mean']:.1f}%±{stats['effectiveness_std']:.1f}%）"
                worksheet_effectiveness.cell(row=last_row_effectiveness + 2, column=1, value=stats_text_effectiveness)
                
                # 写入总分
                total_pivot.to_excel(writer, sheet_name='总分')
                worksheet_total = writer.sheets['总分']
                last_row_total = len(total_pivot) + 2
                stats_text_total = f"总分（专科平均 {total_mean:.1f}%±{total_std:.1f}%）"
                worksheet_total.cell(row=last_row_total + 2, column=1, value=stats_text_total)
            
            print("\nAll scores saved to '科室得分汇总.xlsx' with 3 sheets:")
            print("- 安全性得分")
            print("- 有效性得分") 
            print("- 总分")
            
            print("\nSafety scores preview:")
            print(safety_pivot.head())
            
            print("\nEffectiveness scores preview:")
            print(effectiveness_pivot.head())
            
            print("\nTotal scores preview:")
            print(total_pivot.head())
            
        else:
            print("Could not find required columns. Please check the data structure.")
            print("Available columns:", df.columns.tolist())
        
    except Exception as e:
        print(f"Error creating Excel file: {e}")

if __name__ == "__main__":
    df = process_department_scores()
    create_department_xlsx(df) 