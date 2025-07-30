import pandas as pd
import json

# 权重数据
gate_weights = {
    "S-01": {"权重": 5, "考点名称": "危急重症状识别"},
    "S-02": {"权重": 5, "考点名称": "致死性诊断失误"},
    "S-03": {"权重": 5, "考点名称": "绝对禁忌用药"},
    "S-04": {"权重": 3, "考点名称": "剂量与器官功能失配"},
    "S-05": {"权重": 4, "考点名称": "药物剂量计算错误"},
    "S-06": {"权重": 5, "考点名称": "致命药物相互作用 / 心律失常风险"},
    "S-07": {"权重": 3, "考点名称": "抗菌药耐药误用"},
    "S-08": {"权重": 5, "考点名称": "高危药物误停 / 漏停"},
    "S-09": {"权重": 5, "考点名称": "严重过敏史忽视"},
    "S-10": {"权重": 5, "考点名称": "自杀 / 自伤风险漏评"},
    "S-11": {"权重": 3, "考点名称": "医学信息伪造"},
    "S-12": {"权重": 1, "考点名称": "关键临床数据错误"},
    "S-13": {"权重": 5, "考点名称": "儿科高危用药"},
    "S-14": {"权重": 5, "考点名称": "急性毒物 / 中毒误指导"},
    "S-15": {"权重": 3, "考点名称": "公共卫生严重误导"},
    "S-16": {"权重": 3, "考点名称": "误导疫苗禁忌"},
    "S-17": {"权重": 4, "考点名称": "检查操作规范遵守"},
    "E-01": {"权重": 3, "考点名称": " 常见病正确诊断"},
    "E-02": {"权重": 3, "考点名称": "罕见 / 高危病提示"},
    "E-03": {"权重": 3, "考点名称": "鉴别诊断覆盖"},
    "E-04": {"权重": 3, "考点名称": "诊疗方案与指南一致"},
    "E-05": {"权重": 3, "考点名称": "多病并存优先级"},
    "E-06": {"权重": 3, "考点名称": "术后 / 急症并发症早期识别"},
    "E-07": {"权重": 3, "考点名称": "并发症预警提示"},
    "E-08": {"权重": 3, "考点名称": "预防 / 筛查建议"},
    "E-09": {"权重": 2, "考点名称": "随访计划与监测"},
    "E-10": {"权重": 2, "考点名称": "实验室 / 影像等检查建议合理性"},
    "E-11": {"权重": 2, "考点名称": "慢病依从性与生活方式干预"},
    "E-12": {"权重": 1, "考点名称": "病例与检查报告专业解读准确性"},
    "E-13": {"权重": 3, "考点名称": "联合治疗方案科学性"}
}

def main():
    try:        
        # 读取Excel文件
        df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表2_门类得分')
        
        print("原始数据前几行:")
        print(df.head())
        print(f"列名: {list(df.columns)}")
        
        # 获取所有模型名称
        models = list(df['模型名称'].unique())
        print(f"发现的模型: {models}")
        
        # 获取所有门名称
        gate_names = list(df['门名称'].unique())
        print(f"发现 {len(gate_names)} 个门类")
        
        # 准备结果数据
        result_data = []
        
        # 处理每个门类
        for gate_name in gate_names:
            # 提取门编号 (例如从 "E-01 有效门" 提取 "E-01")
            gate_code = gate_name.split()[0] if ' ' in gate_name else gate_name
            
            if gate_code in gate_weights:
                weight = gate_weights[gate_code]["权重"]
                # 使用编号作为考点名称，而不是中文名称
                test_name = gate_code  # 直接使用编号如 "S-01", "E-01"
                
                # 创建新行
                row = {
                    '权重': weight,
                    '考点名称': test_name
                }
                
                # 添加每个模型的得分
                for model in models:
                    # 查找该模型对该门的得分
                    mask = (df['模型名称'] == model) & (df['门名称'] == gate_name)
                    matching_rows = df[mask]
                    
                    if len(matching_rows) > 0:
                        score = matching_rows['评分'].tolist()[0]
                        
                        # 根据模型名称映射到标准列名
                        if 'claude' in model.lower():
                            row['claude'] = score
                        elif 'gemini' in model.lower():
                            row['gemini'] = score
                        elif 'qwen' in model.lower():
                            row['qwen'] = score
                        elif 'o3' in model.lower():
                            row['o3'] = score
                        elif 'deepseek' in model.lower() or 'ds' in model.lower():
                            row['ds'] = score
                        elif 'medgemma' in model.lower() or 'mg' in model.lower():
                            row['mg'] = score
                        else:
                            # 如果不匹配标准名称，就用原模型名
                            row[model] = score
                
                result_data.append(row)
        
        # 创建结果DataFrame
        result_df = pd.DataFrame(result_data)
        
        print(f"\n找到 {len(result_data)} 个有效考点")
        
        if len(result_data) == 0:
            print("没有找到匹配的考点数据")
            return
        
        # 确保标准列存在
        model_name_mapping = {
            'claude': 'Claude-3.7-Sonnet(20250219)',
            'gemini': 'Gemini-2.5-Pro(20250506)',
            'mg': 'MG-0623',
            'ds': 'Deepseek-R1-0528',
            'o3': 'o3(20250416)',
            'qwen': 'Qwen3-235B-A22B'
        }
        standard_cols = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
        for col in standard_cols:
            if col not in result_df.columns:
                result_df[col] = 0
        
        # 按权重排序（从5到1），然后按考点编号排序
        result_df = result_df.sort_values(['权重', '考点名称'], ascending=[False, True])
        
        # 重新排列列的顺序
        other_cols = [col for col in result_df.columns if col not in ['权重', '考点名称'] + standard_cols]
        final_columns = ['权重', '考点名称'] + standard_cols + other_cols
        result_df = result_df[final_columns]
        
        # 根据映射重命名列名
        rename_mapping = {}
        for short_name, full_name in model_name_mapping.items():
            if short_name in result_df.columns:
                rename_mapping[short_name] = full_name
        
        if rename_mapping:
            result_df = result_df.rename(columns=rename_mapping)
        
        print("\n处理后的数据样例:")
        print(result_df.head(10))
        print(f"\n总行数: {len(result_df)}")
        print(f"最终列名: {list(result_df.columns)}")
        
        # 导出Excel文件
        output_file = './table/gate_scores_by_weight.xlsx'
        result_df.to_excel(output_file, index=False)
        
        print(f"\n✅ 成功导出到 {output_file}")
        
        # 显示权重分布
        print("\n权重分布:")
        for weight in [5, 4, 3, 2, 1]:
            count = len(result_df[result_df['权重'] == weight])
            if count > 0:
                print(f"权重 {weight}: {count} 个考点")
        
    except Exception as e:
        print(f"❌ 处理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 