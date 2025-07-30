import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

# 设置 seaborn 样式
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.0)
plt.rcParams['font.family'] = ['Arial', 'sans-serif']
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#fafafa'

plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['pdf.fonttype'] = 42

# 读取数据
df = pd.read_excel('../e_wp_avg.xlsx', sheet_name='表8_科室权重得分')
df['评分'] = pd.to_numeric(df['评分'])

# 权重、模型、科室顺序映射
weight_mapping = {
    '权重1': 'Weight 1 (Lowest)',
    '权重2': 'Weight 2 (Low)', 
    '权重3': 'Weight 3 (Medium)',
    '权重4': 'Weight 4 (High)',
    '权重5': 'Weight 5 (Highest)'
}
df['Weight_Category_EN'] = df['权重类别'].map(weight_mapping)

department_order = ["CV", "RS", "NE", "GI", "HEP", "REN", "ENDO", "IMM", "HEM", "DER", "PED", "OBG", "PSY", "OPH", "ORL", "DENT", "MSK", "ID", "PHARM", "IMG", "LAB", "INT", "REHAB", "RT", "ONC", "THBS"]
model_order = ['mg', 'ds', 'o3', 'gemini', 'qwen', 'claude']
model_name_mapping = {
    'claude': 'Claude-3.7-Sonnet(20250219)',
    'gemini': 'Gemini-2.5-Pro(20250506)',
    'mg': 'MG-0623',
    'ds': 'Deepseek-R1-0528',
    'o3': 'o3(20250416)',
    'qwen': 'Qwen3-235B-A22B'
}

# 只保留实际有数据的模型
models = [m for m in model_order if m in df['模型名称'].unique()]
print(models)
model_display_names = [model_name_mapping[m] for m in models]

# 颜色映射 - 蓝色到浅黄色，颜色越深分值越高
from matplotlib.colors import LinearSegmentedColormap

# 创建自定义颜色映射：深蓝色(高分) -> 浅蓝色 -> 浅黄色(低分)
colors = ['#FFF8DC', '#E6F3FF', '#B3D9FF', '#80BFFF', '#4D9FFF', '#1A7FFF', '#0066CC', '#004C99', '#003366']
cmap = LinearSegmentedColormap.from_list('blue_to_lightyellow', colors, N=256)
grey_color = np.array([0.85, 0.85, 0.85, 1.0])  # 浅灰色

# 创建图形 - 横向排列5个热力图
fig, axes = plt.subplots(1, 5, figsize=(24, 10), sharey=True)
fig.suptitle('Model Performance Heatmap by Department and Weight Category', 
             fontsize=20, fontweight='600', y=0.95, color='#1a1a1a')

weight_categories = ['Weight 5 (Highest)', 'Weight 4 (High)', 'Weight 3 (Medium)', 'Weight 2 (Low)', 'Weight 1 (Lowest)']

for idx, weight_cat in enumerate(weight_categories):
    ax = axes[idx]
    subset = df[df['Weight_Category_EN'] == weight_cat]
    
    # 构建科室-模型分数矩阵 (纵轴科室，横轴模型)
    heatmap_data = pd.DataFrame(index=pd.Index(department_order), columns=pd.Index(models), dtype=float)
    
    for _, row in subset.iterrows():
        model = row['模型名称']
        dept = row['科室名称']
        score = row['评分']
        if model in models and dept in department_order:
            heatmap_data.loc[dept, model] = score
    
    # 创建遮罩矩阵用于处理缺失值
    mask = heatmap_data.isnull()
 
    # 画热力图
    sns.heatmap(
        heatmap_data, 
        ax=ax, 
        cmap=cmap, 
        vmin=0, vmax=1, 
        cbar=(idx==4),  # 只在最后一个子图显示 colorbar
        cbar_kws={'shrink': 0.8, 'label': 'Performance Score', 'pad': 0.02},
        linewidths=0.5, 
        linecolor='white',
        mask=mask,
        square=False,
        annot=True,  # 显示数值
        xticklabels=model_display_names,
        yticklabels=department_order,
        fmt='.2f',  # 数值格式保留两位小数
        annot_kws={'size': 8, 'color': 'white', 'weight': 'bold'}  # 数值样式
    )
    
    # 手动填充缺失值为灰色
    for i in range(len(department_order)):
        for j in range(len(models)):
            if mask.iloc[i, j]:
                ax.add_patch(Rectangle((j, i), 1, 1, color=grey_color, lw=0.5, edgecolor='white'))
    
    # 设置标题和标签
    ax.set_title(weight_cat, fontsize=14, fontweight='600', pad=15, color='#1a1a1a')
    # ax.set_xlabel('AI Models', fontsize=12, fontweight='500', color='#2c3e50')
    if idx == 0:
        ax.set_ylabel('Medical Departments', fontsize=12, fontweight='500', color='#2c3e50')
    else:
        ax.set_ylabel('')
    
    # 设置刻度标签
    ax.set_xticklabels(model_display_names, rotation=45, ha='right', fontsize=9, color='#2c3e50')
    ax.set_yticklabels(department_order, fontsize=8, color='#2c3e50')
    
    # 样式设置
    ax.tick_params(axis='both', which='major', length=0)
    ax.set_facecolor('#fafafa')

# 调整布局
plt.tight_layout(rect=(0, 0, 1, 0.92))
plt.subplots_adjust(wspace=0.1, top=0.85)

# 保存图像
# plt.savefig('./img/department_weight_heatmap.png', dpi=300, bbox_inches='tight', 
#             facecolor='white', edgecolor='none', pad_inches=0.2)
plt.savefig('./img/department_weight_heatmap')
plt.show()

# 打印统计信息
print("=" * 60)
print("热力图可视化总结")
print("=" * 60)
print(f"📊 科室总数: {len(department_order)}")
print(f"🤖 模型总数: {len(models)}")
print(f"⚖️  权重类别: {len(weight_categories)}")

print("\n📈 各权重类别数据分布:")
for weight_cat in weight_categories:
    filtered_df = df[df['Weight_Category_EN'] == weight_cat]
    dept_count = len(set(filtered_df['科室名称']))
    model_count = len(set(filtered_df['模型名称']))
    print(f"   {weight_cat}: {dept_count}个科室, {model_count}个模型")

print("\n💡 热力图特性:")
print("   • 横轴: AI模型")
print("   • 纵轴: 医疗科室") 
print("   • 颜色: 表现分数 (0-1)")
print("   • 灰色: 缺失数据")
print("   • 5个权重类别并排显示")
print("=" * 60)