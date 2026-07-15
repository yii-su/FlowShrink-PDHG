import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import os
from matplotlib.ticker import ScalarFormatter # 用于优化对数坐标的刻度显示

# ==========================================
# 1. Matplotlib & LaTeX 字体配置 (ACM 风格)
# ==========================================
mpl.rcParams.update({
    "text.usetex": False, # 不调用外部 latex
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.serif": ["STIXGeneral"],
})
# 引入 ACM acmart 默认使用的 libertine 字体包
mpl.rcParams['text.latex.preamble'] = r'\usepackage{libertine} \usepackage{libertinust1math}'

# 调整字号以适配 ACM sigconf (通常正文 9pt，图表 8pt)
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.labelsize'] = 9
mpl.rcParams['axes.titlesize'] = 9
mpl.rcParams['xtick.labelsize'] = 8
mpl.rcParams['ytick.labelsize'] = 8
mpl.rcParams['legend.fontsize'] = 8
mpl.rcParams['legend.title_fontsize'] = 8
mpl.rcParams['lines.linewidth'] = 1.0

# ==========================================
# 2. 数据读取与处理
# ==========================================
sys_path=os.path.abspath(os.path.dirname(__file__))
file_path = os.path.join(sys_path, 'solver_data.xlsx')
df = pd.read_excel(file_path, sheet_name='Sheet1')

# 增加求解器标签
solvers = ['warm start'] * 10 + ['cold start'] * 10 + ['MPAX'] * 10
df['Solver'] = solvers

# 生成横坐标的标签：问题规模 (n, k, K)
df['Problem Size'] = df.apply(lambda row: f"({int(row['N'])}, {int(row['k'])}, {int(row['K'])})", axis=1)

# 数据重塑 (Melt)
trial_columns = ['trial1', 'trial2', 'trial3', 'trial4', 'trial5']
melted_df = df.melt(
    id_vars=['Problem Size', 'Solver'], 
    value_vars=trial_columns, 
    var_name='Trial', 
    value_name='Execution Time'
)

# ==========================================
# 3. 绘制图表 (修改为柱状图+误差线+对数轴)
# ==========================================
# 设置画布大小为双栏宽度：约 7.0 英寸，高度 3.0 英寸
plt.figure(figsize=(7.0, 3.0))

# 使用 barplot 绘制分组柱状图
ax = sns.barplot(
    data=melted_df, 
    x='Problem Size', 
    y='Execution Time', 
    hue='Solver',
    palette='Set2', 
    edgecolor='black',          # 给柱子加个黑边，学术图表更清晰
    linewidth=0.8,              # 边框线宽
    errorbar='sd',              # 使用标准差 (Standard Deviation) 作为误差线
    capsize=0.1,                # 误差线顶端的横线宽度
    err_kws={'linewidth': 1.0}  # 误差线的粗细
)

# --- 关键修改：设置为对数坐标 ---
plt.yscale('log')

# --- 优化对数坐标的 Y 轴标签 ---
# 避免出现 10^0, 10^1 这种科学计数法，强制显示为常规数字 1, 10, 100
formatter = ScalarFormatter()
formatter.set_scientific(False)
ax.yaxis.set_major_formatter(formatter)

# 设置 Y 轴下限。柱状图在 log 轴下必须有一个非零的 base，假设执行时间都大于1秒
# (如果你的时间有零点几秒的，请把 bottom 改为 0.1 或更小)
plt.ylim(bottom=1) 

# 设置标签 (LaTeX 语法)
plt.xlabel(r'Problem Size $(n, k, K)$')
plt.ylabel(r'Execution Time (s) - Log Scale') # 提示读者这是对数轴

# 将X轴标签旋转一定角度防止重叠
plt.xticks(rotation=30, ha='right')

# 设置图例并调整位置
plt.legend(title='Solver', loc='upper left')

# 加入横向虚线网格，有助于在对数坐标下对齐数值
plt.grid(axis='y', linestyle='--', alpha=0.6, linewidth=0.5)

# 调整布局以防止标签被截断
plt.tight_layout()

# ==========================================
# 4. 保存为 PDF (论文排版必备)
# ==========================================
plt.savefig('solver_comparison_barplot_log_acm.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.show()