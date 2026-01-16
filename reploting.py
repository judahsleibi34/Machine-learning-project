import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set the style
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

# Data
binary_data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Score': [0.991, 0.991, 0.991, 0.991]
}

type_data = {
    'Metric': ['Accuracy', 'F1 Macro', 'F1 Hate'],
    'Score': [0.990, 0.907, 0.819]
}

df_binary = pd.DataFrame(binary_data)
df_type = pd.DataFrame(type_data)

# Professional color palettes - colorblind-friendly academic colors
# For binary: using distinct colors from the palette
binary_colors = ['#0072B2', '#009E73', '#E69F00', '#CC79A7']
# For type: blue gradient showing performance levels
type_colors = ['#0072B2', '#56A3C7', '#7F7F7F']

# ===== FIGURE 1: Binary Head Performance =====
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor('white')

bars1 = ax1.bar(df_binary['Metric'], df_binary['Score'], 
                color=binary_colors, edgecolor='white', linewidth=2, alpha=0.85)

# Add value labels on bars with better positioning
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{height:.3f}',
             ha='center', va='bottom', fontsize=13, fontweight='bold',
             color='#2c3e50')

ax1.set_ylabel('Score', fontsize=14, fontweight='bold', color='#2c3e50')
ax1.set_title('Binary Head Performance', fontsize=16, fontweight='bold', 
              color='#2c3e50', pad=20)
ax1.set_ylim(0, 1.05)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(1.5)
ax1.spines['bottom'].set_linewidth(1.5)
ax1.tick_params(axis='both', labelsize=12, colors='#2c3e50')
ax1.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax1.set_axisbelow(True)

plt.tight_layout()
plt.savefig('4_binary_performance_metrics.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Figure 1 saved as '4_binary_performance_metrics.png'")
plt.show()

# ===== FIGURE 2: Type Head Performance =====
fig2, ax2 = plt.subplots(figsize=(10, 6))
fig2.patch.set_facecolor('white')

bars2 = ax2.bar(df_type['Metric'], df_type['Score'], 
                color=type_colors, edgecolor='white', linewidth=2, alpha=0.85)

# Add value labels on bars
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{height:.3f}',
             ha='center', va='bottom', fontsize=13, fontweight='bold',
             color='#2c3e50')

ax2.set_ylabel('Score', fontsize=14, fontweight='bold', color='#2c3e50')
ax2.set_title('Type Head Performance (on toxic samples)', fontsize=16, 
              fontweight='bold', color='#2c3e50', pad=20)
ax2.set_ylim(0, 1.05)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(1.5)
ax2.spines['bottom'].set_linewidth(1.5)
ax2.tick_params(axis='both', labelsize=12, colors='#2c3e50')
ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
ax2.set_axisbelow(True)

plt.tight_layout()
plt.savefig('4_type_performance_metrics.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Figure 2 saved as '4_type_performance_metrics.png'")
plt.show()

print("\n" + "="*60)
print("Both figures saved successfully!")
print("="*60)
print("Files created:")
print("  - 4_binary_performance_metrics.png")
print("  - 4_type_performance_metrics.png")