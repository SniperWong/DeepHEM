

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style('whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12

df = pd.read_excel('all.xlsx')

df_sorted = df.sort_values(by='HMES')

num_groups = 10
df_sorted['Group'] = pd.qcut(df_sorted['HMES'], num_groups, labels=False)

grouped = df_sorted.groupby('Group')[['DSW score', 'Conservation score']].mean().reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.boxplot(x='Group', y='DSW score', data=df_sorted, ax=axes[0], palette='Blues', showfliers=False)
axes[0].set_title('DSW Score by HMES Group')
axes[0].set_xlabel('Group')
axes[0].set_ylabel('DSW Score')
axes[0].grid(True, linestyle='', alpha=0.7)  

# Conservation
sns.boxplot(x='Group', y='Conservation score', data=df_sorted, ax=axes[1], palette='Greens', showfliers=False)
axes[1].set_title('Conservation Score by HMES Group')
axes[1].set_xlabel('Group')
axes[1].set_ylabel('Conservation Score')
axes[1].grid(True, linestyle='--', alpha=0.7) 


plt.tight_layout()

plt.savefig('boxplots.tiff', dpi=300, format='tiff', bbox_inches='tight')

plt.show()
