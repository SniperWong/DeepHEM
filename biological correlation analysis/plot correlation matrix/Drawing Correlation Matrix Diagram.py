import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr, kendalltau

try:
    data = pd.read_excel('all.xlsx')
    data = data[['HMES', 'DSW score', 'Conservation score']]
except FileNotFoundError:
    print("error")
except Exception as e:
    print(f"error")


def calculate_correlation_matrix(data, method):
    columns = data.columns
    n = len(columns)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if method == 'spearman':
                corr, _ = spearmanr(data[columns[i]], data[columns[j]])
            elif method == 'pearson':
                corr, _ = pearsonr(data[columns[i]], data[columns[j]])
            elif method == 'kendall':
                corr, _ = kendalltau(data[columns[i]], data[columns[j]])
            matrix[i, j] = corr
    return pd.DataFrame(matrix, index=columns, columns=columns)


spearman_matrix = calculate_correlation_matrix(data, 'spearman')
pearson_matrix = calculate_correlation_matrix(data, 'pearson')
kendall_matrix = calculate_correlation_matrix(data, 'kendall')

cmaps = ['coolwarm', 'Blues', 'BuPu']

methods = ['Spearman', 'Pearson', 'Kendall']
matrices = [spearman_matrix, pearson_matrix, kendall_matrix]

# Set global font sizes
plt.rcParams.update({
    'font.size': 14,  # Base font size
    'axes.titlesize': 18,  # Title font size
    'axes.labelsize': 16,  # Axis label font size
    'xtick.labelsize': 14,  # X-axis tick font size
    'ytick.labelsize': 14,  # Y-axis tick font size
    'legend.fontsize': 14,  # Legend font size
})

for i, (method, matrix, cmap) in enumerate(zip(methods, matrices, cmaps)):
    plt.figure(figsize=(10, 8))
    formatted_matrix = matrix.round(4)

    # Create heatmap, adjust annotation font size
    heatmap = sns.heatmap(
        formatted_matrix,
        annot=True,
        fmt=".4f",
        cmap=cmap,
        xticklabels=formatted_matrix.columns,
        yticklabels=formatted_matrix.columns,
        cbar_kws={
            "label": "Correlation Coefficient",
            "shrink": 0.8  # Adjust colorbar size
        },
        linewidths=0,
        linecolor='white',
        vmin=0,
        vmax=1,
        annot_kws={"size": 24}  # Set font size for matrix numbers
    )

    # Adjust axis label font size and rotation
    heatmap.set_xticklabels(
        heatmap.get_xticklabels(),
        rotation=45,
        ha='right',
        fontsize=24  # X-axis label font size
    )
    heatmap.set_yticklabels(
        heatmap.get_yticklabels(),
        rotation=0,
        fontsize=24  # Y-axis label font size
    )

    # Adjust spacing between axis ticks and labels
    heatmap.yaxis.set_tick_params(pad=15)
    heatmap.xaxis.set_tick_params(pad=15)

    # Set title font size and spacing
    plt.title(
        f'{method} Correlation Matrix',
        fontsize=24,  # Title font size
        fontweight='bold',
        pad=25
    )

    # Adjust colorbar label font size
    cbar = heatmap.collections[0].colorbar
    cbar.ax.tick_params(labelsize=18)  # Colorbar tick font size
    cbar.set_label('Correlation Coefficient', fontsize=24)  # Colorbar label font size

    plt.tight_layout()
    plt.savefig(f'{method}_correlation_matrix.tiff', dpi=300)
    plt.close()