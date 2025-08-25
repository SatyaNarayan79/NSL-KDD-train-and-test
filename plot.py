# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# # Load dataset
# df = pd.read_csv("KDDTest.csv")

# # ==========================
# # 1. Histograms (Batch-wise)
# # ==========================
# numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
# n_cols = 5  # number of plots per row
# n_rows = len(numeric_cols) // n_cols + 1

# plt.figure(figsize=(18, n_rows * 3))
# for i, col in enumerate(numeric_cols, 1):
#     plt.subplot(n_rows, n_cols, i)
#     sns.histplot(df[col], bins=40, kde=False, color="skyblue")
#     plt.title(col, fontsize=10)
#     plt.tight_layout()
# plt.show()

# # ==========================
# # 2. Correlation Heatmap (Top Features)
# # ==========================
# # Compute correlation
# corr_matrix = df.corr(numeric_only=True)

# # Pick top N correlated features
# top_corr_features = corr_matrix.abs().unstack().sort_values(ascending=False)
# top_corr_features = top_corr_features[top_corr_features < 1]  # remove self-correlation
# top_features = list(set(top_corr_features.head(30).index.get_level_values(0)))

# plt.figure(figsize=(12, 10))
# sns.heatmap(df[top_features].corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
# plt.title("Heatmap of Top Correlated Features", fontsize=16)
# plt.show()
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

# Load dataset
df = pd.read_csv("KDDTrain+.csv")

# ==========================
# Histograms (16 at a time, no overlap)
# ==========================
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
batch_size = 16

# Loop through chunks of 16 features
for i in range(0, len(numeric_cols), batch_size):
    subset = numeric_cols[i:i+batch_size]
    n_cols = 4   # 4 per row
    n_rows = math.ceil(len(subset) / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    axes = axes.flatten()

    for j, col in enumerate(subset):
        sns.histplot(df[col], bins=40, kde=False, color="skyblue", ax=axes[j])
        axes[j].set_title(col, fontsize=12)

    # Hide unused subplots (if < 16 features in last batch)
    for k in range(j+1, len(axes)):
        fig.delaxes(axes[k])

    plt.tight_layout(pad=3.0)  # add spacing between plots
    plt.show()
