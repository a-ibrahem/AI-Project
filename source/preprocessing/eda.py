import pandas as pd
import matplotlib.pyplot as plt
from source.preprocessing.data import CSV_PATH, RESULTS_DIR, TARGET

def _save_figure(fig, filename, show):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True) 
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main_eda(path=CSV_PATH, target=TARGET, show=False):
    df = pd.read_csv(path)

    print(f"Examples: {len(df)}")
    print(f"Input features: {df.shape[1] - 1}")
    print("\nColumn types:")
    print(df.dtypes.to_string())

    print("\nClass balance:")
    counts = df[target].value_counts().sort_index() # sort_index for showing class 0 first
    for cls, n in counts.items():
        print(f"  class {cls}: {n} ({n / len(df):.1%})")

    print("\nMissing values (NaN):")
    print(df.isna().sum().to_string())
    print(f"Total NaN: {df.isna().sum().sum()}")

    # Hidden missing (zeros) "from searching online there is no zeros in these 2 columns"
    for col in ("Cholesterol", "RestingBP"):
        print(f"Zeros in {col}: {(df[col] == 0).sum()} (0 is not a real value -> hidden missing)")

    ax = counts.plot(kind="bar", color=["tab:blue", "tab:red"], rot=0)
    # rot=0 to make 0 and 1 class (correct position)
    ax.set_xlabel(target)
    ax.set_ylabel("Number of samples")
    ax.set_title("Class distribution")

    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")

    plt.tight_layout() # prvent overlapping
    _save_figure(ax.figure, "class_distribution.png", show)

    basic_info(df)
    numeric_summary(df, target)
    categorical_summary(df, target)
    plot_numeric_distributions(df, target, show=show)
    plot_boxplots(df, target, show=show)
    plot_categorical_vs_target(df, target, show=show)
    plot_correlation(df, target, show=show)

def basic_info(df):
    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print(f"\nDuplicated rows: {df.duplicated().sum()}")

    print("\nUnique values per column:")
    print(df.nunique().to_string())

def numeric_summary(df, target):
    # numeric columns without the target
    num_cols = df.select_dtypes(include="number").columns.drop(target)

    print("\nNumeric summary (mean, std, min, max...):")
    print(df[num_cols].describe().T.to_string())

def categorical_summary(df, target):
    cat_cols = df.select_dtypes(exclude="number").columns

    print("\nCategorical columns:")
    for col in cat_cols:
        print(df[col].value_counts().to_string())

    print("\nHeart disease rate per category:")
    for col in cat_cols:
        print(df.groupby(col)[target].mean().round(3).to_string())

def plot_numeric_distributions(df, target, show=False):
    num_cols = df.select_dtypes(include="number").columns.drop(target)

    df[num_cols].hist(bins=20, figsize=(12, 8), color="tab:blue", edgecolor="black")
    plt.suptitle("Numeric feature distributions")
    plt.tight_layout()
    _save_figure(plt.gcf(), "numeric_distributions.png", show)


def plot_boxplots(df, target, show=False):
    # boxplot of each numeric feature split by class (also shows outliers)
    num_cols = df.select_dtypes(include="number").columns.drop(target)

    n = len(num_cols)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        df.boxplot(column=col, by=target, ax=axes[i])
        axes[i].set_title(col)
        axes[i].set_xlabel(target)

    # hide empty plots
    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Numeric features by class")
    plt.tight_layout()
    _save_figure(fig, "numeric_boxplots.png", show)


def plot_categorical_vs_target(df, target, show=False):
    cat_cols = df.select_dtypes(exclude="number").columns

    n = len(cat_cols)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        table = pd.crosstab(df[col], df[target])
        table.plot(kind="bar", ax=axes[i], color=["tab:blue", "tab:red"], rot=0)
        axes[i].set_title(f"{col} vs {target}")
        axes[i].set_ylabel("Number of samples")

    # hide empty plots
    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    _save_figure(fig, "categorical_vs_target.png", show)


def plot_correlation(df, target, show=False):
    # one-hot the categorical columns so they show up in the correlation too
    encoded = pd.get_dummies(df, dtype=int)
    corr = encoded.corr()

    print(f"\nCorrelation with {target}:")
    print(corr[target].drop(target).sort_values(ascending=False).round(3).to_string())

    plt.figure(figsize=(12, 10))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar() # adds a color scale beside the heatmap 
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    # rotation=90: rotates labels vertically to prevent overlapping
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation heatmap")
    plt.tight_layout()
    _save_figure(plt.gcf(), "correlation_heatmap.png", show)


if __name__ == "__main__":
    main_eda()
