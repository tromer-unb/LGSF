import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from itertools import combinations


# ============================================================
# SETTINGS
# ============================================================

csv_file = "descriptors_general_lie_symmetry.csv"

output_dir = "similarity_results"
os.makedirs(output_dir, exist_ok=True)

out_matrix_csv = os.path.join(output_dir, "pairwise_similarity_matrix.csv")
out_long_csv = os.path.join(output_dir, "pairwise_similarity_long.csv")
out_svg = os.path.join(output_dir, "similarity_heatmap.svg")
out_png = os.path.join(output_dir, "similarity_heatmap.png")

# Select specific structures if needed
selected_calculation_orders = None
# Example:
# selected_calculation_orders = [1, 2, 3]

selected_file_indices = None
# Example:
# selected_file_indices = [881, -1]

# Small numerical tolerance
eps = 1e-12


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(csv_file)

df = df.dropna(axis=1, how="all")
df = df.replace([np.inf, -np.inf], np.nan)

if selected_calculation_orders is not None:
    df = df[df["calculation_order"].isin(selected_calculation_orders)].copy()

if selected_file_indices is not None:
    df = df[df["file_index"].isin(selected_file_indices)].copy()

if len(df) < 2:
    raise ValueError("At least two structures are required.")

df = df.reset_index(drop=True)


# ============================================================
# DEFINE FINGERPRINT FEATURES
# ============================================================

identifier_columns = [
    "calculation_order",
    "file_index"
]

numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

feature_columns = [
    col for col in numeric_columns
    if col not in identifier_columns
]

if len(feature_columns) == 0:
    raise ValueError("No numerical descriptor columns found.")

X = df[feature_columns].copy()
X = X.fillna(X.median(numeric_only=True))


# ============================================================
# FEATURE WEIGHTS
# ============================================================

def get_weight(col):
    """
    Physical weights for the Lie-based structural fingerprint.
    Larger values emphasize symmetry and Lie descriptors.
    """

    # Basic structural descriptors
    if col in [
        "num_sites",
        "a", "b", "c",
        "alpha", "beta", "gamma",
        "volume",
        "site_density"
    ]:
        return 1.0

    # Crystallographic symmetry descriptors
    elif col in [
        "space_group_number",
        "num_symmetry_operations",
        "num_proper_operations_SO3",
        "num_improper_operations",
        "fraction_proper_operations"
    ]:
        return 2.0

    # Lie / SO(3) descriptors
    elif (
        "lie_norm_SO3" in col
        or "rotation_angle_SO3" in col
        or "translation_norm" in col
    ):
        return 2.5

    # Eigenvalue descriptors
    elif "eig_" in col:
        return 2.0

    # Histogram descriptors
    elif (
        "angle_hist_bin" in col
        or "trace_hist_bin" in col
        or "det_hist_bin" in col
    ):
        return 2.5

    # Trace and determinant descriptors
    elif (
        "trace_" in col
        or "det_" in col
    ):
        return 2.0

    else:
        return 1.0


weights = np.array([get_weight(col) for col in feature_columns])


# ============================================================
# NORMALIZE DESCRIPTORS TO [0, 1]
# ============================================================

X_values = X.values.astype(float)

xmin = np.nanmin(X_values, axis=0)
xmax = np.nanmax(X_values, axis=0)

ranges = xmax - xmin

# Columns that are constant receive zero normalized difference.
variable_mask = ranges > eps

X_norm = np.zeros_like(X_values)

X_norm[:, variable_mask] = (
    X_values[:, variable_mask] - xmin[variable_mask]
) / ranges[variable_mask]


# ============================================================
# WEIGHTED NORMALIZED SIMILARITY
# ============================================================

n = len(df)
similarity = np.zeros((n, n))

for i in range(n):
    for j in range(n):

        diff = np.abs(X_norm[i] - X_norm[j])

        # Constant columns have diff = 0.
        weighted_distance = np.sum(weights * diff) / np.sum(weights)

        sim = 100.0 * (1.0 - weighted_distance)

        similarity[i, j] = np.clip(sim, 0.0, 100.0)


# ============================================================
# LABELS
# ============================================================

labels = []

for i, row in df.iterrows():

    calc = row.get("calculation_order", i + 1)
    file_idx = row.get("file_index", -999)
    nsites = row.get("num_sites", np.nan)
    sg = row.get("space_group_number", np.nan)

    label = (
        f"calc {int(calc)} | "
        f"file {int(file_idx)} | "
        f"N={int(nsites)} | "
        f"SG={int(sg)}"
    )

    labels.append(label)


# ============================================================
# SAVE MATRIX
# ============================================================

similarity_matrix = pd.DataFrame(
    similarity,
    index=labels,
    columns=labels
)

similarity_matrix.to_csv(out_matrix_csv)


# ============================================================
# SAVE LONG TABLE
# ============================================================

pairs = []

for i, j in combinations(range(n), 2):

    row_i = df.iloc[i]
    row_j = df.iloc[j]

    pairs.append({
        "structure_1": labels[i],
        "structure_2": labels[j],
        "similarity_percent": similarity[i, j],

        "calculation_order_1": row_i.get("calculation_order", np.nan),
        "calculation_order_2": row_j.get("calculation_order", np.nan),

        "file_index_1": row_i.get("file_index", np.nan),
        "file_index_2": row_j.get("file_index", np.nan),

        "num_sites_1": row_i.get("num_sites", np.nan),
        "num_sites_2": row_j.get("num_sites", np.nan),

        "space_group_1": row_i.get("space_group_number", np.nan),
        "space_group_2": row_j.get("space_group_number", np.nan),

        "volume_1": row_i.get("volume", np.nan),
        "volume_2": row_j.get("volume", np.nan),

        "site_density_1": row_i.get("site_density", np.nan),
        "site_density_2": row_j.get("site_density", np.nan),

        "symmetry_operations_1": row_i.get("num_symmetry_operations", np.nan),
        "symmetry_operations_2": row_j.get("num_symmetry_operations", np.nan),

        "proper_fraction_1": row_i.get("fraction_proper_operations", np.nan),
        "proper_fraction_2": row_j.get("fraction_proper_operations", np.nan),
    })

pairwise_df = pd.DataFrame(pairs)
pairwise_df = pairwise_df.sort_values(
    "similarity_percent",
    ascending=False
)

pairwise_df.to_csv(out_long_csv, index=False)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n====================================================")
print("LIE-BASED STRUCTURAL SIMILARITY ANALYSIS")
print("====================================================")
print(f"Number of structures compared: {n}")
print(f"Number of descriptors used: {len(feature_columns)}")
print("\nPairwise similarities:")
print(
    pairwise_df[
        [
            "structure_1",
            "structure_2",
            "similarity_percent"
        ]
    ].to_string(index=False)
)

print("\nFiles saved:")
print(out_matrix_csv)
print(out_long_csv)


# ============================================================
# HEATMAP FIGURE
# ============================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 18,
    "axes.labelsize": 24,
    "axes.titlesize": 26,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 18,
    "figure.titlesize": 28,
    "axes.linewidth": 2.2,
    "xtick.major.width": 2.2,
    "ytick.major.width": 2.2,
    "svg.fonttype": "none",
})

fig, ax = plt.subplots(figsize=(12, 10))

im = ax.imshow(
    similarity,
    vmin=0,
    vmax=100,
    aspect="auto"
)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Similarity (%)", fontsize=24)
cbar.ax.tick_params(labelsize=18, width=2.0, length=6)

ax.set_xticks(np.arange(n))
ax.set_yticks(np.arange(n))

ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

ax.set_title(
    "Lie-based structural similarity fingerprint",
    fontsize=26,
    fontweight="bold"
)

for i in range(n):
    for j in range(n):
        ax.text(
            j,
            i,
            f"{similarity[i, j]:.1f}",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold"
        )

for spine in ax.spines.values():
    spine.set_linewidth(2.2)

plt.tight_layout()

plt.savefig(out_svg, format="svg", bbox_inches="tight")
plt.savefig(out_png, dpi=800, bbox_inches="tight")

plt.show()

print("\nFigures saved:")
print(out_svg)
print(out_png)
