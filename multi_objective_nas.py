import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================================
# 1. Load datasets
# =========================================
nas_df = pd.read_csv("nas_search_results.csv")
device_df = pd.read_csv("edge_device_profiling.csv")
evolution_df = pd.read_csv("pareto_evolution.csv")

print("✓ Datasets loaded successfully")

# =========================================
# 2. Merge NAS + Device profiling
# =========================================
df = nas_df.merge(
    device_df,
    on="architecture_id",
    how="inner",
    suffixes=("_nas", "_device")
)

print("✓ Datasets merged")

# =========================================
# 3. Filter by device feasibility
# =========================================
df = df[df["fits_in_memory"] == True].copy()

print(f"✓ Architectures after filtering: {len(df)}")

# =========================================
# 4. Multi-objective matrix
# =========================================
# Objectives:
# 1) Maximize accuracy  -> minimize (-accuracy)
# 2) Minimize latency
# 3) Minimize energy
# 4) Minimize model size

objectives = np.column_stack([
    -df["accuracy_nas"].values,
    df["latency_ms_device"].values,
    df["energy_joules_device"].values,
    df["model_size_mb_nas"].values
])

# =========================================
# 5. Pareto dominance logic
# =========================================
def is_dominated(p, q):
    return np.all(q <= p) and np.any(q < p)

def pareto_front(objs):
    n = objs.shape[0]
    dominated = np.zeros(n, dtype=bool)

    for i in range(n):
        for j in range(n):
            if i != j and is_dominated(objs[i], objs[j]):
                dominated[i] = True
                break
    return np.where(~dominated)[0]

pareto_idx = pareto_front(objectives)
pareto_df = df.iloc[pareto_idx].copy()

print(f"✓ Pareto-optimal architectures found: {len(pareto_df)}")

# =========================================
# 6. Hypervolume approximation
# =========================================
ref_point = np.max(objectives, axis=0) * 1.1

def hypervolume(front, ref):
    hv = 0.0
    for p in front:
        hv += np.prod(ref - p)
    return hv

pareto_objs = objectives[pareto_idx]
hv_value = hypervolume(pareto_objs, ref_point)

print(f"✓ Hypervolume: {hv_value:.4f}")

# =========================================
# 7. Pareto evolution analysis
# =========================================
hv_progress = []

for _, row in evolution_df.iterrows():
    it = row["iteration"]

    subset = df[df["search_iteration"] <= it]
    if len(subset) == 0:
        hv_progress.append(0)
        continue

    objs = np.column_stack([
        -subset["accuracy_nas"].values,
        subset["latency_ms_device"].values,
        subset["energy_joules_device"].values,
        subset["model_size_mb_nas"].values
    ])

    idx = pareto_front(objs)
    hv_progress.append(hypervolume(objs[idx], ref_point))

# =========================================
# 8. Design time reduction
# =========================================
total_architectures = nas_df["architecture_id"].nunique()
pareto_architectures = len(pareto_df)

design_time_reduction = (
    1 - pareto_architectures / total_architectures
) * 100

print(f"✓ Design time reduction: {design_time_reduction:.2f}%")

# =========================================
# 9. Visualization
# =========================================
plt.figure()
plt.scatter(
    df["latency_ms_device"],
    df["accuracy_nas"],
    alpha=0.3,
    label="All architectures"
)

plt.scatter(
    pareto_df["latency_ms_device"],
    pareto_df["accuracy_nas"],
    label="Pareto-optimal",
    color="red"
)

plt.xlabel("Latency (ms)")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Multi-Objective NAS Pareto Front")
plt.show()

plt.figure()
plt.plot(evolution_df["iteration"], hv_progress)
plt.xlabel("Search Iteration")
plt.ylabel("Hypervolume")
plt.title("Pareto Front Evolution")
plt.show()

# =========================================
# 10. Save results
# =========================================
pareto_df.to_csv("pareto_optimal_architectures.csv", index=False)

summary = {
    "total_architectures": total_architectures,
    "pareto_architectures": pareto_architectures,
    "hypervolume": hv_value,
    "design_time_reduction_percent": design_time_reduction
}

pd.DataFrame([summary]).to_csv("nas_framework_summary.csv", index=False)

print("✓ Results saved successfully")
print("Files in directory:", os.listdir(os.getcwd()))
