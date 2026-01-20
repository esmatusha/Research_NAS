import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Load datasets
# -----------------------------
nas_results = pd.read_csv('nas_search_results.csv')
pareto_evolution = pd.read_csv('pareto_evolution.csv')
edge_devices = pd.read_csv('edge_device_profiling.csv')

print('NAS Results:')
print(nas_results.head())
print('Columns:', nas_results.columns.tolist())

# -----------------------------
# 2. Exploratory Data Analysis
# -----------------------------
# Map the correct column names for numeric analysis
numeric_cols = nas_results.select_dtypes(include='number')

plt.figure(figsize=(10,8))
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('figures/correlation_heatmap.png')
plt.show()

# Pairplot for the objective columns that exist
objectives = ['accuracy', 'latency_ms', 'energy_joules', 'model_size_mb']
objectives = [col for col in objectives if col in nas_results.columns]
sns.pairplot(nas_results, vars=objectives)
plt.savefig('figures/pairplot_objectives.png')
plt.show()

# -----------------------------
# 3. Pareto Front Computation
# -----------------------------
def pareto_front(df, objectives=['accuracy','latency_ms','energy_joules','model_size_mb']):
    existing_objectives = [col for col in objectives if col in df.columns]
    if not existing_objectives:
        raise ValueError("None of the specified objectives exist in the DataFrame!")

    costs = df[existing_objectives].copy()
    # Convert accuracy to a cost
    if 'accuracy' in costs.columns:
        costs['accuracy'] = 1 - costs['accuracy']

    is_pareto = np.ones(len(costs), dtype=bool)
    for i, c in enumerate(costs.values):
        if is_pareto[i]:
            is_pareto[is_pareto] = np.any(costs.values[is_pareto] < c, axis=1)
            is_pareto[i] = True
    return df[is_pareto]

pareto_archs = pareto_front(nas_results)
pareto_archs.to_csv('pareto_architectures.csv', index=False)

# Pareto front scatter plot
if 'latency_ms' in pareto_archs.columns and 'accuracy' in pareto_archs.columns:
    plt.figure(figsize=(8,6))
    plt.scatter(nas_results['latency_ms'], nas_results['accuracy'], alpha=0.3)
    plt.scatter(pareto_archs['latency_ms'], pareto_archs['accuracy'], color='red')
    plt.xlabel('Latency (ms)')
    plt.ylabel('Accuracy')
    plt.title('Pareto Front')
    plt.savefig('figures/pareto_front.png')
    plt.show()

# -----------------------------
# 4. Convergence Analysis
# -----------------------------
if 'iteration' in pareto_evolution.columns and 'hypervolume' in pareto_evolution.columns:
    plt.plot(pareto_evolution['iteration'], pareto_evolution['hypervolume'])
    plt.xlabel('Iteration')
    plt.ylabel('Hypervolume')
    plt.title('NAS Convergence')
    plt.savefig('figures/convergence_curve.png')
    plt.show()

# -----------------------------
# 5. Hardware-Aware Analysis
# -----------------------------
if 'architecture_id' in pareto_archs.columns and 'architecture_id' in edge_devices.columns:
    merged = pareto_archs.merge(edge_devices, on='architecture_id', how='left')

    if 'device_name' in merged.columns and 'latency_ms' in merged.columns:
        sns.boxplot(data=merged, x='device_name', y='latency_ms')
        plt.title('Latency Across Edge Devices')
        plt.xticks(rotation=45)
        plt.savefig('figures/latency_devices.png')
        plt.show()
else:
    merged = pareto_archs.copy()

# -----------------------------
# 6. Quantization Simulation
# -----------------------------
if 'latency_ms' in merged.columns and 'accuracy' in merged.columns:
    merged['latency_int8'] = merged['latency_ms'] * 0.4
    merged['accuracy_int8'] = merged['accuracy'] - 0.02

    quant_table = merged[['accuracy','accuracy_int8','latency_ms','latency_int8']]
    quant_table.to_csv('quantization_results.csv', index=False)

# -----------------------------
# 7. Export Top Architectures
# -----------------------------
if 'accuracy' in pareto_archs.columns:
    top10 = pareto_archs.sort_values(by='accuracy', ascending=False).head(10)
    top10.to_csv('top10_pareto_architectures.csv', index=False)

print('Analysis complete. All figures and tables saved.')
