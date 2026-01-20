# ---------------------------------------------
# Full Top-10 NAS Architectures Selection Script
# ---------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# 1. Load datasets
# -------------------------------
nas_csv = 'nas_search_results.csv'
edge_csv = 'edge_device_profiling.csv'

if not os.path.exists(nas_csv):
    raise FileNotFoundError(f"File '{nas_csv}' not found.")
if not os.path.exists(edge_csv):
    print(f"Warning: '{edge_csv}' not found. Hardware-aware plots will be skipped.")

nas_results = pd.read_csv(nas_csv)

if os.path.exists(edge_csv):
    edge_devices = pd.read_csv(edge_csv)
else:
    edge_devices = None

# -------------------------------
# 2. Use NAS results for scoring
# -------------------------------
df = nas_results.copy()

# Ensure required columns exist
required_cols = ['accuracy','latency_ms','energy_joules','model_size_mb']
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Required column '{col}' not found in NAS results CSV")

# -------------------------------
# 3. Normalize objectives (0–1)
# -------------------------------
objectives = ['accuracy','latency_ms','energy_joules','model_size_mb']
normalized = df.copy()

for col in objectives:
    if col == 'accuracy':
        # Maximize accuracy
        normalized[col+'_norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
    else:
        # Minimize latency, energy, model size
        normalized[col+'_norm'] = (df[col].max() - df[col]) / (df[col].max() - df[col].min())

# -------------------------------
# 4. Compute combined score (equal weights)
# -------------------------------
weights = {
    'accuracy_norm': 0.25,
    'latency_ms_norm': 0.25,
    'energy_joules_norm': 0.25,
    'model_size_mb_norm': 0.25
}

score_components = []
for col, w in weights.items():
    if col in normalized.columns:
        score_components.append(normalized[col] * w)
    else:
        print(f"Warning: {col} not found, skipping in combined_score")

if score_components:
    normalized['combined_score'] = sum(score_components)
else:
    raise ValueError("No normalized columns found to compute combined_score")

# -------------------------------
# 5. Select Top 10 architectures
# -------------------------------
top10 = normalized.sort_values(by='combined_score', ascending=False).head(10)

# -------------------------------
# 6. Generate explanation for each architecture
# -------------------------------
def explain_architecture(row):
    explanation = f"Architecture {row['architecture_id']}:\n"
    explanation += f"  - Accuracy: {row['accuracy']:.4f} (high)\n"
    explanation += f"  - Latency: {row['latency_ms']:.2f} ms (low)\n"
    explanation += f"  - Energy: {row['energy_joules']:.4f} J (efficient)\n"
    explanation += f"  - Model Size: {row['model_size_mb']:.2f} MB (compact)\n"
    explanation += "  - Overall: Balanced trade-off between performance and efficiency.\n"
    if 'num_layers' in row and 'num_params_millions' in row:
        explanation += f"  - Layers: {row['num_layers']}, Params: {row['num_params_millions']} million\n"
    return explanation

top10['explanation'] = top10.apply(explain_architecture, axis=1)

# -------------------------------
# 7. Export results
# -------------------------------
top10_columns = ['architecture_id','accuracy','latency_ms','energy_joules','model_size_mb','combined_score','explanation']
top10[top10_columns].to_csv('top10_optimized_architectures.csv', index=False)

print("Top 10 architectures saved to 'top10_optimized_architectures.csv'.\n")
for idx, row in top10.iterrows():
    print(row['explanation'])

# -------------------------------
# 8. Optional: Hardware-Aware Plots
# -------------------------------
if edge_devices is not None:
    required_edge_cols = ['device_name','latency_ms','energy_joules','accuracy']
    for col in required_edge_cols:
        if col not in edge_devices.columns:
            raise ValueError(f"Column '{col}' missing from edge_device_profiling.csv")

    # Latency per device
    plt.figure(figsize=(8,6))
    sns.boxplot(x='device_name', y='latency_ms', data=edge_devices)
    plt.xlabel("Device")
    plt.ylabel("Latency (ms)")
    plt.title("Latency Across Edge Devices")
    plt.show()

    # Energy per device
    plt.figure(figsize=(8,6))
    sns.boxplot(x='device_name', y='energy_joules', data=edge_devices)
    plt.xlabel("Device")
    plt.ylabel("Energy (J)")
    plt.title("Energy Consumption Across Devices")
    plt.show()

    # Accuracy per device
    plt.figure(figsize=(8,6))
    sns.boxplot(x='device_name', y='accuracy', data=edge_devices)
    plt.xlabel("Device")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Across Devices")
    plt.show()

print("Script finished successfully!")

