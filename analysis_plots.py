import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
nas = pd.read_csv("nas_search_results.csv")
hardware = pd.read_csv("edge_device_profiling.csv")
pareto = pd.read_csv("pareto_evolution.csv")

# -----------------------------
# Plot 1: Accuracy vs Latency
# -----------------------------
plt.figure()
for method in nas["search_method"].unique():
    subset = nas[nas["search_method"] == method]
    plt.scatter(subset["latency_ms"], subset["accuracy"], label=method, alpha=0.6)

plt.xlabel("Latency (ms)")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Latency by Search Algorithm")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# Plot 2: Pareto Front
# -----------------------------
pareto_front = nas[nas["pareto_rank"] == 1]

plt.figure()
plt.scatter(nas["latency_ms"], nas["accuracy"], alpha=0.2, label="All Architectures")
plt.scatter(pareto_front["latency_ms"], pareto_front["accuracy"], label="Pareto Front")
plt.xlabel("Latency (ms)")
plt.ylabel("Accuracy")
plt.title("Pareto Front: Accuracy vs Latency")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# Plot 3: Accuracy Distribution per Algorithm
# -----------------------------
nas.boxplot(column="accuracy", by="search_method")
plt.title("Accuracy Distribution by Search Algorithm")
plt.suptitle("")
plt.xlabel("Search Method")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()

# -----------------------------
# Plot 4: Pareto Evolution
# -----------------------------
plt.figure()
plt.plot(pareto["iteration"], pareto["hypervolume"])
plt.xlabel("Search Iteration")
plt.ylabel("Hypervolume")
plt.title("Pareto Front Evolution Over Time")
plt.grid(True)
plt.show()

# -----------------------------
# Plot 5: Latency vs Energy (Hardware)
# -----------------------------
plt.figure()
plt.scatter(hardware["latency_ms"], hardware["energy_joules"], alpha=0.6)
plt.xlabel("Latency (ms)")
plt.ylabel("Energy (Joules)")
plt.title("Latency vs Energy on Edge Devices")
plt.grid(True)
plt.show()