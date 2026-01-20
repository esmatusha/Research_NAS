import matplotlib.pyplot as plt

# Example candidate architectures
latency = [100, 80, 60, 70, 50, 90]
accuracy = [85, 87, 88, 86, 89, 83]

# Non-dominated points (Pareto front)
pareto_latency = [50, 60, 70]
pareto_accuracy = [89, 88, 86]

# Plot all points
plt.scatter(latency, accuracy, color='blue', label='Dominated')
# Highlight Pareto front
plt.scatter(pareto_latency, pareto_accuracy, color='red', label='Pareto-optimal', s=100)

plt.xlabel("Latency (ms) - lower is better")
plt.ylabel("Accuracy (%) - higher is better")
plt.title("Example of Pareto Dominance")
plt.legend()
plt.show()

