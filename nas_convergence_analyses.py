import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pareto_evo = pd.read_csv("pareto_evolution.csv")

plt.figure(figsize=(8,5))
plt.plot(pareto_evo['iteration'], pareto_evo['hypervolume'], marker='o')
plt.xlabel("Iteration")
plt.ylabel("Hypervolume")
plt.title("NAS Convergence: Hypervolume over Iterations")
plt.grid(True)
plt.savefig("figures/convergence_hypervolume.png")
plt.show()

plt.figure(figsize=(8,5))
plt.plot(pareto_evo['iteration'], pareto_evo['best_accuracy'], label="Best Accuracy")
plt.plot(pareto_evo['iteration'], pareto_evo['best_latency_ms'], label="Best Latency (ms)")
plt.plot(pareto_evo['iteration'], pareto_evo['best_energy_joules'], label="Best Energy (J)")
plt.xlabel("Iteration")
plt.ylabel("Objective Value")
plt.title("Best Objectives Over Iterations")
plt.legend()
plt.grid(True)
plt.savefig("figures/convergence_best_objectives.png")
plt.show()
