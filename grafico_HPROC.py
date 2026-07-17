import pandas as pd
import numpy as np
from pathlib import Path
from scipy.integrate import simpson
import matplotlib.pyplot as plt

# ============================
# 1. Carica il CSV
# ============================

base_path = Path("/app/patchcore-few-shot/results/patchcore/airport/run.2026-07-09_21-27-38")
csv_path = base_path / "metrics_and_weights.csv"

df = pd.read_csv(csv_path)

# ============================
# 2. Calcola HPROC (media armonica)
# ============================

df["HPROC"] = 2 / (1/df["image_AUROC"] + 1/df["pixel_AUPR"])

# ============================
# 3. Definisci few-shot e many-shot
# ============================

few_k = [1, 3, 5, 10]
many_k = [15, 20]

# ============================
# 4. Calcolo AUHPROC per ogni run
# ============================

AUHPROC_few_runs = []
AUHPROC_many_runs = []

for run_id in df["run"].unique():

    df_run = df[df["run"] == run_id]

    few = df_run[df_run.k_shot.isin(few_k)].sort_values("k_shot")
    many = df_run[df_run.k_shot.isin(many_k)].sort_values("k_shot")

    # AUHPROC per questa run
    AUHPROC_few = simpson(few["HPROC"].values, x=few["k_shot"].values)
    AUHPROC_many = simpson(many["HPROC"].values, x=many["k_shot"].values)

    AUHPROC_few_runs.append(AUHPROC_few)
    AUHPROC_many_runs.append(AUHPROC_many)

# ============================
# 5. Media e deviazione standard tra le run
# ============================

AUHPROC_few_mean = np.mean(AUHPROC_few_runs)
AUHPROC_few_std  = np.std(AUHPROC_few_runs)

AUHPROC_many_mean = np.mean(AUHPROC_many_runs)
AUHPROC_many_std  = np.std(AUHPROC_many_runs)

# ============================
# 6. Costruisci tabella finale
# ============================

table = {
    "Dataset": ["Airport"],
    "AUHPROC few-shot": [AUHPROC_few_mean],
    "std few-shot": [AUHPROC_few_std],
    "AUHPROC many-shot": [AUHPROC_many_mean],
    "std many-shot": [AUHPROC_many_std]
}

df_table = pd.DataFrame(table)

# ============================
# 7. Salva CSV
# ============================

output_path = base_path / "plots"
output_path.mkdir(parents=True, exist_ok=True)

csv_output = output_path / "AUHPROC_airport.csv"
df_table.to_csv(csv_output, index=False)

print(f"AUHPROC salvato in: {csv_output}")

# ============================
# 8. GRAFICO SOLO DELLA MEDIA HPROC(k)
# ============================

plt.figure(figsize=(10, 6))

# Calcola la media tra le run
df_mean = df.groupby("k_shot")["HPROC"].mean().reset_index()

# Disegna solo la linea della media
plt.plot(df_mean["k_shot"], df_mean["HPROC"], marker="o", color="black", linewidth=3, label="Mean HPROC")

plt.title("HPROC vs k-shot (Airport)")
plt.xlabel("k-shot")
plt.ylabel("HPROC")

# *** Scala dei k-shot impostata come richiesto ***
plt.xticks([1, 3, 5, 10, 15, 20])

plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

plot_path = output_path / "hproc_curve_mean.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Grafico HPROC (solo media) salvato in: {plot_path}")
