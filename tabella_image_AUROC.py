import pandas as pd
from pathlib import Path

# ============================
# 1. Carica il CSV originale
# ============================

base_path = Path("/app/patchcore-few-shot/results/patchcore/airport/run.2026-07-09_21-27-38")
csv_path = base_path / "metrics_and_weights.csv"

df = pd.read_csv(csv_path)

# ============================
# 2. Filtra PatchCore ottimizzato (runway)
# ============================

df_pcore_opt = df.copy()

# ============================
# 3. Calcola mean e std per ogni k-shot
# ============================

grouped = df_pcore_opt.groupby("k_shot")["image_AUROC"].agg(["mean", "std"]).reset_index()

avg_mean = grouped["mean"].mean()
avg_std = grouped["std"].mean()

# ============================
# 4. Costruisci tabella finale
# ============================

table = {
    "Method": ["PatchCore opt (runway)"],
    "1-shot mean": [grouped[grouped.k_shot == 1]["mean"].values[0]],
    "1-shot std":  [grouped[grouped.k_shot == 1]["std"].values[0]],
    "3-shot mean": [grouped[grouped.k_shot == 3]["mean"].values[0]],
    "3-shot std":  [grouped[grouped.k_shot == 3]["std"].values[0]],
    "5-shot mean": [grouped[grouped.k_shot == 5]["mean"].values[0]],
    "5-shot std":  [grouped[grouped.k_shot == 5]["std"].values[0]],
    "10-shot mean": [grouped[grouped.k_shot == 10]["mean"].values[0]],
    "10-shot std":  [grouped[grouped.k_shot == 10]["std"].values[0]],
    "15-shot mean": [grouped[grouped.k_shot == 15]["mean"].values[0]],
    "15-shot std":  [grouped[grouped.k_shot == 15]["std"].values[0]],
    "20-shot mean": [grouped[grouped.k_shot == 20]["mean"].values[0]],
    "20-shot std":  [grouped[grouped.k_shot == 20]["std"].values[0]],
    "avg mean": [avg_mean],
    "avg std": [avg_std]
}

df_table = pd.DataFrame(table)

# ============================
# 5. Salva il CSV
# ============================

output_path = base_path / "plots"
output_path.mkdir(parents=True, exist_ok=True)

csv_output = output_path / "tabella_classificazione.csv"
df_table.to_csv(csv_output, index=False)

print(f"CSV salvato in: {csv_output}")
