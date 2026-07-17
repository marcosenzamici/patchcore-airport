import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================
# 1. Carica il CSV delle metriche
# ============================

base_path = Path("/app/patchcore-few-shot/results/patchcore/airport/run.2026-07-09_21-27-38")
csv_path = base_path / "metrics_and_weights.csv"

df_temp = pd.read_csv(csv_path)

# ============================
# 2. Identifica la metrica corretta (image_AUROC)
# ============================

if "image_AUROC" in df_temp.columns:
    metric_col = "image_AUROC"
else:
    metric_col = [c for c in df_temp.columns if "AUROC" in c][0]

# ============================
# 3. Raggruppa per k-shot
# ============================

df_grouped = df_temp.groupby("k_shot")[metric_col].mean().reset_index()

# ============================
# 4. Genera il grafico
# ============================

plt.figure()
plt.title('Anomalib Performance (Few-Shot Classification)')

plt.plot(
    df_grouped["k_shot"],
    df_grouped[metric_col],
    label=metric_col,
    marker="o",
    color="blue"
)

plt.xlabel('K-Shots')
plt.ylabel('Mean Score')
plt.xticks(df_grouped["k_shot"])
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

# ============================
# 5. Salva il grafico nella cartella del run
# ============================

plots_output_path = base_path / "plots"
plots_output_path.mkdir(parents=True, exist_ok=True)

plt.savefig(plots_output_path / "classificazione.png")
plt.close()

print(f"Plot salvato in: {plots_output_path / 'classificazione.png'}")
