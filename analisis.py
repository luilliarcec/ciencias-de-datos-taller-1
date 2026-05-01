"""
Taller Grupal - Ciencia de Datos (UNEMI)
Estudio comparativo de modelos de regresion sobre el dataset Desharnais
para la estimacion de esfuerzo de software.

Maestria en Ingenieria en Software con mencion en Sistemas Inteligentes
e Intensivos en Datos - UNEMI
Profesor: Guillermo Baquerizo Palma, M.Sc.

Integrantes (orden alfabetico por apellido):
  - Arce Cardenas, Luis Andres
  - Campoverde Balladares, Bryan
  - Coronel Vicuna, Ubaldo
  - Vizuete Mendoza, Andres

Reproducibilidad:
  - Semilla global: 42
  - Compatible con Windows, macOS y Linux (rutas relativas al script).

Instalacion de dependencias (Windows / macOS / Linux):
  pip install numpy pandas scikit-learn matplotlib seaborn

Ejecucion:
  python analisis.py

Salidas:
  ./figuras/ -> 6 figuras PDF (vectoriales)
  ./tablas/  -> tablas CSV + resultados.json con metricas clave
"""

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURACION GLOBAL
# ============================================================
SEED = 42
np.random.seed(SEED)

# Rutas relativas al script (compatible con Windows / macOS / Linux)
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "data" / "desharnais.csv"
FIG_DIR = SCRIPT_DIR / "figuras"
TAB_DIR = SCRIPT_DIR / "tablas"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})

# ============================================================
# 1. CARGA Y EXPLORACION INICIAL DEL DATASET
# ============================================================
print("=" * 60)
print("1. CARGA Y EXPLORACION INICIAL DEL DATASET DESHARNAIS")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["Project"])

print(f"\nDimensiones: {df.shape[0]} observaciones x {df.shape[1]} variables")
print(f"\nValores faltantes por columna:\n{df.isna().sum()}")
print(f"\nEstadisticas descriptivas:\n{df.describe().round(2)}")

desc = df.describe().round(2).T
desc.index.name = "Variable"
desc.to_csv(TAB_DIR / "tabla_descriptiva.csv")

# ============================================================
# 2. VARIABLE RESPUESTA Y PREDICTORES
# ============================================================
print("\n" + "=" * 60)
print("2. DEFINICION DE VARIABLES")
print("=" * 60)

TARGET = "Effort"
y = df[TARGET].values
X = df.drop(columns=[TARGET]).copy()

print(f"\nVariable respuesta '{TARGET}':")
print(f"  - Min:  {y.min():>8.0f} h-persona")
print(f"  - Max:  {y.max():>8.0f} h-persona")
print(f"  - Media:{y.mean():>8.0f} h-persona")
print(f"  - DE:   {y.std():>8.0f} h-persona")
print(f"  - Asimetria: {pd.Series(y).skew():.3f}")

CATEGORICAL_FEATURES = ["Language"]
NUMERIC_FEATURES = [c for c in X.columns if c not in CATEGORICAL_FEATURES]
print(f"\nPredictores numericos ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
print(f"Predictores categoricos ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")

# ============================================================
# 3. ANALISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("3. ANALISIS EXPLORATORIO DE DATOS")
print("=" * 60)

# Figura 1: Distribucion de la variable respuesta
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].hist(y, bins=18, color="#2C5F8D", edgecolor="white", alpha=0.85)
axes[0].set_xlabel("Esfuerzo (horas-persona)")
axes[0].set_ylabel("Frecuencia")
axes[0].set_title("(a) Distribucion de Effort")
axes[0].axvline(y.mean(), color="#C0392B", linestyle="--", lw=1.2,
                label=f"Media = {y.mean():.0f}")
axes[0].axvline(np.median(y), color="#27AE60", linestyle="--", lw=1.2,
                label=f"Mediana = {np.median(y):.0f}")
axes[0].legend(fontsize=7)
axes[1].hist(np.log(y), bins=18, color="#2C5F8D", edgecolor="white", alpha=0.85)
axes[1].set_xlabel("log(Esfuerzo)")
axes[1].set_ylabel("Frecuencia")
axes[1].set_title("(b) Distribucion de log(Effort)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_distribucion_target.pdf", bbox_inches="tight")
plt.close()
print("[OK] Figura 1: distribucion de la variable respuesta")

# Figura 2: Matriz de correlacion
fig, ax = plt.subplots(figsize=(7, 5.5))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    vmin=-1, vmax=1, square=True, linewidths=0.5,
    cbar_kws={"shrink": 0.7, "label": "Correlacion de Pearson"},
    annot_kws={"size": 7}, ax=ax,
)
ax.set_title("Matriz de correlacion de Pearson", pad=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_correlacion.pdf", bbox_inches="tight")
plt.close()
print("[OK] Figura 2: matriz de correlacion")

# Figura 3 (auxiliar): Relaciones bivariadas con Effort
top_corr = corr["Effort"].drop("Effort").abs().sort_values(ascending=False).head(4)
fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
for ax, var in zip(axes.flatten(), top_corr.index):
    ax.scatter(df[var], df["Effort"], alpha=0.65, color="#2C5F8D",
               edgecolor="white", s=28)
    z = np.polyfit(df[var], df["Effort"], 1)
    xs = np.linspace(df[var].min(), df[var].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color="#C0392B", lw=1.2, linestyle="--")
    r = corr.loc[var, "Effort"]
    ax.set_title(f"{var} vs Effort (r = {r:.3f})", fontsize=9)
    ax.set_xlabel(var, fontsize=8); ax.set_ylabel("Effort", fontsize=8)
    ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_dispersion.pdf", bbox_inches="tight")
plt.close()
print("[OK] Figura 3: dispersion bivariada (auxiliar)")

# Atipicos
q1, q3 = np.percentile(y, [25, 75])
iqr = q3 - q1
n_outliers = int(np.sum((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)))
print(f"\nAtipicos en Effort (regla IQR 1.5): {n_outliers} de {len(y)} "
      f"({100*n_outliers/len(y):.1f}%)")

corr_target = (
    corr["Effort"].drop("Effort").to_frame("r_Pearson").round(3)
    .sort_values("r_Pearson", key=abs, ascending=False)
)
corr_target.to_csv(TAB_DIR / "tabla_correlaciones.csv")

# ============================================================
# 4. PARTICION ENTRENAMIENTO-PRUEBA
# ============================================================
print("\n" + "=" * 60)
print("4. PARTICION ENTRENAMIENTO-PRUEBA")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)
print(f"Entrenamiento: {len(X_train)} ({100*len(X_train)/len(X):.0f}%)")
print(f"Prueba:        {len(X_test)}  ({100*len(X_test)/len(X):.0f}%)")

# ============================================================
# 5. PIPELINE DE PREPROCESAMIENTO REPRODUCIBLE (sin fuga)
# ============================================================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         CATEGORICAL_FEATURES),
    ]
)

# ============================================================
# 6. CONSTRUCCION DE MODELOS (PIPELINES)
# ============================================================
print("\n" + "=" * 60)
print("6. DEFINICION DE MODELOS")
print("=" * 60)

pipe_lr = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
pipe_ridge = Pipeline([("prep", preprocessor), ("model", Ridge(random_state=SEED))])
pipe_lasso = Pipeline([
    ("prep", preprocessor),
    ("model", Lasso(random_state=SEED, max_iter=20000)),
])

prep_poly = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False,
                                         interaction_only=False)),
        ]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         CATEGORICAL_FEATURES),
    ]
)
pipe_poly = Pipeline([
    ("prep", prep_poly),
    ("model", Ridge(random_state=SEED)),
])

# ============================================================
# 7. AJUSTE DE HIPERPARAMETROS CON VALIDACION CRUZADA
# ============================================================
print("\n" + "=" * 60)
print("7. AJUSTE DE HIPERPARAMETROS (GridSearchCV, K=10)")
print("=" * 60)

cv = KFold(n_splits=10, shuffle=True, random_state=SEED)
SCORING = "neg_root_mean_squared_error"

param_grids = {
    "Ridge": {"model__alpha": np.logspace(-3, 3, 25)},
    "Lasso": {"model__alpha": np.logspace(-3, 3, 25)},
    "PolyRidge": {"model__alpha": np.logspace(-2, 4, 25)},
}

grids = {
    "Ridge": GridSearchCV(pipe_ridge, param_grids["Ridge"], cv=cv,
                          scoring=SCORING, n_jobs=-1),
    "Lasso": GridSearchCV(pipe_lasso, param_grids["Lasso"], cv=cv,
                          scoring=SCORING, n_jobs=-1),
    "PolyRidge": GridSearchCV(pipe_poly, param_grids["PolyRidge"], cv=cv,
                              scoring=SCORING, n_jobs=-1),
}

best_alphas = {}
for name, gs in grids.items():
    gs.fit(X_train, y_train)
    best_alphas[name] = gs.best_params_["model__alpha"]
    print(f"  {name:>10}: alpha* = {best_alphas[name]:.4f} | "
          f"RMSE_CV = {-gs.best_score_:.2f}")

final_models = {
    "RegLineal":  pipe_lr,
    "Ridge":      grids["Ridge"].best_estimator_,
    "Lasso":      grids["Lasso"].best_estimator_,
    "Poly2Ridge": grids["PolyRidge"].best_estimator_,
}

# ============================================================
# 8. VALIDACION CRUZADA COMPARATIVA
# ============================================================
print("\n" + "=" * 60)
print("8. VALIDACION CRUZADA 10-FOLD")
print("=" * 60)

cv_results = {"Modelo": [], "MAE_CV": [], "RMSE_CV": [], "R2_CV": []}
for name, model in final_models.items():
    mae = -cross_val_score(model, X_train, y_train, cv=cv,
                           scoring="neg_mean_absolute_error", n_jobs=-1)
    rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
    r2 = cross_val_score(model, X_train, y_train, cv=cv,
                         scoring="r2", n_jobs=-1)
    cv_results["Modelo"].append(name)
    cv_results["MAE_CV"].append((mae.mean(), mae.std()))
    cv_results["RMSE_CV"].append((rmse.mean(), rmse.std()))
    cv_results["R2_CV"].append((r2.mean(), r2.std()))
    print(f"  {name:>11} | MAE={mae.mean():7.1f}+/-{mae.std():6.1f}"
          f" | RMSE={rmse.mean():7.1f}+/-{rmse.std():6.1f}"
          f" | R2={r2.mean():.3f}+/-{r2.std():.3f}")

# ============================================================
# 9. EVALUACION FINAL EN CONJUNTO DE PRUEBA
# ============================================================
print("\n" + "=" * 60)
print("9. EVALUACION EN CONJUNTO DE PRUEBA HOLD-OUT")
print("=" * 60)

test_results = []
predictions_per_model = {}
for name, model in final_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions_per_model[name] = y_pred
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    test_results.append({
        "Modelo": name, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_%": mape,
    })
    print(f"  {name:>11} | MAE={mae:7.1f} | RMSE={rmse:7.1f} | "
          f"R2={r2:.3f} | MAPE={mape:5.2f}%")

df_test = pd.DataFrame(test_results)
df_test.to_csv(TAB_DIR / "tabla_test.csv", index=False)

df_cv = pd.DataFrame({
    "Modelo": cv_results["Modelo"],
    "MAE_CV_mean": [m for m, _ in cv_results["MAE_CV"]],
    "MAE_CV_std":  [s for _, s in cv_results["MAE_CV"]],
    "RMSE_CV_mean":[m for m, _ in cv_results["RMSE_CV"]],
    "RMSE_CV_std": [s for _, s in cv_results["RMSE_CV"]],
    "R2_CV_mean":  [m for m, _ in cv_results["R2_CV"]],
    "R2_CV_std":   [s for _, s in cv_results["R2_CV"]],
})
df_cv.to_csv(TAB_DIR / "tabla_cv.csv", index=False)

# ============================================================
# 10. FIGURAS COMPARATIVAS
# ============================================================
print("\n" + "=" * 60)
print("10. GENERACION DE FIGURAS COMPARATIVAS")
print("=" * 60)

# Figura 4: Boxplots de RMSE/MAE por pliegue
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
cv_rmse_data, cv_mae_data, labels = [], [], []
for name, model in final_models.items():
    rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
    mae = -cross_val_score(model, X_train, y_train, cv=cv,
                           scoring="neg_mean_absolute_error", n_jobs=-1)
    cv_rmse_data.append(rmse); cv_mae_data.append(mae); labels.append(name)
colors_pal = ["#85C1E9", "#5DADE2", "#3498DB", "#2874A6"]
bp1 = axes[0].boxplot(cv_rmse_data, labels=labels, patch_artist=True,
                     medianprops={"color": "#C0392B", "linewidth": 1.5})
for patch, c in zip(bp1["boxes"], colors_pal):
    patch.set_facecolor(c); patch.set_alpha(0.85)
axes[0].set_ylabel("RMSE (h-persona)"); axes[0].set_title("(a) RMSE por modelo (10-fold CV)")
axes[0].tick_params(axis="x", labelsize=7.5)
bp2 = axes[1].boxplot(cv_mae_data, labels=labels, patch_artist=True,
                      medianprops={"color": "#C0392B", "linewidth": 1.5})
for patch, c in zip(bp2["boxes"], colors_pal):
    patch.set_facecolor(c); patch.set_alpha(0.85)
axes[1].set_ylabel("MAE (h-persona)"); axes[1].set_title("(b) MAE por modelo (10-fold CV)")
axes[1].tick_params(axis="x", labelsize=7.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_boxplot_cv.pdf", bbox_inches="tight")
plt.close()
print("[OK] Figura 4: boxplot CV")

# Figura 5: Diagnostico del modelo seleccionado (Ridge)
selected_name = "Ridge"
y_pred_sel = predictions_per_model[selected_name]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
mn = min(y_test.min(), y_pred_sel.min()); mx = max(y_test.max(), y_pred_sel.max())
axes[0].plot([mn, mx], [mn, mx], "--", color="#7F8C8D", lw=1.2,
             label="Identidad (y = y_hat)")
axes[0].scatter(y_test, y_pred_sel, alpha=0.75, color="#2C5F8D",
                edgecolor="white", s=42)
axes[0].set_xlabel("Effort observado"); axes[0].set_ylabel("Effort predicho")
axes[0].set_title(f"(a) Predicho vs observado ({selected_name})")
axes[0].legend(fontsize=7.5)
residuals = y_test - y_pred_sel
axes[1].scatter(y_pred_sel, residuals, alpha=0.75, color="#C0392B",
                edgecolor="white", s=42)
axes[1].axhline(0, color="#7F8C8D", linestyle="--", lw=1.2)
axes[1].set_xlabel("Effort predicho"); axes[1].set_ylabel("Residual (y - y_hat)")
axes[1].set_title(f"(b) Residuales ({selected_name})")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_diagnostico_mejor.pdf", bbox_inches="tight")
plt.close()
print(f"[OK] Figura 5: diagnostico del modelo reportado ({selected_name})")

# Figura 6: Coeficientes Lasso
lasso_model = final_models["Lasso"]
ohe = lasso_model.named_steps["prep"].named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
feat_names = NUMERIC_FEATURES + cat_names
coefs = lasso_model.named_steps["model"].coef_
df_coef = (
    pd.DataFrame({"Variable": feat_names, "Coeficiente": coefs})
    .sort_values("Coeficiente", key=abs, ascending=True)
)
fig, ax = plt.subplots(figsize=(7, 3.6))
colors_bar = ["#27AE60" if c > 0 else "#C0392B" for c in df_coef["Coeficiente"]]
ax.barh(df_coef["Variable"], df_coef["Coeficiente"], color=colors_bar,
        alpha=0.85, edgecolor="white")
ax.axvline(0, color="black", lw=0.7)
ax.set_xlabel(f"Coeficiente Lasso (alpha* = {best_alphas['Lasso']:.3f})")
ax.set_title("Coeficientes estandarizados - Lasso")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_coef_lasso.pdf", bbox_inches="tight")
plt.close()
print("[OK] Figura 6: coeficientes Lasso")

# ============================================================
# 11. RESUMEN FINAL Y EXPORTACION
# ============================================================
print("\n" + "=" * 60)
print("11. RESUMEN FINAL")
print("=" * 60)

df_summary = df_cv.merge(df_test, on="Modelo")
df_summary.to_csv(TAB_DIR / "tabla_resumen_completa.csv", index=False)
print(df_summary.round(3).to_string(index=False))

n_zero = int(np.sum(np.abs(coefs) < 1e-8))
n_total = len(coefs)
print(f"\nLasso: {n_total - n_zero} variables retenidas de {n_total}")
retenidas = df_coef[np.abs(df_coef["Coeficiente"]) > 1e-8]["Variable"].tolist()
print(f"Variables retenidas: {retenidas}")

best_idx_test = int(df_test["RMSE"].idxmin())
best_name_test = df_test.loc[best_idx_test, "Modelo"]
ridge_idx = df_test.index[df_test["Modelo"] == "Ridge"][0]

results_json = {
    "n_obs": int(len(df)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "best_alphas": {k: float(v) for k, v in best_alphas.items()},
    "reported_model": "Ridge",
    "ridge_test": {
        "rmse": float(df_test.loc[ridge_idx, "RMSE"]),
        "mae":  float(df_test.loc[ridge_idx, "MAE"]),
        "r2":   float(df_test.loc[ridge_idx, "R2"]),
        "mape": float(df_test.loc[ridge_idx, "MAPE_%"]),
    },
    "best_model_test": best_name_test,
    "lasso_n_retained": int(n_total - n_zero),
    "lasso_n_total": int(n_total),
    "cv_results": df_cv.round(4).to_dict(orient="records"),
    "test_results": df_test.round(4).to_dict(orient="records"),
}
with open(TAB_DIR / "resultados.json", "w", encoding="utf-8") as f:
    json.dump(results_json, f, indent=2, ensure_ascii=False)

print("\n>> Modelo reportado: Ridge (mejor estabilidad en CV)")
print(f">> Modelo mejor en test: {best_name_test}")
print("\n" + "=" * 60)
print("ANALISIS COMPLETADO")
print("=" * 60)
