# Taller Grupal — Ciencia de Datos

**Maestría en Ingeniería en Software con mención en Sistemas Inteligentes e Intensivos en Datos**
Universidad Estatal de Milagro (UNEMI)
Profesor: Ing. Guillermo Baquerizo Palma, M.Sc.

## Integrantes (orden alfabético por apellido)

- Arce Cárdenas, Luis Andrés
- Campoverde Balladares, Bryan
- Coronel Vicuña, Ubaldo
- Vizuete Mendoza, Andrés

## Tema

Estudio comparativo de modelos de regresión para la estimación de esfuerzo de proyectos de software (dataset Desharnais, repositorio PROMISE).

## Contenido del paquete

```
Taller_GrupoX/
├── Taller_GrupoX.pdf         <- Informe academico final (formato APA 7)
├── analisis.py               <- Script Python reproducible
├── data/
│   └── desharnais.csv        <- Dataset Desharnais (81 proyectos)
├── figuras/                  <- Se genera al ejecutar el script
├── tablas/                   <- Se genera al ejecutar el script
└── README.md                 <- Este archivo
```

> **Nota sobre el nombre del PDF:** sustituir la `X` en `Taller_GrupoX.pdf` por el número de grupo asignado por el profesor (por ejemplo, `Taller_Grupo1.pdf`, `Taller_Grupo2.pdf`, etc.) antes de la entrega.

## Requisitos (Windows / macOS / Linux)

- Python 3.10 o superior.
- Librerías: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`.

## Instalación de dependencias en Windows

Abrir **PowerShell** o **CMD** en la carpeta del taller y ejecutar:

```powershell
pip install numpy pandas scikit-learn matplotlib seaborn
```

Si Python no está instalado, descargarlo desde <https://www.python.org/downloads/> y marcar la casilla *"Add Python to PATH"* durante la instalación.

## Ejecución del script

Desde la carpeta del taller (donde está `analisis.py`):

```powershell
python analisis.py
```

El script:

1. Carga el dataset Desharnais desde `data/desharnais.csv`.
2. Realiza análisis exploratorio (distribución, correlaciones, atípicos).
3. Particiona los datos en entrenamiento (80%) y prueba (20%).
4. Entrena cuatro modelos: **Regresión lineal (OLS)**, **Ridge**, **Lasso** y **Polinómica de grado 2**.
5. Ajusta hiperparámetros mediante `GridSearchCV` con validación cruzada k=10.
6. Genera 6 figuras en formato PDF en la carpeta `figuras/`.
7. Genera 5 tablas CSV y un `resultados.json` en la carpeta `tablas/`.

Tiempo de ejecución típico: ~30–60 segundos en una laptop moderna.

## Archivos generados

### Figuras (`figuras/`)

| Archivo                       | Contenido                                                                 |
|-------------------------------|---------------------------------------------------------------------------|
| `fig_distribucion_target.pdf` | Histograma de Effort (escala original y logarítmica).                     |
| `fig_correlacion.pdf`         | Matriz de correlación de Pearson.                                         |
| `fig_dispersion.pdf`          | Diagramas de dispersión (auxiliar; no incluido en el informe final).      |
| `fig_boxplot_cv.pdf`          | Boxplots de RMSE/MAE por pliegue para los 4 modelos (10-fold CV).         |
| `fig_diagnostico_mejor.pdf`   | Predicho vs observado y residuales del modelo seleccionado (Ridge).       |
| `fig_coef_lasso.pdf`          | Coeficientes estandarizados del modelo Lasso.                             |

### Tablas (`tablas/`)

| Archivo                       | Contenido                                                                 |
|-------------------------------|---------------------------------------------------------------------------|
| `tabla_descriptiva.csv`       | Estadísticas descriptivas de todas las variables.                         |
| `tabla_correlaciones.csv`     | Correlaciones de Pearson de cada predictor con Effort.                    |
| `tabla_cv.csv`                | Métricas de validación cruzada por modelo.                                |
| `tabla_test.csv`              | Métricas en el conjunto de prueba.                                        |
| `tabla_resumen_completa.csv`  | CV + test combinados.                                                     |
| `resultados.json`             | Resultados clave (alfas óptimos, métricas, etc.) en formato JSON.         |

## Resultados clave

- **Modelo reportado**: Regresión Ridge con α* ≈ 17.78.
- **Métricas en CV (10-fold)**: RMSE = 662.0 ± 220.4 ; R² = 0.726 ± 0.170.
- **Métricas en test (n=17)**: RMSE = 808.6 ; R² = 0.826 ; MAPE = 14.99 %.
- **Lasso** retiene 5 de 10 predictores: `PointsNonAjust`, `Length`, `Entities`, `TeamExp`, `YearEnd`.
- **Polinómica grado 2**: descartada por sobreajuste (σ_R² ≈ 0.33 en CV).

## Fuente del dataset

Desharnais, J. M. (1989). *Analyse statistique de la productivité des projets de développement en informatique à partir de la technique des points de fonction* [Tesis de Maestría, Université du Québec à Montréal].

Versión digital obtenida del repositorio PROMISE: <http://promise.site.uottawa.ca/SERepository>

## Reproducibilidad

- Semilla aleatoria global: `42`.
- Versiones probadas: Python 3.12, scikit-learn 1.5+, pandas 2.0+.
- Sin dependencias de internet en tiempo de ejecución (el dataset viene incluido).
