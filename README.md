# 🩺 Diabetes Prediction — ML Challenge

Trabajo grupal de la **Actividad. ML challenge** (Módulo 2 — Machine Learning, Universidad Europea).

Resolución completa de un caso de *data science* sobre el **Diabetes Prediction Challenge** de la
Kaggle Playground Series (S5E12): desde la exploración de los datos hasta la evaluación del modelo
final, con decisiones justificadas y resultados reproducibles.

- **Tipo de problema:** aprendizaje supervisado — clasificación binaria probabilística.
- **Variable objetivo:** `diagnosed_diabetes` (0 = no diagnosticado, 1 = diagnosticado).
- **Métrica principal:** **ROC-AUC** (el envío son probabilidades, no etiquetas).
- **Repositorio:** público, enlazado en el informe PDF de la entrega.

---

## 1. Objetivo

Diseñar, implementar y evaluar una solución de machine learning que estime la **probabilidad de que
un paciente sea diagnosticado de diabetes** a partir de variables demográficas, antropométricas,
clínicas y de estilo de vida.

El objetivo académico es demostrar el ciclo completo de un proyecto de ML: comprensión del problema,
EDA, preprocesamiento justificado, selección y entrenamiento de modelos, optimización de
hiperparámetros, evaluación crítica y comunicación técnica.

---

## 2. Dataset

| Elemento | Detalle |
|---|---|
| Competición | [Playground Series S5E12 — Diabetes Prediction Challenge](https://www.kaggle.com/competitions/playground-series-s5e12) |
| Origen | Dataset sintético generado con un modelo profundo a partir del *Diabetes Health Indicators Dataset* |
| `train.csv` | 700 000 filas (con etiqueta) |
| `test.csv` | 300 000 filas (sin etiqueta) |
| `sample_submission.csv` | 300 000 filas (`id`, `diagnosed_diabetes`) |
| Valores nulos | Ninguno en el conjunto de entrenamiento |
| Clave de fila | `id` — **no es una feature**, se excluye del modelado |

> ⚠️ Al ser datos sintéticos, las distribuciones son *parecidas pero no idénticas* a las del dataset
> original. Esto debe tenerse en cuenta al interpretar los resultados y se recogerá como limitación.

### 2.1. Obtención de los datos

En `data/raw/` se incluyen las copias comprimidas `train.zip` y `test.zip` (que `pandas.read_csv` puede leer directamente sin descomprimir), mientras que los CSV descomprimidos se excluyen en `.gitignore` por tamaño. Si se desea descargar los archivos originales desde Kaggle:

```bash
# Requiere tener configuradas las credenciales de Kaggle (~/.kaggle/kaggle.json)
kaggle competitions download -c playground-series-s5e12 -p data/raw/
unzip data/raw/playground-series-s5e12.zip -d data/raw/
```

Alternativa: descarga manual desde la pestaña *Data* de la competición.

### 2.2. Diccionario de variables

| Grupo | Variables |
|---|---|
| Identificador | `id` (excluir) |
| Demográficas | `gender`, `age`, `ethnicity`, `education_level`, `income_level`, `employment_status` |
| Antropométricas | `bmi`, `waist_to_hip_ratio` |
| Clínicas | `systolic_bp`, `diastolic_bp`, `heart_rate`, `cholesterol_total`, `hdl_cholesterol`, `ldl_cholesterol`, `triglycerides` |
| Estilo de vida | `alcohol_consumption_per_week`, `physical_activity_minutes_per_week`, `diet_score`, `sleep_hours_per_day`, `screen_time_hours_per_day`, `smoking_status` |
| Antecedentes | `family_history_diabetes`, `hypertension_history`, `cardiovascular_history` |
| Objetivo | `diagnosed_diabetes` |

---

## 3. Estructura del repositorio

```text
UE-Diabetes_Prediction/
├── data/
│   ├── raw/            # Datasets comprimidos (train.zip, test.zip); CSV crudos ignorados
│   └── processed/      # Plantillas y preprocesadores serializados (.joblib)
├── models/
│   └── xgb_final_model.joblib        # Modelo XGBoost final serializado
├── notebooks/
│   ├── 01_eda.ipynb                  # Análisis exploratorio y primeras hipótesis
│   ├── 02_preprocessing.ipynb        # Limpieza, transformaciones y pipelines sin fuga
│   ├── 03_logistic_regression.ipynb  # Modelo 1: Regresión Logística, optimización y evaluación
│   ├── 04_random_forest.ipynb        # Modelo 2: Random Forest, optimización y evaluación
│   ├── 05_xgboost.ipynb              # Modelo 3: XGBoost, optimización (Random + Optuna) y SHAP
│   └── 06_model_comparison.ipynb     # Comparativa global, bootstrap, calibración y ganancias
├── results/
│   ├── figures/        # Figuras exportadas (.png, 300 dpi) organizadas por etapa/algoritmo
│   │   ├── eda/
│   │   ├── logistic_regression/
│   │   ├── random_forest/
│   │   ├── xgboost/
│   │   └── comparison/
│   └── metrics/        # Tablas de resultados y métricas (.csv / .json) por algoritmo
│       ├── logistic_regression/
│       ├── random_forest/
│       ├── xgboost/
│       └── comparison/
├── informe/
│   ├── assets/logo_ue.png                    # Logo institucional Universidad Europea
│   ├── informe_tecnico.md                    # Documento maestro colaborativo del informe
│   ├── informe_tecnico.pdf                   # Informe técnico final consolidado (PDF)
│   ├── generar_pdf.py                        # Exportador a formato académico LaTeX/PDF y HTML
│   ├── README.md                             # Guía de edición y compilación del informe
│   └── seccion_regresion_logistica_yamid.pdf # Avance previo en PDF (Modelo 1)
├── README.md
├── requirements.txt
└── .gitignore          # Excluye CSV descomprimidos, entornos y outputs regenerables
```

**Convención de notebooks:** numerados en orden de ejecución, autocontenidos y ejecutables de arriba
a abajo. Toda figura o métrica que aparezca en el informe debe poder regenerarse desde ellos.

---

## 4. Fases del proyecto y estado

Checklist alineado con el alcance técnico mínimo de la actividad (apartados a–g del enunciado).

| # | Fase | Notebook | Artefactos en `results/` | Estado |
|---|---|---|---|---|
| a | Comprensión del problema, supuestos y riesgos | `README.md` / `01_eda.ipynb` | — | ✅ |
| b | EDA: estadísticos, distribuciones, correlaciones, outliers | `01_eda.ipynb` | `figures/eda/eda_*.png` | ✅ |
| c | Preprocesamiento: nulos, duplicados, escalado, codificación | `02_preprocessing.ipynb` | `data/processed/*.joblib` | ✅ |
| d | Modelo 1: Regresión Logística (selección, `GridSearchCV` y evaluación) | `03_logistic_regression.ipynb` | `metrics/logistic_regression/`, `figures/logistic_regression/` | ✅ |
| e | Modelo 2: Random Forest (selección, `RandomizedSearchCV` y evaluación) | `04_random_forest.ipynb` | `metrics/random_forest/`, `figures/random_forest/` | ✅ |
| f | Modelo 3: XGBoost y comparativa global | `05_xgboost.ipynb`, `06_model_comparison.ipynb` | `metrics/xgboost/`, `metrics/comparison/`, `figures/xgboost/`, `figures/comparison/` | ✅ |
| g | Informe técnico final consolidado (8–12 páginas) | `informe/informe_tecnico.md` | `informe/informe_tecnico.pdf` | ✅ |

### Supuestos y riesgos iniciales

- La relación entre variables clínicas (colesterol, triglicéridos, presión) y el diagnóstico debe ser
  fuerte; se comprobará en el EDA antes de asumirlo.
- Posible **desbalanceo** de clases: se revisará y se elegirán métricas robustas a ello.
- Riesgo de **fuga de información** si se incluye `id` o se construyen features con la etiqueta.
- Al ser datos sintéticos, un modelo muy ajustado al *train* puede no generalizar a población real:
  se vigilará el sobreajuste con validación cruzada y un *hold-out* independiente.

---

## 5. Metodología

1. **Análisis exploratorio (EDA):** estadísticos descriptivos, distribución del target, histogramas de
   variables numéricas, cardinalidad de categóricas, matriz de correlación, detección de outliers y
   primeras hipótesis.
2. **Preprocesamiento:** eliminación de `id`, tratamiento de duplicados e inconsistencias, imputación
   si procede, codificación de categóricas (*one-hot* o *ordinal* según cardinalidad) y escalado de
   numéricas. Cada decisión se justifica en el notebook y en el informe.
3. **Modelado:** comparativa de al menos un modelo visto en clase, con opción de ampliar a varios
   (p. ej. regresión logística como *baseline*, Random Forest, Gradient Boosting / LightGBM).
4. **Optimización:** búsqueda de hiperparámetros (`GridSearchCV` / `RandomizedSearchCV`) con
   **validación cruzada estratificada** y `roc_auc` como métrica de selección.
5. **Evaluación:** ROC-AUC en *hold-out*, curva ROC, matriz de confusión (con umbral justificado),
   *precision/recall/F1*, importancia de variables y análisis de errores.
6. **Conclusiones:** qué ha funcionado, limitaciones del enfoque y siguientes pasos.

**Opcional valorado:** uso combinado de un modelo no supervisado (p. ej. clustering K-Means) para
explorar segmentos de pacientes o crear una feature adicional, comparando su impacto en la métrica.

---

## 6. Protocolo experimental y reproducibilidad

- **Semilla global fija:** `RANDOM_STATE = 42` en todos los notebooks y modelos.
- **División:** *train/validation* estratificada (80/20) + validación cruzada estratificada de 3
  *folds* sobre el conjunto de entrenamiento; el *hold-out* se reserva para la evaluación final.
- **Sin fuga de datos:** los pasos de preprocesamiento se ajustan **solo** con el conjunto de
  entrenamiento (dentro de un `Pipeline` / `ColumnTransformer`).
- **Entorno:** Python 3.11+, dependencias fijadas en `requirements.txt`.
- **Ejecución:** cada notebook debe poder ejecutarse de principio a fin sin pasos manuales ocultos.

Instalación:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Dependencias previstas: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyter`,
`kaggle` (descarga de datos) y, opcionalmente, `lightgbm` / `xgboost`.

### 6.1. Ejecución del preprocesamiento en Google Colab

#### Acceso a los archivos

- [Carpeta compartida del proyecto en Google Drive](https://drive.google.com/drive/folders/15hfM_KzuzryzU2bG_y1fqtebxiBlJmjx?usp=sharing)
- [Conjunto de datos descargado (CSV) en Google Drive](https://drive.google.com/drive/folders/1sDP9r43YBZu-8j2RcDC51gKQh-qLwLQC?usp=sharing)

Los datos originales proceden del Diabetes Prediction Challenge de Kaggle.

### Preparación del entorno

Antes de ejecutar el notebook, coloca una copia de los siguientes archivos en tu Google Drive:

| Archivo | Ubicación dentro de UE_ML_Trabajo_Grupal |
|---|---|
| train.csv | data/raw/train.csv |
| test.csv | data/raw/test.csv |
| requirements_preprocessing.txt | requirements_preprocessing.txt |

El notebook utiliza esta ruta principal:

/content/drive/MyDrive/UE_ML_Trabajo_Grupal/

Si se utiliza otra ubicación, deben adaptarse las rutas de carga, instalación de dependencias, registro de versiones y guardado.

### Ejecución

1. Abrir notebooks/02_preprocessing.ipynb en Google Colab.
2. Ejecutar la celda que monta Google Drive y autorizar el acceso.
3. Ejecutar la instalación de requirements_preprocessing.txt.
4. Ejecutar las demás celdas en orden, de arriba hacia abajo.
5. Comprobar que la ejecución finaliza sin errores.

### Archivos generados

| Archivo | Finalidad |
|---|---|
| results/preprocessor.joblib | Preprocesador escalado, ajustado con el entrenamiento del hold-out. |
| results/preprocessors_cv.joblib | Plantillas sin ajustar de logística y árboles para los pipelines de modelado. |

Los identificadores del test se conservan en test_ids, respetando el orden de X_test.

### Integración con modelado

Para validación cruzada se deben utilizar X_train sin transformar y y_train, incorporando la plantilla correspondiente al Pipeline del modelo.

Las matrices X_train_proc, X_val_proc y X_test_proc corresponden a la configuración escalada del hold-out.
---

## 7. Resultados

> Sección a completar a medida que avance el proyecto. Todas las cifras deben poder regenerarse desde
> los notebooks y coincidir con las del informe PDF.

### 7.1. Comparativa de modelos

| Modelo | ROC-AUC CV (media) | ROC-AUC hold-out | Tiempo ajuste final | Notas |
|---|---|---|---|---|
| Regresión Logística (Baseline `C=1.0, None`) | `0.6943` | `0.6947` | `~2.3 s / fold` | Sin sobreajuste (`gap 0.01 pp`) |
| Regresión Logística (`C2`: `C=0.01, balanced`) | `0.6944` | `0.6948` | `2.5 s` | Lineal interpretable (`PR-AUC 0.7895`, `Brier 0.2211`) |
| Random Forest (`C18`: `100` árb., `depth=12`) | `0.7034` | `0.7042` | `43.5 s` | Captura no linealidades (`PR-AUC 0.7950`, `Brier 0.2065`) |
| XGBoost (Optuna, ensayo 37: `2.794` árb., `depth=3`) | `0.7276` | **`0.7283`** | `10.1 s` (GPU) | Mejor modelo (`PR-AUC 0.8122`, `Brier 0.1996`, `gap 1.07 pp`) |

*Nota:* los tiempos de ajuste final de los tres modelos seleccionados provienen de `results/metrics/comparison/model_comparison_holdout.csv`; XGBoost se entrenó en GPU y los otros dos en CPU.

### 7.2. Hallazgos principales

- **Mejor modelo:** **XGBoost** alcanza el mayor ROC-AUC en *hold-out* (`0.7283`), superando de forma estadísticamente significativa (*bootstrap* pareado, 1.000 remuestreos) a Random Forest en `+2.41 pp` (IC 95 %: `2.28–2.55`) y a Regresión Logística en `+3.36 pp` (IC 95 %: `3.19–3.51`). También obtiene el mejor PR-AUC (`0.8122`), KS (`33.05 %`) y Brier score (`0.1996`).
- **Variables más predictivas:** `family_history_diabetes` (`OR = 4.79` en logística; `20.9 %` SHAP en XGBoost), `physical_activity_minutes_per_week` (`OR = 0.69`, principal factor protector; `23.7 %` SHAP en XGBoost) y `age` (`OR = 1.37`; `14.3 %` SHAP), seguidas de triglicéridos (`7.2 %`), IMC (`4.3 %`) y perfil lipídico.
- **Decisiones de preprocesamiento con mayor impacto:** separación de plantillas con `StandardScaler` para regresión logística y sin escalado para árboles dentro de `Pipeline` (cero *data leakage*), `OneHotEncoder(drop='first')` y regularización L2 frente a pares colineales (`cholesterol_total`–`ldl_cholesterol` y `bmi`–`waist_to_hip_ratio`).
- **Errores más frecuentes del modelo:** falsos negativos concentrados en pacientes jóvenes, físicamente activos y sin antecedentes familiares cuyas mediciones clínicas se solapan con el grupo sin diabetes; falsos positivos en adultos mayores con factores metabólicos elevados aún sin diagnóstico registrado.

### 7.3. Submission

| Fichero | Descripción | Estado |
|---|---|---|
| `results/submission.csv` | Predicciones de probabilidad sobre `test.csv` | ⬜ |

---

## 8. Equipo y reparto de tareas

| Miembro | Rol principal | Tareas asignadas |
|---|---|---|
| Maria Fernanda Ibarra Morera | Análisis y comprensión del problema y EDA | `notebooks/01_eda.ipynb`, figuras exploratorias y secciones 1–2 del informe |
| Dalliana Ausdrey Saldarriaga Serna | Preprocesamiento | `notebooks/02_preprocessing.ipynb`, `data/processed/*.joblib` y sección 3 |
| Yamid Restrepo Caballero | Modelo 1: Regresión Logística | `notebooks/03_logistic_regression.ipynb`, `results/*/logistic_regression/` y secciones 4.1 y 5.1 |
| Marian Jose Villalobos Quiros | Modelo 2: Random Forest | `notebooks/04_random_forest.ipynb`, `results/*/random_forest/` y secciones 4.2 y 5.2 |
| Javier Fernando Aguilar Gramajo | Modelo 3: XGBoost y comparativa final | `notebooks/05_xgboost.ipynb`, `notebooks/06_model_comparison.ipynb`, `results/*/xgboost/`, `results/*/comparison/` y secciones 4.3, 5.3 y 5.4 |

> El reparto definitivo debe reflejarse también en el informe PDF (apartado 7).

---

## 9. Entregables

| Entregable | Formato | Estado |
|---|---|---|
| Repositorio de código público | GitHub (enlace en el informe) | ✅ |
| Informe técnico (8–12 páginas, sin código, con referencias a este repo) | PDF | ✅ |
| Código ejecutable y ordenado, con semillas fijas | Repositorio / ZIP | ✅ |
| Subida a Canvas antes de la fecha límite | — | ⬜ |

**Contenido mínimo del informe:** introducción y contexto · descripción del dataset · metodología ·
modelos y justificación · resultados y evaluación · conclusiones · reparto de tareas.

---

## 10. Convenciones de trabajo

- Ramas por tarea (`eda`, `preprocessing`, `modeling`, `evaluation`) y *pull request* hacia `main`.
- Mensajes de commit en imperativo y en español (p. ej. `Añade EDA inicial de variables clínicas`).
- No subir datos crudos ni entornos virtuales al repositorio.
- Toda figura del informe se exporta a `results/figures/` con nombre descriptivo.
