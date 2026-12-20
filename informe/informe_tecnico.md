# Predicción Probabilística del Diagnóstico de Diabetes
### Solución de Machine Learning sobre el *Diabetes Prediction Challenge* (Kaggle Playground Series S5E12)

---

**Universidad Europea**  
**Máster Universitario en Inteligencia Artificial**

- **Asignatura:** Machine Learning - Aprendizaje Supervisado, No supervisado y Reforzado
- **Módulo:** Unidad 4. Aprendizaje por refuerzo
- **Actividad 1:** ML Challenge
- **Profesor:** Jorge López Fresco
- **Fecha de entrega:** 22 de diciembre de 2026
- **Repositorio público del proyecto:** https://github.com/yamid-rc/UE-Diabetes_Prediction

**Integrantes del equipo:**
- Maria Fernanda Ibarra Morera
- Dalliana Ausdrey Saldarriaga Serna
- Yamid Restrepo Caballero
- Marian Jose Villalobos Quiros
- Javier Fernando Aguilar Gramajo

---

## 1. Introducción y contexto del problema

El presente caso de estudio tiene como objetivo el desarrollo y evaluación de diferentes modelos de Machine Learning para determinar cuál es la probabilidad de que un paciente sea diagnosticado con diabetes. El análisis utiliza los datos provistos por Kaggle (2025) como parte de su Diabetes Prediction Challenge.
El dataset está construido a partir de datos sintéticos, con un total de 1 millón de registros, donde 700 000 corresponden a datos de entrenamiento y 300 000  a datos de prueba. Las variables predictoras corresponden a información clínica de pacientes, antecedentes de salud familiar, información socioeconómica y demográfica (edad, género, etnia), así como datos respecto al estilo de vida de las personas, como por ejemplo la cantidad de horas de sueño por día, nivel de actividad física por semana, tiempo en pantallas, entre otros. La variable objetivo es el diagnóstico de diabetes (falso o verdadero).
La estructura del análisis se compone primeramente de la comprensión de los datos mediante la exploración con estadística descriptiva, análisis de distribuciones, identificación de valores atípicos, categorización de las variables y la identificación de cuál es el balance de las clases. Seguidamente se realiza el preprocesamiento, donde los datos se transforman y preparan para su utilización en los modelos de Machine Learning. Los modelos que se desarrollan son la regresión logística, Random Forest y XG Boost. Estos se consideran adecuados para el tipo de datos del estudio de diabetes, ya que forman parte de los algoritmos de aprendizaje supervisado de clasificación binaria. Se evalúan 3 modelos con el fin de comparar su capacidad predictiva, consumo de recursos computacionales, complejidad, riesgo de ajuste deficiente o sobreajuste, entre otros, para determinar cuál brinda mejores resultados para el caso propuesto.

---

## 2. Descripción del dataset y análisis exploratorio (EDA)

### 2.1. Caracterización y calidad del dataset

El análisis exploratorio, desarrollado en `notebooks/01_eda.ipynb`, comprende la caracterización estructural, la evaluación de calidad y el estudio de las distribuciones y asociaciones de los datos originales. El dataset contiene **700.000 registros de entrenamiento (26 columnas)** y **300.000 de prueba (25 columnas)**, con 24 predictores comunes, un identificador único (`id`) y la variable objetivo binaria `diagnosed_diabetes`, disponible únicamente en entrenamiento.

Los predictores se clasificaron semánticamente en 15 variables cuantitativas (edad, estilo de vida, indicadores antropométricos, cardiovasculares y lipídicos), 4 nominales (género, etnia, tabaquismo y situación laboral), 2 ordinales (nivel educativo e ingresos) y 3 binarias (antecedentes familiares de diabetes, hipertensión y enfermedad cardiovascular).

No se detectaron valores faltantes ni registros duplicados dentro de cada conjunto. Sin embargo, se identificaron inconsistencias fisiológicas puntuales: 70 registros de entrenamiento (0,01 %) y 48 de prueba con presión sistólica menor o igual a la diastólica, además de 2 registros de prueba con LDL superior al colesterol total. Estas observaciones se documentaron sin modificar los datos.

### 2.2. Análisis univariado y variable objetivo

La clase positiva representa el **62,33 %** (436.307 registros) y la negativa el **37,67 %** (263.693 registros), con una razón de 1,65:1. Este desbalance moderado implica que un clasificador mayoritario alcanzaría una exactitud del 62,33 % sin capacidad discriminativa, lo que justifica considerar métricas como ROC-AUC y particiones estratificadas.

Trece de las 15 variables cuantitativas presentan asimetría absoluta inferior a 0,2. Destaca la actividad física semanal, con asimetría positiva elevada (2,81), media de 80,23 minutos y mediana de 71 minutos. El consumo semanal de alcohol presenta asimetría moderada (0,93). En las variables categóricas se identificaron grupos de baja representación, como `Other` en género (0,53 %). Los antecedentes familiares de diabetes, hipertensión y enfermedad cardiovascular están presentes en el 14,94 %, 18,20 % y 3,03 % de los registros, respectivamente.

### 2.3. Análisis bivariado y correlaciones

La comparación descriptiva según el diagnóstico muestra que el grupo con diabetes presenta mayor edad media (51,82 frente a 47,94 años), menor actividad física semanal (73,47 frente a 91,41 minutos) y mayor IMC (26,11 frente a 25,49). También registra valores medios superiores de presión arterial, colesterol total, LDL y triglicéridos, mientras que la puntuación de dieta y el HDL son inferiores. El considerable solapamiento entre distribuciones sugiere la necesidad de evaluar conjuntamente múltiples predictores.

Se analizaron 105 pares de variables cuantitativas mediante los coeficientes de Pearson y Spearman. Las asociaciones más elevadas corresponden a colesterol total–LDL ($r=0,8059$; $\rho=0,8053$) e IMC–relación cintura-cadera ($r=0,7572$; $\rho=0,7414$). La concordancia entre ambos métodos señala posibles redundancias que deberán evaluarse según la sensibilidad de cada modelo a la multicolinealidad.

![Matriz de correlación de Pearson](../results/figures/eda/eda_pearson_correlation.png)

*Figura EDA-1. Correlaciones lineales entre predictores cuantitativos. Fuente: elaboración propia.*

### 2.4. Valores atípicos y principales hallazgos

Mediante el criterio de 1,5 veces el rango intercuartílico (IQR), se identificaron **74.111 observaciones (10,59 %)** con al menos un valor atípico. La actividad física semanal concentra el mayor porcentaje (4,78 %), seguida de los triglicéridos (1,29 %); las restantes 13 variables presentan porcentajes inferiores al 1 %. La condición de atípico estadístico no implica necesariamente un error de medición.

En conjunto, el EDA evidencia una elevada completitud, diferencias entre clases, asimetrías puntuales y asociaciones relevantes entre predictores. Estos hallazgos orientan el preprocesamiento y la evaluación de modelos, sin establecer causalidad ni relevancia predictiva definitiva. Dado el carácter sintético del dataset, los resultados no permiten inferir prevalencia real ni generalización clínica. Durante esta etapa se conservaron íntegramente los datos originales, sin imputaciones, transformaciones ni eliminación de registros.


---


## 3. Metodología seguida y preprocesamiento

| **560.000** | **140.000** | **3 Folds** | **24 → 31** |
| :---: | :---: | :---: | :---: |
| **Train (80 %)**<br>*Partición estratificada (`seed = 42`)* | **Hold-out (20 %)**<br>*Reservado hasta evaluación final* | **Stratified CV**<br>*Ajuste sin fuga de información* | **Predictores finales**<br>*0 nulos tras transformación* |


Para garantizar una comparativa rigurosa, reproducible y libre de sesgos entre las tres familias algorítmicas evaluadas, se definió un protocolo común de limpieza, partición y transformación implementado íntegramente en `notebooks/02_preprocessing.ipynb`. El principio rector del flujo es la prevención estricta de la fuga de información (*data leakage*): ningún estadístico derivado de los datos (medias, desviaciones típicas o mapas de categorías) se calcula sobre el conjunto completo, sino exclusivamente dentro del subconjunto de entrenamiento de cada partición mediante objetos `Pipeline`.

### 3.1. Limpieza estructural y verificación de integridad

A partir de los hallazgos del EDA sobre las `700.000` observaciones de entrenamiento (`26` columnas) y `300.000` de prueba (`25` columnas), se ejecutaron controles previos a la partición sin alterar distribuciones estadísticas:

- **Integridad y consistencia de categorías:** Se ratificó la ausencia total de valores nulos (`0,0 %` en *train* y *test*) y de registros duplicados (`0` filas), así como la correspondencia exacta de dominios categóricos entre entrenamiento y prueba, descartando la aparición de categorías no vistas en inferencia.
- **Exclusión de `id` y tipado del objetivo:** Se eliminó la variable `id` (`700.000` valores únicos) por ser un identificador arbitrario sin capacidad predictiva cuyo mantenimiento favorecería la memorización. Asimismo, la variable objetivo `diagnosed_diabetes` se convirtió de `float64` a entero binario (`int`).
- **Conservación de señal clínica:** Dado que las variables numéricas presentan rangos fisiológicos plausibles y los valores extremos detectados responden a perfiles metabólicos reales, no se aplicaron eliminaciones de registros ni imputaciones artificiales.
- En cuanto a las 70 observaciones con presión sistólica $\le$ diastólica identificadas en el EDA (0,01 % del conjunto de entrenamiento), se decidió conservarlas sin alterarlas para preservar la distribución original del challenge sintético, dado que su peso residual no distorsiona los estimadores globales ni la partición estratificada.

### 3.2. Partición estratificada y esquema de validación cruzada

Con el fin de asegurar reproducibilidad exacta entre todos los integrantes del equipo, todas las operaciones aleatorias se fijaron mediante la semilla global `RANDOM_STATE = 42`:

1. **División *train / hold-out* (`80/20` estratificada):** Tras separar la variable objetivo y descartar `id`, los `700.000` registros se dividieron en **`560.000` observaciones de entrenamiento (`X_train`)** y **`140.000` observaciones de prueba interna (`X_val`)**. La estratificación preserva exactamente el desbalance moderado original (`62,33 %` positivos frente a `37,67 %` negativos; razón `1,65:1`) en ambas particiones. El *hold-out* permanece completamente aislado hasta la evaluación definitiva de los modelos seleccionados.
2. **Validación cruzada estratificada (`3-Fold Stratified CV`):** Sobre `X_train` se estableció un esquema común de `3` particiones estratificadas para la selección de modelos y optimización de hiperparámetros. Frente al elevado volumen muestral (`560.000` registros), tres *folds* proporcionan estimaciones estables del desempeño fuera de muestra (varianza entre *folds* despreciable) y controlan el sobreajuste sin penalizar el tiempo de cómputo en ensambles de árboles.

### 3.3. Plantillas diferenciadas de preprocesamiento (`preprocessors_cv.joblib`)

Debido a que los modelos lineales y los algoritmos basados en árboles presentan sensibilidades distintas ante la escala numérica y la colinealidad, se diseñaron y serializaron dos plantillas diferenciadas en `data/processed/preprocessors_cv.joblib`: `preprocessors_cv['logistica']` y `preprocessors_cv['arboles']`. Ambas transforman los **`24` predictores originales** en un espacio unificado de **`31` características** (Tabla A), integrándose dentro de los *pipelines* de cada modelo para ejecutar `fit` únicamente sobre entrenamiento y `transform` sobre validación y prueba.

| Grupo y prefijo | Variables originales (n.º) | Plantilla `logistica` | Plantilla `arboles` | Salida y justificación técnica |
|---|---|---|---|---|
| **Cuantitativas** (`num__`) | `age`, `alcohol_consumption_per_week`, `physical_activity_minutes_per_week`, `diet_score`, `sleep_hours_per_day`, `screen_time_hours_per_day`, `bmi`, `waist_to_hip_ratio`, `systolic_bp`, `diastolic_bp`, `heart_rate`, `cholesterol_total`, `hdl_cholesterol`, `ldl_cholesterol`, `triglycerides` (**15**) | `StandardScaler` | Escala original (*sin escalado*) | **15 columnas.** La estandarización ($\mu=0, \sigma=1$) evita que la penalización L2 y el optimizador `L-BFGS` se sesguen hacia variables de mayor magnitud. Los árboles son invariantes a transformaciones monótonas y conservan umbrales directamente interpretables. |
| **Nominales** (`nom__`) | `gender` (3), `ethnicity` (5), `employment_status` (4), `smoking_status` (3) (**4**) | `OneHotEncoder(drop='first')` | `OneHotEncoder(drop='first')` | **11 columnas.** Evita introducir órdenes artificiales y descarta una categoría base por variable (`Female`, `Asian`, `Employed`, `Current`) para prevenir multicolinealidad exacta con el intercepto en regresión logística. |
| **Ordinales** (`ord__`) | `education_level` (4 niveles: *No formal* → *Postgraduate*) e `income_level` (5 niveles: *Low* → *High*) (**2**) | `OrdinalEncoder` jerárquico | `OrdinalEncoder` jerárquico | **2 columnas.** Codifica explícitamente la jerarquía socioeconómica y educativa natural sin expandir innecesariamente la dimensionalidad. |
| **Binarias** (`bin__`) | `family_history_diabetes`, `hypertension_history`, `cardiovascular_history` (**3**) | `passthrough` | `passthrough` | **3 columnas.** Ya codificadas en formato numérico `0/1`, se preservan intactas evitando transformaciones redundantes. |

*Tabla A. Esquema de transformación de variables en las plantillas diferenciadas (`data/processed/preprocessors_cv.joblib` y `notebooks/02_preprocessing.ipynb`).*

Tras verificar la aplicación del preprocesador ajustado exclusivamente sobre `X_train`, se confirmó consistencia dimensional y ausencia total de valores faltantes en las tres matrices resultantes: **`X_train_proc` `(560.000, 31)`**, **`X_val_proc` `(140.000, 31)`** y **`X_test_proc` `(300.000, 31)`** (`0` nulos en todas ellas). Esta estandarización garantiza que las diferencias de desempeño reportadas en las secciones 4 y 5 respondan exclusivamente a la capacidad inductiva de cada algoritmo y no a discrepancias en la preparación de los datos.


---

## 4. Modelos utilizados, optimización y justificación

Para contrastar distintas familias algorítmicas sobre las mismas particiones estratificadas, se evaluaron tres modelos supervisados: **Regresión Logística** (referencia lineal interpretable), **Random Forest** (*bagging* de árboles) y **XGBoost** (*gradient boosting*).

### 4.1. Modelo 1: Regresión Logística (Yamid Restrepo Caballero)

La Regresión Logística se adoptó como modelo base probabilístico e interpretable por dos razones: primero, optimiza directamente la pérdida logarítmica (*log-loss*) mediante la función sigmoide sobre una combinación lineal en escala *log-odds*, entregando probabilidades bien calibradas para competir en **ROC-AUC**; segundo, permite cuantificar el signo y la magnitud de cada variable para medir cuánto aportan después las relaciones no lineales de los árboles. Su desarrollo (`notebooks/03_logistic_regression.ipynb`) integra la plantilla `preprocessors_cv['logistica']` en un `Pipeline` ajustado dentro de cada partición: aplica `StandardScaler` a las 15 variables cuantitativas (indispensable para que la penalización L2 no castigue de forma desigual rangos dispares y para acelerar el optimizador `L-BFGS`) y `OneHotEncoder(drop='first')` para evitar colinealidad exacta con el intercepto, conformando 31 predictores.

Partiendo de un *baseline* (`C = 1,0`, `class_weight = None`) evaluado con validación cruzada estratificada de 3 particiones, se ejecutó una búsqueda exhaustiva con `GridSearchCV` sobre 8 configuraciones (24 ajustes en `32,5` s; detalle completo en `results/metrics/logistic_regression/lr_hyperparameter_search.csv` y `results/figures/logistic_regression/lr_cv_roc_auc_comparison.png`). Se exploraron **`C` (`0,01`, `0,1`, `1`, `10`)** para estabilizar mediante regularización L2 la varianza inducida por los pares colineales detectados en el EDA, y **`class_weight` (`None`, `'balanced'`)** para evaluar empíricamente la compensación del desbalance moderado (`62,33 % / 37,67 %`). Las 8 variantes presentaron mínima variación entre *folds* ($\sigma \approx 0,00039$) y brecha de generalización casi nula (`0,012` pp), descartando sobreajuste dada la proporción de `560.000` filas frente a 32 parámetros. Se seleccionó **`C2` (`C = 0,01`, `class_weight = 'balanced'`)** por obtener el mayor ROC-AUC promedio en validación (`69,44 %`). Aunque el balanceo desplaza el intercepto a `-0,0839` y bajo el corte fijo `0,50` prioriza precisión (`75,35 %`) sobre sensibilidad (`59,65 %`), se comprobó en validación cruzada que ajustar el umbral a `0,38` restablece un F1 de `76,34 %` y sensibilidad `> 87 %`; se mantiene `0,50` en la evaluación final para conservar comparabilidad estricta entre modelos.

---

### 4.2. Modelo 2: Random Forest (Marian Jose Villalobos Quiros)
Random Forest: es parte de la familia de los modelos de clasificación y regresión (CART). De acuerdo con Rigatti (2017), los modelos CART son directos, no paramétricos (no asume que los datos provienen de una distribución definida) y se pueden utilizar ya sea en clasificación (como por ejemplo determinar si alguien tiene cáncer según la edad u otras variables) o en regresión (determinar la probabilidad de que alguien tenga cáncer). Este modelo captura la complejidad de múltiples variables como lo son los datos clínicos, demográficos y de estilo de vida; y puede identificar cuáles variables contribuyen más al resultado de la variable objetivo.

---

### 4.3. Modelo 3: XGBoost (Javier Fernando Aguilar Gramajo)

> **[Pendiente de integrar — Responsable: Javier Fernando Aguilar Gramajo | Extensión sugerida: ~0,8 páginas]**  
> Justificar *gradient boosting*, resumir el espacio explorado en `RandomizedSearchCV`, el control de sobreajuste y los hiperparámetros elegidos en `notebooks/05_xgboost.ipynb`.

---

## 5. Resultados y evaluación

### 5.1. Evaluación e interpretación — Regresión Logística (Yamid Restrepo Caballero)

:::kpi
69,48 % | ROC-AUC Hold-out | Consistente con CV (69,44 %)
78,95 % | PR-AUC Hold-out | +16,6 pp vs. prevalencia base
4,79× | OR Hist. Familiar | Principal factor de riesgo
0,69× | OR Activ. Física | Principal factor protector
:::

Reentrenada la configuración **`C2`** sobre todo `X_train`, se evaluó en los `140.000` registros reservados del *hold-out* (`X_val`). La Tabla 1 confirma una concordancia casi exacta entre validación cruzada y prueba interna (diferencias `< 0,07` pp), alcanzando un **ROC-AUC de `69,48 %`** y un **PR-AUC de `78,95 %`** (frente al `62,33 %` de prevalencia base; curva en `results/figures/logistic_regression/lr_holdout_pr_curve.png`). Con umbral `0,50` (Figura 1, derecha), el modelo acierta `35.790` verdaderos negativos (`67,86 %` de especificidad) y `52.004` verdaderos positivos, con `16.949` falsos positivos y `35.257` falsos negativos.

| Configuración / Partición | ROC-AUC (%) | Precision (%) | Recall (%) | F1-score (%) | Accuracy (%) | Gap CV (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`C=1,0`, `None`) — Hold-out | 69,47 | 68,23 | 86,35 | 76,23 | 66,43 | 0,013 |
| Seleccionada `C2` (`C=0,01`, `balanced`) — CV (3 folds) | 69,44 | 75,35 | 59,65 | 66,59 | 62,69 | 0,012 |
| **Seleccionada `C2` (`C=0,01`, `balanced`) — Hold-out** | **69,48** | **75,42** | **59,60** | **66,58** | **62,71** | **—** |

*Tabla 1. Desempeño de Regresión Logística en validación cruzada y prueba reservada (`results/metrics/logistic_regression/lr_holdout_evaluation.csv`).*

| Curva ROC en Hold-out | Matriz de confusión en Hold-out |
|---|---|
| ![Curva ROC Regresión Logística](../results/figures/logistic_regression/lr_holdout_roc_curve.png) | ![Matriz de confusión Regresión Logística](../results/figures/logistic_regression/lr_holdout_confusion_matrix.png) |

*Figura 1. Curva ROC y matriz de confusión del modelo `C2` en hold-out (`results/figures/logistic_regression/`).*

La inspección de coeficientes $\beta$ y *Odds Ratios* ($e^\beta$, Figura 2 y `lr_coefficients_odds_ratios.csv`) aporta hallazgos clínicos que los árboles no explicitan: **(1)** `family_history_diabetes` es el predictor dominante ($\beta = +1,566$, **`OR = 4,79`**, multiplicando casi por cinco los momios de diagnóstico); **(2)** `physical_activity_minutes_per_week` se confirma como el **principal factor protector** ($\beta = -0,372$, **`OR = 0,69`**, `-31,0 %` en los momios por cada $\approx 51,2$ min/sem adicionales), acompañado por `diet_score` (`OR = 0,93`) y `hdl_cholesterol` (`OR = 0,94`); **(3)** la edad (`OR = 1,37`), el antecedente cardiovascular (`OR = 1,15`), los triglicéridos (`OR = 1,12`), el IMC (`OR = 1,10`) y el LDL (`OR = 1,05`) incrementan el riesgo; y **(4)** ante la colinealidad del EDA, la regularización `C = 0,01` concentra la señal antropométrica en `bmi` anulando a `waist_to_hip_ratio` (`OR = 1,00`) y reparte con estabilidad el peso lipídico entre `ldl_cholesterol` y `cholesterol_total`.

![Top 15 coeficientes y Odds Ratios en Regresión Logística](../results/figures/logistic_regression/lr_coefficients_odds_ratios.png)
*Figura 2. Top 15 variables por magnitud de efecto ($\beta$ y Odds Ratio) en Regresión Logística (`lr_coefficients_odds_ratios.png`).*

Finalmente, el análisis de errores (`results/metrics/logistic_regression/lr_error_analysis.csv` y `lr_error_analysis_profiles.png`) muestra que los **falsos negativos (`35.257`)** ocurren en pacientes con diabetes casi sin historial familiar (`0,47 %` frente a `34,69 %` en verdaderos positivos), más jóvenes (`45,4` años), activos (`89,5` min/sem) y con menor IMC (`25,18`), cuyas mediciones se solapan con los sanos (probabilidad media `0,40`). Los **falsos positivos (`16.949`)** corresponden a adultos mayores (`55,8` años), más sedentarios (`64,4` min/sem), con triglicéridos altos (`129,3` mg/dL) y `15,75 %` de antecedente familiar (probabilidad media `0,61`), perfiles con riesgo metabólico real.

---

### 5.2. Evaluación detallada — Random Forest (Marian Jose Villalobos Quiros)

El dataset se divide en un 56% entrenamiento, un 30% para test y un 14% para hold-out (evaluación final independiente). El modelo de Random Forest se construye con una línea base o baseline de 100 árboles que corresponde al valor predeterminado de scikit-learn. Se limita la profundidad de los árboles a un máximo de 10 y se realiza validación cruzada de 3 folds sobre los datos de entrenamiento; esto con el fin de reducir la complejidad y controlar el consumo de recursos computacionales.
El modelo Random Forest inicial presenta un ROC-AUC de entrenamiento del 71.59%, con una diferencia reducida con la media de validación (1.86%). Un recall del 90.31% en validación resalta la capacidad para identificar casos positivos de diabetes; no obstante, el ROC-AUC de validación del 69.73% evidencia que hay margen de mejora en la capacidad para discriminar entre resultados de diagnóstico (resultado de diabetes falso vs verdadero), lo que justifica la optimización de hiperparámetros. Para dicha optimización, se aplica RandomizedSearchCV para 10 configuraciones diferentes reduciendo el número máximo de árboles y limitando la profundidad, esto considerando el número de instancias de entrenamiento y los recursos computacionales disponibles. De acuerdo con Bergstra y Bengio (2012), cuando se compara RandomizedSearchCV frente a un método exhaustivo como GridSearchCV, la búsqueda aleatoria resulta ser más eficiente en la optimización de los hiperparámetros. En la siguiente figura se muestran los hiperparámetros y los valores candidatos utilizados:

<p align="center">
  <img src="/results/figures/random_forest/rf_Hiperametros_RandomizedSearch.png" width="600">
  <br>
  <em>Figura 3. Hiperparámetros para RandomizedSearchCV. Fuente: generada con ChatGPT.</em>
</p>

El espacio de búsqueda tiene entonces 2x3x3x3x3x2 = 324 combinaciones posibles.
Los resultados obtenidos muestran que las desviaciones estándar son pequeñas, lo que significa que hay mayor consistencia en el rendimiento de las configuraciones entre folds o particiones de validación cruzada. Se infiere además que la configuración C10 es la que presenta el mayor ROC-AUC de validación con respecto al baseline (70.41% vs 69.73%). No obstante, al comparar los resultados de entrenamiento y validación, C10 muestra una baja en el rendimiento en validación y un mayor gap de generalización, lo cual podría ser señal de sobreajuste. Dicho resultado también evidencia que la búsqueda de hiperparámetros con RandomizedSearchCV tuvo un impacto reducido en el ROC-AUC. 
Considerando las señales de sobreajuste para C10 y que la configuración C9 reduce considerablemente el gap de generalización sin sacrificar el ROC-AUC, se realiza una segunda optimización donde se reduce el espacio de búsqueda a 72 combinaciones, manteniendo el número de árboles en 100 y explorando los otros hiperparámetros que influencian la complejidad del modelo. Esto con el fin de identificar una configuración que mejore las señales de sobreajuste sin sacrificar el rendimiento. Los resultados de esta segunda optimización permitieron identificar que la configuración C18 obtuvo un ROC-AUC de validación del 70,34 % (apenas 0,07 puntos porcentuales menos que el mejor resultado de la primera búsqueda); sin embargo, logró reducir la brecha de generalización en un 75,35 % respecto a C10. Por tanto, se elige C18 como modelo definitivo.
Posteriormente se procede a evaluar la configuración elegida (C18) con los datos de hold-out. Se mantuvo el umbral de clasificación predeterminado de 0,5 con el propósito de establecer condiciones homogéneas de evaluación entre los modelos. Los resultados aportan evidencia favorable de la capacidad de generalización de C18 y respaldan la regularización aplicada durante la segunda optimización de hiperparámetros. No obstante, el área bajo la curva del ROC-AUC de 70,42 % evidencia una capacidad discriminativa moderada pero superior a la de un clasificador aleatorio (50%). 
La matriz de confusión evidencia que Random Forest C18 presenta una mayor capacidad para identificar casos positivos de diabetes que casos negativos, alcanzando una sensibilidad del 86,10 % frente a una especificidad del 35,49 %.

<p align="center">
  <img src="/results/figures/random_forest/rf_holdout_confusion_matrix.png" width="600">
  <br>
  <em>Figura 4. Matriz de confusión del modelo final de Random Forest. Fuente: elaboración propia.</em>
</p>

Aunque el modelo consigue detectar una proporción elevada de los casos verdaderos positivos, presenta una tasa considerable de falsos positivos del 64,51 %. Estos resultados reflejan un desequilibrio en el rendimiento por clase y las limitaciones del modelo para distinguir correctamente a las personas sin diabetes. 
A partir del análisis de feature importance, se deduce que el historial familiar de diabetes, el nivel de actividad física, la edad, el índice de masa corporal y los triglicéridos son las variables con mayor influencia. El análisis de estas variables muestra que los falsos positivos comparten un perfil similar con los verdaderos positivos, mientras que los falsos negativos se asemejan a los verdaderos negativos. Esto sugiere que el modelo tiene dificultades para distinguir clases diferentes que tienen características similares.

---

### 5.3. Evaluación detallada — XGBoost (Javier Fernando Aguilar Gramajo)

> **[Pendiente de integrar — Responsable: Javier Fernando Aguilar Gramajo | Extensión sugerida: ~1,0 página]**  
> Presentar métricas en *hold-out*, importancia de variables, figuras principales y análisis de errores desde `results/metrics/xgboost/` y `results/figures/xgboost/`.

---

### 5.4. Comparativa global de modelos

> **[A consolidar al cierre — Responsable: Javier Fernando Aguilar Gramajo | Extensión sugerida: ~0,75 páginas]**  
> Completar la fila de XGBoost y comentar la comparación global de curvas, métricas y tiempos.

| Modelo | Configuración final | ROC-AUC Base CV (%) | ROC-AUC Final CV (%) | ROC-AUC Hold-out (%) | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) | Tiempo ajuste |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Regresión Logística** (Base) | `C=1,0`, `None` | 69,43 | 69,43 | 69,47 | 68,23 | 86,35 | 76,23 | 66,43 | ~2,3 s / fold |
| **Regresión Logística** (`C2`) | `C=0,01`, `balanced` | 69,43 | 69,44 | **69,48** | 75,42 | 59,60 | 66,58 | 62,71 | 32,5 s (24 fits) |
| **Random Forest** (`C18`) | `100` árb., `depth=12`, `leaf=20`, `feat=0,5` | 69,73 | 70,34 | **70,42** | 68,83 | 86,10 | 76,50 | *(completar)* | ~139 s / fold |
| **XGBoost** *(pendiente)* | *(pendiente)* | — | — | — | — | — | — | — | — |

*Tabla 2. Comparativa global de modelos bajo el protocolo común (umbral `0,50`).*

---

## 6. Conclusiones, limitaciones y siguientes pasos

> **[Síntesis grupal a revisar al cierre | Extensión sugerida: ~0,8 páginas]**  
> *Puntos base ya aportados desde el Modelo 1 y su contraste inicial con Random Forest:*

- **Qué ha funcionado:** El protocolo común con `Pipeline` diferenciados evitó fugas de datos (diferencias CV vs. *hold-out* `< 0,1` pp). La Regresión Logística alcanzó **`69,48 %` de ROC-AUC** en segundos —a solo `0,94` pp del Random Forest (`70,42 %`)—, demostrando que la señal predominante del problema es aditiva y aportando interpretación directa vía *Odds Ratios* (`OR = 4,79` en historial familiar; `OR = 0,69` en actividad física), mientras los árboles capturan no linealidades adicionales.
- **Limitaciones:** Fuerte solapamiento clínico en diabéticos jóvenes sin antecedentes familiares; frontera lineal sin interacciones automáticas ni transformación de asimetrías en Regresión Logística; sensibilidad del corte `0,50` ante `class_weight='balanced'`; y carácter sintético del dataset (no extrapolable como validación clínica).
- **Siguientes pasos:** Incorporar transformaciones logarítmicas (`physical_activity_minutes_per_week`), ratios lipídicos e interacciones (`age × bmi`) para el modelo lineal, calibrar el umbral según costos clínicos de falsos negativos y evaluar un ensamblado (*blending*) de las probabilidades de los tres modelos.

---

## 7. Reparto de tareas del equipo

| Integrante | Rol asignado | Entregables principales en el repositorio e informe |
|---|---|---|
| **Maria Fernanda Ibarra Morera** | Análisis y comprensión del problema y EDA | `notebooks/01_eda.ipynb`, `results/figures/eda/` y secciones 1–2. |
| **Dallian Ausdrey Saldarriaga Serna** | Preprocesamiento | `notebooks/02_preprocessing.ipynb`, `data/processed/*.joblib` y sección 3. |
| **Yamid Restrepo Caballero** | Modelo 1: Regresión Logística | `notebooks/03_logistic_regression.ipynb`, `results/*/logistic_regression/` y secciones 4.1 y 5.1. |
| **Marian Jose Villalobos Quiros** | Modelo 2: Random Forest | `notebooks/04_random_forest.ipynb`, `results/*/random_forest/` y secciones 4.2 y 5.2. |
| **Javier Fernando Aguilar Gramajo** | Modelo 3: XGBoost y comparativa final | `notebooks/05_xgboost.ipynb`, `results/*/xgboost/` y secciones 4.3, 5.3 y 5.4. |

## 8. Referencias

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281–305. https://jmlr.org/papers/v13/bergstra12a.html

Kaggle. (2025). Diabetes prediction challenge. https://www.kaggle.com/competitions/playground-series-s5e12

MedCalc Software Ltd. (s. f.). Curvas ROC. https://www.medcalc.org/es/manual/roc-curves.php

OpenAI. (2026). ChatGPT (GPT-6.2) [Modelo de lenguaje de gran tamaño]. https://chatgpt.com/

Rigatti, S. J. (2017). Random forest. Journal of Insurance Medicine, 47(1), 31–39. https://doi.org/10.17849/insm-47-01-31-39.1

