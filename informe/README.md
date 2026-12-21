# Guía para Completar el Informe Técnico y Generar el PDF

Esta carpeta contiene el documento maestro colaborativo del informe final (**8–12 páginas de contenido**, fuera de portada) y el script que lo convierte automáticamente en un PDF con el diseño institucional de la Universidad Europea.

## Archivos de esta carpeta

| Archivo / Carpeta | Para qué sirve | ¿Se edita? |
|---|---|---|
| `informe_tecnico.md` | **Único archivo donde todos escribimos** nuestras secciones del informe. | **Sí** |
| `generar_pdf.py` | Script en Python que lee `informe_tecnico.md` y genera el PDF (o HTML) conservando el diseño. | No |
| `assets/logo_ue.png` | Logo oficial de la Universidad Europea usado en la portada y encabezados. | No |
| `informe_tecnico.pdf` | PDF compilado con la última versión del informe. | Se regenera |
| `informe_tecnico.html` | Respaldo visual para exportar desde el navegador si no hay `pdflatex`. | Se regenera (ignorado en Git) |

---

## 1. Qué sección le toca editar a cada integrante

Cada persona debe **reemplazar únicamente el recuadro de guía (`> ...`)** de su sección en `informe_tecnico.md`, respetando la extensión sugerida para que el documento completo cierre entre **10,5 y 11,5 páginas** (+ portada):

| Sección | Responsable | Extensión objetivo |
|---|---|---:|
| **1. Introducción y contexto del problema** | Maria Fernanda Ibarra Morera | ~0,75 págs. |
| **2. Descripción del dataset y EDA** | Maria Fernanda Ibarra Morera | ~1,50 págs. |
| **3. Metodología y preprocesamiento** | Dalliana Ausdrey Saldarriaga Serna | ~1,25 págs. |
| **4.1 y 5.1. Modelo 1: Regresión Logística** | Yamid Restrepo Caballero | 2,00 págs. *(listo)* |
| **4.2 y 5.2. Modelo 2: Random Forest** | Marian Jose Villalobos Quiros | ~1,80 págs. |
| **4.3 y 5.3. Modelo 3: XGBoost** | Javier Fernando Aguilar Gramajo | ~1,80 págs. |
| **5.4. Comparativa global de modelos** | Javier Fernando Aguilar Gramajo | ~0,75 págs. |
| **6. Conclusiones y siguientes pasos** | Todo el equipo (revisión conjunta) | ~0,80 págs. |
| **7. Reparto de tareas del equipo** | Lista *(actualizar solo si cambia algún rol)* | ~0,35 págs. |

---

## 2. Reglas de oro para no dañar el formato ni el PDF

1. **No tocar la portada ni los títulos principales (`## 1.` a `## 7.`):**
   - Todo lo que está antes de `## 1.` alimenta automáticamente la portada institucional.
   - Los números `## 1.`, `## 2.`, ..., `## 7.` generan las pastillas rojas numeradas.
   - Los roles mostrados en la portada se leen automáticamente desde la tabla de la **sección 7**.
2. **No pegar código fuente:** la rúbrica lo prohíbe en el PDF. Referencien los archivos con backticks, por ejemplo: `` `notebooks/04_random_forest.ipynb` `` o `` `results/metrics/random_forest/rf_holdout_evaluation.csv` ``.
3. **No dejar líneas en blanco dentro de un bloque `:::kpi` o dentro de una tabla.**
4. **Verificar que todas las cifras coincidan con los `.csv`** guardados en `results/metrics/<algoritmo>/`.
5. **No crear caracteres extraños** ni copiar tablas pegadas como capturas de pantalla: usen tablas Markdown normales.

---

## 3. Cómo insertar elementos con el diseño del informe

### A. Cuadros estadísticos (tarjetas KPI)
Pueden poner de 2 a 4 indicadores clave en una fila usando `:::kpi` y separando `valor | título | nota corta`:

```markdown
:::kpi
70,42 % | ROC-AUC Hold-out | Random Forest C18
86,10 % | Recall | Umbral estándar 0,50
68,83 % | Precision | Hold-out (140k filas)
3,33 pp | Brecha CV | Sin sobreajuste severo
:::
```

### B. Una figura individual centrada
Usen siempre rutas relativas partiendo desde `informe/` (`../results/figures/...`):

```markdown
![Importancia de variables Random Forest](../results/figures/random_forest/rf_feature_importance.png)
*Figura X. Descripción breve de la gráfica (`results/figures/random_forest/rf_feature_importance.png`).*
```

### C. Dos figuras lado a lado (ahorra espacio y mantiene el límite de 12 páginas)
Coloquen las dos imágenes en una tabla Markdown de 2 columnas sin texto extra dentro de las celdas:

```markdown
| Curva ROC en Hold-out | Matriz de confusión en Hold-out |
|---|---|
| ![Curva ROC](../results/figures/random_forest/rf_holdout_roc_curve.png) | ![Matriz de confusión](../results/figures/random_forest/rf_holdout_confusion_matrix.png) |

*Figura X. Curva ROC y matriz de confusión en hold-out.*
```

### D. Tablas de resultados y leyendas
Alineen números a la derecha (`---:`) y agreguen debajo la leyenda en cursiva empezando por `*Tabla X.`* o `*Figura X.*`:

```markdown
| Modelo | ROC-AUC (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|
| Random Forest (`C18`) | **70,42** | 86,10 | 76,50 |

*Tabla X. Resumen de desempeño en hold-out.*
```

---

## 4. Cómo generar y verificar el PDF

Ejecuten el comando desde la **raíz del repositorio** (`UE-Diabetes_Prediction/`):

### Opción 1 — Directo a PDF (recomendada si tienen `pdflatex` instalado)
```bash
python informe/generar_pdf.py
```
Esto sobrescribe **`informe/informe_tecnico.pdf`** con la nueva versión completa.

### Opción 2 — Sin instalar LaTeX (cualquier Windows, Mac o Linux)
```bash
python informe/generar_pdf.py --html
```
*(Si no tienen `pdflatex`, `python informe/generar_pdf.py` también genera automáticamente el HTML).*  
Luego abran `informe/informe_tecnico.html` en Chrome, Edge o Firefox y presionen **`Ctrl + P` → Destino: Guardar como PDF** (márgenes predeterminados, desactivar encabezados/pies del navegador).

---

## 5. Flujo recomendado en Git para evitar conflictos

1. Antes de editar, actualizar su rama con los últimos cambios de `main` (`git pull origin main`).
2. Editar **solo su sección** dentro de `informe/informe_tecnico.md`.
3. Ejecutar `python informe/generar_pdf.py` para comprobar que compila sin errores y que no se desborda ninguna imagen o tabla.
4. Subir los cambios en su rama y abrir el Pull Request hacia `main`.
5. Cuando estén las 5 secciones integradas en `main`, ejecutar una última vez `python informe/generar_pdf.py` y revisar que el conteo final esté entre **8 y 12 páginas de contenido** (sin contar la portada).
