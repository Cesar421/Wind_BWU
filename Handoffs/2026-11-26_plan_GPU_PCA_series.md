# Plan GPU: PCA sobre las series → PatchTST 6a condicionado (experimento 8)

> Para la máquina GPU (RTX A4000, entorno `ML_Cesar`). Escrito el 2026-11-26 en la máquina CPU.
> Parte de **6a**, el mejor modelo hasta ahora ([resultados del plan GPU](2026-10-22_resultados_GPU.md), §6).
> Responde a la propuesta del asesor: *descomponer las series, encontrar sus patrones y
> reentrenar el mejor PatchTST con ellos, usando PCA*.

## Resumen en 30 segundos

- **Idea.** De la parte de train de cada una de las 340 series se calculan 62 descriptores:
  nivel, variabilidad, forma del espectro, escala temporal y correlación entre caras. Una PCA
  sobre la matriz 340 × 62 da los patrones que distinguen a unas series de otras. Las k primeras
  componentes de cada serie entran a 6a como un token fijo, el mismo en todas sus ventanas.
- **Por qué podría ayudar.** Con 2 s de historia el modelo solo ve del orden de 15–30 muestras
  independientes de la serie (escala integral mediana: 73 ms), así que estima su desviación
  típica con un error del orden del 15–20%. El pronóstico óptimo a 50–250 ms depende justo de eso: de cuánto
  fluctúa la serie y de lo rápido que olvida. El token se lo da medido con 23 s de train.
- **Corridas.** 6 en GPU, unas 4 h: 8a con 3 semillas, un placebo (8p), los descriptores sin
  PCA (8r) y leave-buildings-out (8b).
- **Criterio, fijado antes de lanzar (§5).** 8a reemplaza a 6a solo si baja el RMSE medio de
  validación al menos 0.0003 con 3 semillas, el placebo no lo consigue y 8b no empeora frente a 6b.
- **Expectativa.** Modesta: 0–2% a 50–250 ms. A 500 ms, 6a ya empata con la climatología.

## 1. Contexto mínimo

6a: PatchTST, 2 s de historia (seq 2000), patches 128/64 alineados al final, pérdida MSE,
`--demean` (a cada serie se le resta la media de su parte de train). Entrada: las 4 caras.
Salida: windward, 500 ms.

| Referencia, R3 | test h=1 | h=10 | h=100 | h=500 | test RMSE medio h=1..500 | **val RMSE medio** |
|---|---|---|---|---|---|---|
| **6a** (3 semillas) | 0.0330 | 0.0574 | 0.1567 | 0.1632 | 0.1546 | **0.1556** (0.1557 / 0.1555 / 0.1555) |
| 4a (sin `--demean`) | 0.0425 | 0.0626 | 0.1588 | 0.1665 | 0.1576 | 0.1582 |
| naive | 0.0322 | 0.0656 | 0.1981 | 0.2309 | 0.2092 | 0.2105 |
| climatología (media de train de la serie) | — | — | — | 0.1630 | 0.1631 | — |

Leave-buildings-out (64 series de `1_1_4` y `3_1_3`, test): 6b da 0.1558 a h=500 y 0.1482 de
RMSE medio.

**Tesis:** se presenta un solo modelo. Si 8a gana, reemplaza a 6a. Si no, la PCA queda como
análisis de los patrones entre series y como resultado negativo.

## 2. Paso A: PCA de las series (`series_pca.py`, nuevo, CPU, minutos)

### Descriptores

Por serie, **solo con la parte de train**: muestras `[0, t1)`, con `t1 = int(0.7 · 32768) = 22937`,
el mismo corte que `load_all_buildings_ctx`. Las series se leen con `list_series()` +
`load_faces()`. El `series_id` es el índice en `list_series()`, igual que en el loader.

Para cada cara (windward, leeward, sideleft, sideright):

| Grupo | Descriptores | n |
|---|---|---|
| Nivel y forma | media, std, asimetría, curtosis | 4 |
| Espectro | log10 de la fracción de la varianza en 9 bandas: 0–2, 2–4, 4–8, 8–16, 16–32, 32–64, 64–128, 128–256 y 256–500 Hz | 9 |
| Memoria | escala integral τ en ms (integral de la autocorrelación hasta su primer cero, como `series_stats()` en `bias_gaussian_ar1.py`) | 1 |

Entre caras: la correlación a desfase 0 de los 6 pares (6). **Total: 4 × 14 + 6 = 62.**

- Espectro con Welch, igual que la Fase 0 (`stationarity_blocks.stats`): `nperseg` 4096,
  solape del 50%, ventana Hann, `detrend="constant"`; la banda 0–2 Hz excluye f = 0.
- La media entra aunque 6a la reste: es justo el nivel que el modelo ya no ve.

### PCA

1. Z-score de cada descriptor con la media y la std de las **series de entrenamiento**.
2. PCA (sklearn) sobre esas series. **k** = el menor número de componentes con ≥ 90% de la
   varianza acumulada, con un máximo de 8. Se usa el mismo k en todas las tablas.
3. Cada componente se divide por la raíz de su autovalor, para que el token reciba
   magnitudes comparables.
4. Dos ajustes:
   - **R3:** las 340 series.
   - **LBO:** sin `1_1_4` ni `3_1_3` en los dos alphas (276 series). Las 64 excluidas se
     proyectan con ese ajuste; sus descriptores salen de su propia parte de train, el mismo
     supuesto que `--demean`.

### Salidas → `Agent_Test/results/pca_series_2026-11/`

| Archivo | Contenido |
|---|---|
| `descriptors_train.csv` | 340 × 62 sin normalizar, más `series_id, alpha, ratio, angle` |
| `static_pca_r3.csv` | `series_id` + `PC1..PCk` (ajuste R3) |
| `static_pca_lbo.csv` | Lo mismo con el ajuste LBO (incluye las 64 series proyectadas) |
| `static_raw_r3.csv` | `series_id` + los 62 descriptores normalizados (control 8r) |
| `loadings_r3.csv`, `pca_summary.json` | Cargas, varianza explicada, k |
| `scree.png` | Varianza explicada y acumulada por componente |
| `pc_scatter.png` | PC1 frente a PC2 y PC3 frente a PC4: color = α, marcador = planta B:D, tamaño = altura H; un segundo panel coloreado por ángulo |
| `loadings.png` | Mapa de calor de las cargas de las k componentes, descriptores agrupados por cara |
| `pc_vs_geometry.csv` | Correlación de Spearman de cada componente con α, B:D, H y ángulo |
| `pc_vs_error_6a.png/.csv` | Si existe `runs/6a_s2000_p128-64_mse_dm_r3/big/`: RMSE medio de 6a por serie frente a cada componente (qué patrones son difíciles de predecir) |

Esta parte ya es un resultado para la tesis («los patrones de las series»), salga lo que salga
del paso B.

### Comprobaciones

- La std y la media de windward coinciden con `std` y `mean` de
  `results/gpu_plan_2026-10/fase0_estacionariedad/series_stats_train.csv`, que tiene las mismas
  series y la misma parte de train (diferencia < 1e-9). Su orden de `series_id` también debe
  coincidir.
- Sin fuga de datos: recalcular los descriptores con `x[t1:] = NaN` da exactamente lo mismo.
- Si k < 2 o la PC1 explica más del 80%, algo está mal en la normalización: revisar antes de
  seguir.

## 3. Paso B: código para condicionar 6a

**Diseño.** El token viaja dentro de `x` como un canal extra con el `series_id` global, y el
modelo lo busca en una tabla. Así no cambian `WindowLoader`, `train_model` ni `evaluate`.
`train_model` hace `xb.to(DEVICE)` y no admite tuplas.

1. **`train_patchtst_v2.py`, flags nuevos:**
   - `--static PATH`: CSV con `series_id` y las columnas de descriptores; todas las columnas que
     no sean `series_id, alpha, ratio, angle` cuentan como descriptores.
   - `--static-shuffle SEED`: permuta las filas de la tabla entre series (placebo). La
     permutación se guarda en `config.json` y no puede ser la identidad.
   - `run_name`: añade `stat{k}` (y `shuf` con el placebo) después de `dm`; por ejemplo,
     `8a_s2000_p128-64_mse_dm_stat6_r3`.
   - Columnas nuevas `static` (nombre del archivo) y `static_shuffle` en `info` y en
     `METRIC_COLS`; `n_static` en `config["model"]`.
2. **Tras `load_all_buildings_ctx`:** añadir el canal 4 = `series_id` global (float32, exacto
   hasta 2^24) a `data["series"]` y a `test_data["series"]`, sacado de `series_meta`. Ese canal
   no se normaliza; μ/σ de las 4 caras ya están calculados y no cambian. Comprobar que la tabla
   contiene todos los `series_id` de ambos.
3. **`models/patchtst.py`:** `PatchTST(..., n_static=k, static_table=tensor (340, k))`.
   - `register_buffer("static_table", ...)`, para que la tabla quede en el checkpoint.
   - En `forward`: `ids = x[:, -1, 4].round().long()`, `s = static_table[ids]`, `x = x[..., :4]`.
   - Token = `Linear(k → d_model)(s)` + su propio embedding posicional aprendido, antepuesto a
     los tokens de patch. La cabeza pasa a `Linear((n_patches + 1) · d_model → H)`. Es la
     Fase 3 del [plan de octubre](2026-10-21_plan_GPU_ventana_y_restriccion_estadistica.md).
   - El embedding de patches sigue con `n_features=4`, no 5.
   - Con `n_static=0` (por defecto) el modelo es el actual: los checkpoints viejos (4a, 6a, …)
     tienen que cargar con todas las claves.
4. **Lo que ya usa el canal 0 y sigue bien:** `LastValue` (naive), `plot_examples` y el objetivo
   en `WindowLoader` (`series[..., 0]`). Revisar que nada más asuma C = 4.
5. **Antes del lote:**
   - Comprobar que el id de cada ventana es el `series_id` de su fila de `series_meta`, en un
     batch de train, val y test (y en el test LBO).
   - Prueba de humo con cada tabla: `--smoke --max-epochs 1`.
   - Cargar el checkpoint de 4a con la clase nueva (`n_static=0`) sin claves faltantes.

## 4. Corridas (`run_gpu_pca.ps1`, nuevo, unas 4 h)

Igual que `run_gpu_demean.ps1`: salta las corridas terminadas, registra los fallos y sigue con
la siguiente. Argumentos comunes, los de 6a:
`--scope all --seq 2000 --patch-len 128 --patch-stride 64 --demean`.
Con `$S = results/pca_series_2026-11`:

| # | Corrida | Flags extra | Pregunta |
|---|---|---|---|
| 1 | 8a | `--tag 8a --static $S/static_pca_r3.csv` | ¿Los patrones de la PCA ayudan a 6a? |
| 2 | 8p (placebo) | `--tag 8p --static $S/static_pca_r3.csv --static-shuffle 0` | ¿Una mejora viene de la información de la serie o solo de tener más parámetros? |
| 3 | 8r | `--tag 8r --static $S/static_raw_r3.csv` | ¿La PCA aporta algo frente a los 62 descriptores crudos? |
| 4 | 8b | `--tag 8b --exclude-ratios 1_1_4 3_1_3 --static $S/static_pca_lbo.csv` | ¿Generaliza a geometrías no vistas? (frente a 6b) |
| 5, 6 | 8a, semillas 43 y 44 | `--seed 43` / `--seed 44` | Ruido de semilla |

8a y 8p van primero: con ellas hay una primera lectura en ~1.5 h. Las corridas de 6a tardaron
24–45 min de entrenamiento más ~3 min de evaluación, así que el lote son unas 6 × 40 min ≈ 4 h.

Al final, `series_pca.py --stage compare` lee `results/gpu_plan_2026-10/metrics.csv` y escribe
`$S/comparison.csv` con la tabla de §5. Dibuja también `$S/rmse_vs_h.png`: RMSE frente a h de
8a, 6a, 8p y la climatología, y la diferencia 8a − 6a por horizonte con la banda de las 3
semillas.

## 5. Criterio de decisión (fijado antes de lanzar)

Métrica principal: **RMSE medio h=1..500 en validación, media de 3 semillas.** 6a: 0.1556.

**8a reemplaza a 6a si se cumplen las tres:**
1. 8a ≤ 0.1553 en val: al menos 0.0003 mejor, unas 3 veces la dispersión entre semillas de 6a.
2. El placebo 8p no baja de 0.1555. Si también mejora, la ganancia no viene de la información
   de la serie.
3. 8b no es peor que 6b en las 64 series no vistas en más de 0.0003 (test, RMSE medio 0.1482).

El test se informa pero no decide: RMSE a h=1/10/100/500, RMSE medio, y el h desde el que es
peor que la climatología (6a: 230–250 ms). Si 8r gana claramente a 8a, la PCA no hace falta y
bastan los descriptores; se informa así.

- **Si 8a gana:** pasa a ser el modelo de la tesis. La capa gaussiana AR(1), pendiente sobre 6a
  (`bias_gaussian_ar1.py`, que tiene 4a fijo en el código), se aplica a 8a.
- **Si no:** se queda 6a. Las figuras de la PCA van a la tesis como análisis de patrones, junto
  con el resultado negativo.

## 6. Límites que hay que declarar

- Igual que `--demean`, los descriptores necesitan una medición previa de esa configuración.
  Valen en el escenario de diseño (ya se midió en túnel), no para un edificio nunca medido.
- La PCA es lineal: solo encuentra patrones que son combinaciones lineales de los descriptores.
- Con 340 series y 62 descriptores, las primeras componentes son estables y las últimas son
  ruido; de ahí el máximo de k = 8.

## 7. Arranque (máquina GPU)

```powershell
git pull
cd Agent_Test
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$PY = "C:\Users\verwalter\anaconda3\envs\ML_Cesar\python.exe"

# 1. Implementar §2 y §3: series_pca.py, flags --static / --static-shuffle, n_static en PatchTST,
#    run_gpu_pca.ps1 (copiando la estructura de run_gpu_demean.ps1)
& $PY series_pca.py                                   # paso A, minutos

# 2. Prueba de humo
& $PY patchtst/train_patchtst_v2.py --tag 8a --scope all --seq 2000 --patch-len 128 `
      --patch-stride 64 --demean --static results/pca_series_2026-11/static_pca_r3.csv `
      --smoke --max-epochs 1

# 3. Lote completo, en una ventana de PowerShell propia
.\run_gpu_pca.ps1 -Python $PY

# 4. Comparación
& $PY series_pca.py --stage compare
```

## 8. Qué devolver

- Un handoff de resultados, `Handoffs/AAAA-MM-DD_resultados_PCA_series.md`, con: k y la varianza
  explicada; qué significa físicamente cada una de las primeras componentes (según sus cargas y
  su relación con la geometría); la tabla de §5 y la decisión.
- Commit de: el código; `results/pca_series_2026-11/`; las carpetas `runs/8*/` (sin `big/`);
  `metrics.csv`; y `Handoffs/README.md` con este plan marcado como completado. Los `.pt` y
  `big/` no van a git.
- Si 8a gana: copiar su `.pt` (y el de 6a) a la máquina CPU por Drive, para aplicar allí la capa
  AR(1). En la máquina CPU ya están los checkpoints de 1a…5a, pero no el de 6a.

## 9. Fuera de este plan (conversación del 2026-11-25/26)

- **Descomponer la señal** (Fourier, wavelet, EMD) y usarla como entrada: no añade información a
  los 2 s que el modelo ya ve. Con EMD/VMD aplicado a la serie completa, además, el futuro se
  filtra al pasado. Si se prueba, que sea causal, dentro de cada ventana.
- **PCA en el tiempo** (filas = trozos de 2 s, columnas = instantes): con series estacionarias
  da casi senos y cosenos, es decir, prácticamente Fourier. Sirve para analizar, no como entrada.
- **PCA sobre las 4 caras:** es una rotación de 4 canales que la primera capa ya puede aprender.
- **PCA con filas = instantes y columnas = las 340 series:** no tiene sentido, porque cada serie
  es un ensayo distinto y no son simultáneas.
- **POD de los sensores:** cada serie actual es el promedio exacto de las tomas de su cara (50
  por cara en el 1:1:2, 125 en el 1:1:5). Los `.mat` originales están en `Data/Data_All_The_BDH`,
  que está en `.gitignore`, y en la máquina CPU. Es la única variante que aporta información
  nueva al modelo, pero es otro experimento.
