# Resultados del experimento 8 — PCA de las series como token estático de 6a

> Resultado del plan [`2026-11-26_plan_GPU_PCA_series.md`](2026-11-26_plan_GPU_PCA_series.md).
> Ejecutado el 2026-11-26 y el 2026-11-30 en la máquina GPU (RTX A4000). Tablas, figuras y logs
> en [`Agent_Test/results/pca_series_2026-11/`](../Agent_Test/results/pca_series_2026-11/).

## Resumen en 30 segundos

- **Los patrones de las series tienen lectura física.** PCA sobre 62 descriptores de la parte de
  train de las 340 series: **PC1 = ángulo de incidencia** (ρ = 0.96), **PC2 = altura del
  edificio** (ρ = −0.79; energía entre 16 y 128 Hz) y **PC4 = planta B:D** (ρ = −0.80). La
  rugosidad α no tiene componente propia. k = 8 (el tope del plan) explica el 74.6% de la
  varianza.
- **Como token de 6a no ayuda.** Val RMSE medio (h=1..500, 3 semillas): 8a 0.15550 frente a
  0.15559 de 6a, una diferencia del tamaño de la dispersión entre semillas. El placebo, con la
  tabla barajada entre series, da 0.15542: igual o mejor. Los 62 descriptores sin PCA (8r) dan
  0.15559, y en edificios no vistos 8b empata con 6b (0.14822 frente a 0.14818).
- **Decisión (§5 del plan): se queda 6a.** No se cumplen los criterios 1 (8a ≤ 0.1553) ni 2
  (el placebo no debe bajar de 0.1555); sí el 3 (8b no empeora). La PCA queda en la tesis como
  análisis de los patrones entre series, y el token como resultado negativo.
- **Por qué no ayuda.** 6a ya predice casi igual de bien todas las series en relación con su
  propia variabilidad: su RMSE es entre 0.90 y 0.99 del de la climatología (mediana 0.95). Lo
  que cambia de una serie a otra es cuánto fluctúa, y eso el modelo ya lo ve en sus 2 s de
  historia.
- **Incidencia:** la primera noche se llenó el disco C: y fallaron 4 de las 8 corridas. Se
  relanzaron el 2026-11-30 con los arrays grandes en D: (`--big-dir`).

## 1. Qué se hizo y en qué se desvió del plan

| Paso | Estado | Nota |
|---|---|---|
| Paso A: `series_pca.py` | Hecho | 62 descriptores, PCA R3 y LBO, tablas y figuras; todas las comprobaciones pasan |
| Paso B: código | Hecho | `--static`, `--static-shuffle`, `n_static` en `PatchTST`; los checkpoints viejos (4a, 6a) cargan sin claves faltantes |
| Corridas 8a ×3, 8p, 8r, 8b | Hechas | `run_gpu_pca.ps1` |
| Extra: placebo ×3 | Hecho | 8p con semillas 43 y 44 |
| `--stage compare` | Hecho | `comparison.csv`, `decision.json`, figuras |

Desviaciones, con su porqué:

1. **k = 8 con el 74.6% de la varianza, no el 90%.** El 90% habría pedido 17 componentes; se
   aplicó el tope del plan. La corrida 8r (los 62 descriptores, sin PCA) cubre el caso de "toda
   la información".
2. **Carpeta propia.** Todo va a `results/pca_series_2026-11/` y
   `patchtst/checkpoints/pca_series_2026-11/` (flag nuevo `--out-dir`); nada se escribe en
   `gpu_plan_2026-10/`. La comparación lee 6a y 6b de `gpu_plan_2026-10/metrics.csv`.
3. **Arrays grandes en D:.** Flag nuevo `--big-dir`: `preds/trues` de cada corrida van a
   `D:\Wind_BWU_big\pca_series_2026-11\<run>\` (unos 0.6 GB por corrida en R3). Los de las 4
   corridas de la primera noche se movieron allí el 2026-11-30 (copia verificada por MD5).
   Cada `config.json` dice dónde están (`big_dir`).
4. **Placebo con 3 semillas** (8p, semillas 42, 43 y 44), para compararlo con 8a en igualdad.
   `decision.json` evalúa el criterio 2 con la media de las semillas del placebo; la semilla 42
   sola se da también en la tabla.
5. **Comprobación de los ids en todas las ventanas**, no en un batch: train, val, test y el test
   LBO, en cada corrida.
6. **`run_gpu_pca.ps1`** impide que Windows entre en suspensión mientras corre y escribe en el
   log el espacio libre antes de cada corrida.

## 2. Paso A: los patrones de las series

Descriptores por cara (windward, leeward, sideleft, sideright), solo con la parte de train
(`[0, 22937)`): media, std, asimetría, curtosis, log10 de la fracción de la varianza en 9 bandas
de octava (0–2 … 256–500 Hz, Welch) y escala integral τ; más las 6 correlaciones entre caras.
Comprobaciones: la media y la std de windward coinciden con la Fase 0 (diferencia 1e-16), el
orden de `series_id` también, y recalcular con `x[t1:] = NaN` da exactamente lo mismo (sin fuga).

| PC | Varianza | Qué mide (cargas = correlación con la componente) | Geometría (Spearman) |
|---|---|---|---|
| **PC1** | 27.0% | Qué caras reciben el viento: media de las caras laterales (sideright +0.96, sideleft +0.90), std de sideleft (−0.90), correlación leeward–sideright (−0.95), media de windward (−0.88) | **ángulo +0.96** |
| **PC2** | 15.0% | Energía entre 16 y 128 Hz en windward y en las laterales (+0.7 a +0.8) | **altura H −0.79** |
| PC3 | 8.4% | Correlación windward–sideright (+0.70) frente a windward–sideleft (−0.52); media de leeward (−0.53) | débil (α −0.26) |
| **PC4** | 8.2% | Energía 8–16 Hz en leeward y sideleft (+0.72, +0.58) frente a 2–8 Hz en sideleft | **planta B:D −0.80** |
| PC5 | 5.2% | Energía 4–8 Hz en leeward y windward | débil |
| PC6–PC8 | 3–4% c/u | Asimetría y curtosis de leeward, energía por encima de 128 Hz | α hasta −0.37 (PC6) |

- Lectura: el ángulo decide el nivel y la variabilidad de cada cara (PC1); los edificios bajos
  tienen más energía en frecuencias altas (PC2); la planta mueve la energía de leeward de 2–8 a
  8–16 Hz (PC4). La rugosidad α no tiene una componente propia: su efecto se reparte, débil, en
  PC3, PC6 y PC7.
- **Estabilidad:** ajustada sin `1_1_4` ni `3_1_3` (276 series), la PCA da las mismas
  componentes: |cos| con R3 de 0.998, 0.997, 0.986, 0.989 y 0.956 para PC1–PC5 (0.85–0.92 para
  PC6–PC8).
- **Error de 6a por serie frente a las componentes** (test, RMSE medio h=1..500):
  - El error absoluto depende sobre todo de PC1 (ρ = −0.72): series que fluctúan más, más error.
  - Medido frente a la climatología de la serie, casi no depende (ρ = 0.21). La relación más
    fuerte es con PC2 (ρ = 0.38): las series con más energía en alta frecuencia son algo más
    difíciles.
  - RMSE de 6a / RMSE de la climatología: entre 0.90 y 0.99 en las 340 series, mediana 0.95.

Figuras (en `results/pca_series_2026-11/`): `scree.png`, `pc_scatter.png` (PC1–PC2 y PC3–PC4,
color = α o ángulo, marcador = planta, tamaño = altura), `loadings.png` (mapa de cargas) y
`pc_vs_error_6a.png`. Tablas: `descriptors_train.csv`, `loadings_r3.csv`,
`pc_vs_geometry.csv`, `pc_vs_error_6a.csv`, `pca_summary.json`.

## 3. Paso B: el token en 6a

Arquitectura: el `series_id` viaja como canal 4 de la entrada; el modelo busca su fila en una
tabla (buffer, va en el checkpoint), la proyecta a `d_model` con un embedding posicional propio y
la antepone a los 30 tokens de patch. Parámetros: 2.45 M (6a: 2.39 M).

R3 (test: 150 280 ventanas de las 340 series; val: 50 320 ventanas):

| Modelo | Semillas | **Val RMSE medio** (por semilla) | Test h=1 | h=10 | h=100 | h=500 | Test medio | Peor que la climatología desde |
|---|---|---|---|---|---|---|---|---|
| 6a (sin token) | 3 | **0.15559** (0.15575 / 0.15553 / 0.15550) | 0.0330 | 0.0574 | 0.1567 | 0.1632 | 0.1546 | 229–253 ms |
| 8a (token PCA, k=8) | 3 | **0.15550** (0.15553 / 0.15555 / 0.15542) | 0.0348 | 0.0567 | 0.1564 | 0.1632 | 0.1545 | 238–260 ms |
| 8p (placebo, tabla barajada) | 3 | **0.15542** (0.15537 / 0.15550 / 0.15539) | 0.0339 | 0.0568 | 0.1563 | 0.1632 | 0.1544 | 254–288 ms |
| 8r (62 descriptores, sin PCA) | 1 | 0.15559 | 0.0374 | 0.0593 | 0.1564 | 0.1633 | 0.1547 | 235 ms |
| Climatología (media de train de la serie) | — | — | 0.1629 | 0.1629 | 0.1631 | 0.1630 | 0.1631 | — |

Leave-buildings-out (test: 28 288 ventanas de las 64 series de `1_1_4` y `3_1_3`, no vistas):

| Modelo | Val RMSE medio | Test h=1 | h=10 | h=100 | h=500 | Test medio |
|---|---|---|---|---|---|---|
| 6b | 0.15725 | 0.0322 | 0.0507 | 0.1511 | 0.1558 | **0.14818** |
| 8b | 0.15731 | 0.0339 | 0.0518 | 0.1509 | 0.1560 | **0.14822** |
| Climatología | — | 0.1582 | 0.1580 | 0.1577 | 0.1557 | 0.1570 |

Criterios fijados antes de lanzar (`decision.json`):

| # | Criterio | Valor | ¿Se cumple? |
|---|---|---|---|
| 1 | 8a ≤ 0.1553 en val (3 semillas) | 0.15550 | **No**: mejora 0.00009, hacían falta 0.0003 (la std entre semillas de 6a es 0.00011) |
| 2 | El placebo no baja de 0.1555 | 0.15542 (3 semillas) | **No**: el placebo mejora igual o más que 8a |
| 3 | 8b ≤ 6b + 0.0003 en test LBO | 0.14822 frente a 0.14818 | Sí |

Cómo leerlo:
- Cualquier token, con la ficha correcta o barajada, mueve el error en el mismo sentido: algo
  peor a h=1 (+0.001 a +0.002), algo mejor entre 10 y 100 ms (−0.0003 a −0.0008) e igual a
  h=500. Como el placebo lo hace igual, es un efecto de tener un token y parámetros más, no de
  la información de la serie.
- El punto desde el que el modelo es peor que la climatología se mueve de 229–253 a 238–288 ms,
  pero ahí las curvas son casi planas y el cruce es ruidoso: no es una mejora.

Figuras: `rmse_vs_h.png` (RMSE frente a h y diferencia 8a − 6a por horizonte),
`forecast_examples_r3.png` y `forecast_examples_lbo.png` (ventanas con el error mediano y el
del percentil 90, con el mismo estilo que las de la capa AR(1)). En ellas los pronósticos de 6a,
8a y el placebo casi coinciden: todos parten del último valor y llegan a la climatología en unos
100–200 ms.

## 4. Tiempos e incidencias

- 15.5 s por época (6a: 12.6 s). Por corrida (épocas): 8a 37.3 / 34.0 / 61.7 min (169 / 138 /
  259), 8p 25.7 / 43.1 / 37.2 min (115 / 176 / 152), 8r 25.1 min (112), 8b 19.2 min (106).
  Total de GPU: 4.7 h; la evaluación de cada corrida tarda unos 4 s.
- **Disco C: lleno (noche del 2026-11-26).** Las 4 primeras corridas terminaron bien, pero cada
  una deja ~0.6 GB de predicciones en `big/` y el disco se quedó sin espacio. 8a semillas 43 y
  44 y 8p semillas 43 y 44 fallaron al guardar (`OSError: ... 0 written`) y no escribieron
  métricas. Se relanzaron el 2026-11-30 con `--big-dir D:\Wind_BWU_big`. C: queda con ~5 GB
  libres; los `big/` del plan de octubre (unos 7 GB) siguen en C:.

## 5. Siguientes pasos

1. **Tesis:** la PCA entra como análisis de los patrones entre series (tabla de §2 y las figuras
   `pc_scatter.png`, `loadings.png`, `pc_vs_error_6a.png`), y el token como resultado negativo
   con su explicación: el modelo ya está cerca de la climatología en todas las series por igual.
2. **Capa gaussiana AR(1) sobre 6a** (`bias_gaussian_ar1.py` tiene 4a fijo en el código): sigue
   pendiente, ahora sobre 6a, que es el modelo de la tesis. CPU, sin reentrenar.
3. Opcional: mover a D: los `big/` de `gpu_plan_2026-10` para liberar C:.

## 6. Reproducir

```powershell
cd Agent_Test
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$PY = "C:\Users\verwalter\anaconda3\envs\ML_Cesar\python.exe"
& $PY series_pca.py                                         # paso A, ~1 min en CPU
.\run_gpu_pca.ps1 -Python $PY -BigDir D:\Wind_BWU_big       # 8 corridas, ~4.5 h; salta las hechas
& $PY series_pca.py --stage compare                         # tabla, decisión y figuras
```

Los checkpoints (`*.pt`) y los arrays `big/` **no están en git**.
