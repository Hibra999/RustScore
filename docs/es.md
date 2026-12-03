# Inicio rápido

RustScore es una biblioteca de código abierto para evaluar modelos de aprendizaje automático. La base consolidada `0.0.0` contiene 484 definiciones en Rust para predicciones tabulares, pronóstico, equidad, supervivencia, visión, vídeo, texto, audio y generación.

## Por qué nació

Dos bibliotecas pueden dar valores distintos para una métrica con el mismo nombre si eligen otra fórmula, otra agregación o un tratamiento distinto de los casos límite. RustScore parte del catálogo de AllMetrics y usa un solo núcleo para que sus interfaces apliquen las mismas definiciones.

## Descargar

La base consolidada tiene código fuente y paquetes para Linux, Windows y macOS. [Descargar RustScore 0.0.0](https://github.com/Hibra999/RustScore/releases/tag/v0.0.0-baseline.1)

Para usar la biblioteca desde otro lenguaje, abre la [guía de Python](python.md) o la [guía de R](r.md). La [referencia](reference.md) explica cada métrica con entradas nombradas y un resultado esperado. Los [benchmarks](benchmarks.md) muestran cuánto tardan las llamadas y el error numérico medido.

## Métricas por módulo en Python

Importa el módulo de la tarea que vas a evaluar. En este ejemplo, el modelo acierta tres de cuatro predicciones.

```python
from rustscore import classification as rs

score = rs.accuracy_score(y_true=[0, 1, 1, 0], y_pred=[0, 1, 0, 0])
print(score)  # 0.75
```

También puedes importar una función directamente:

```python
from rustscore.classification import accuracy_score

accuracy_score(y_true=[0, 1, 1, 0], y_pred=[0, 1, 0, 0])  # 0.75
```

Los imports desde `rustscore` siguen funcionando. Consulta [la guía de Python](python.md#import-metrics-by-module) para ver el ejemplo de regresión y [todos los módulos](python.md#available-modules).
