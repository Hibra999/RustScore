# Inicio rápido

RustScore calcula métricas de evaluación en Rust. Python y R usan las mismas fórmulas.

## Python

    pip install RustScore

Guarda los valores observados en `y_true` y las predicciones en `y_pred`. Cada predicción corresponde al valor observado en la misma posición.

    import rustscore

    y_true = [1, 2, 3]
    y_pred = [1, 2, 4]
    rustscore.mean_absolute_error(y_true=y_true, y_pred=y_pred)

## R

Descarga el paquete de [GitHub Releases](https://github.com/Hibra999/RustScore/releases). En Windows y macOS elige el binario de tu versión de R. En Linux, instala el paquete fuente con Rust y las herramientas de desarrollo de R.

    install.packages("ruta/al/paquete", repos = NULL)

    y_true <- c(1, 2, 3)
    y_pred <- c(1, 2, 4)
    rustscore::mean_absolute_error(y_true = y_true, y_pred = y_pred)

Solo falla la tercera predicción. El error absoluto es 1 en ese caso y 0 en los otros dos, así que ambos ejemplos devuelven 1/3. Consulta las [firmas y ejemplos](reference.md) y el [catálogo de cobertura](coverage.md).
