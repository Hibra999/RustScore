# Inicio rápido

RustScore calcula métricas de evaluación en Rust. Python y R usan las mismas fórmulas.

## Python

    pip install RustScore

    import rustscore

    rustscore.mean_absolute_error([1, 2, 3], [1, 2, 4])

## R

Descarga el paquete de [GitHub Releases](https://github.com/Hibra999/RustScore/releases). En Windows y macOS elige el binario de tu versión de R. En Linux, instala el paquete fuente con Rust y las herramientas de desarrollo de R.

    install.packages("ruta/al/paquete", repos = NULL)
    rustscore::mean_absolute_error(c(1, 2, 3), c(1, 2, 4))

Ambos ejemplos devuelven un error absoluto medio de 1/3. Consulta las [firmas y ejemplos](reference.md) y el [catálogo de cobertura](coverage.md).
