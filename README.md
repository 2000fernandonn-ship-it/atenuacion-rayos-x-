# Atenuación de rayos X en distintos materiales: simulación en Python

Integrantes: Ricardo Cuatín, Kevin Bonilla, Fernando Navisoy
Repositorio: https://github.com/2000fernandonn-ship-it/atenuacion-rayos-x-

Simulación de la atenuación de rayos X en agua, madera, hueso, concreto y hierro
(30–150 keV) con dos métodos: la ley de Beer-Lambert (modelo analítico) y un Monte Carlo
simplificado de fotones y electrones secundarios. El Monte Carlo se valida contra Beer-Lambert,
con incertidumbre estadística y estudio de convergencia.

## Requisitos

- Python 3.9 o superior
- `pip install numpy scipy pandas matplotlib`

## Ejecución

Desde la carpeta `Proyecto/` (o desde cualquier otra):

```bash
python src/main.py
```

El programa tarda unos segundos. Es reproducible: usa semillas fijas definidas en `datos/parametros.txt`.

## Estructura

```
Proyecto/
├── README.md
├── datos/        datos.txt (materiales), parametros.txt (parámetros), resultados.txt (salida en texto)
├── src/          modelo.py, simulacion.py, graficas.py, main.py
├── figuras/      figura_01 ... figura_07 (.png a 300 dpi y .pdf vectorial)
├── resultados/   resultados.csv, resultados_atenuacion.csv, convergencia.csv
├── informe/      informe.tex, informe.pdf (las figuras se leen de ../figuras/)
└── poster/       poster_atenuacion final.pdf
```

## Qué hace cada archivo

| Archivo | Contenido |
|---|---|
| `src/modelo.py` | Beer-Lambert, HVL, interpolación de μ(E), alcance del electrón, lectura de datos |
| `src/simulacion.py` | Monte Carlo de fotones/electrones, validación y convergencia |
| `src/graficas.py` | Las 7 figuras (PNG y PDF) |
| `src/main.py` | Lee `datos/`, ejecuta todo, guarda `resultados/` y `figuras/` |

## Salidas

- `resultados/resultados.csv`: validación Monte Carlo vs Beer-Lambert (60 keV) con σ_N = √N y σ_T = √N/N.
- `resultados/resultados_atenuacion.csv`: μ, HVL y transmitancias de referencia por material y energía.
- `resultados/convergencia.csv`: error Monte Carlo en función del número de fotones.
- `figuras/`: Fig. 1–7.

## Cambiar los datos

Para cambiar materiales, energías, número de fotones o semilla, editar `datos/datos.txt`
y `datos/parametros.txt`; no hace falta tocar el código.

## Compilar el informe

```bash
cd informe
pdflatex informe.tex && pdflatex informe.tex   # requiere babel-spanish
```

## Repositorio Git

```bash
git remote add origin <URL_DEL_REPOSITORIO>
git push -u origin main
```
