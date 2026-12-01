# Clasificacion de Resistencia del Hormigon (KNN desde cero y Scikit-Learn)

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2F4A43">
  <img alt="Dominio: Ingenieria Civil y ML" src="https://img.shields.io/badge/dominio-ingenier%C3%ADa%20civil%20%2B%20ML-5A5650">
  <img alt="Pruebas: pytest" src="https://img.shields.io/badge/pruebas-pytest-007A5A">
  <img alt="Licencia: GPL-3.0" src="https://img.shields.io/badge/licencia-GPL--3.0-5A5650">
</p>

Modelo de clasificacion supervisada para predecir si una dosificacion de hormigon alcanza alta o baja resistencia a la compresion (MPa) a partir de sus componentes fisicos y edad de curado. Combina una implementacion propia de K-Nearest Neighbors (KNN) desde cero con una comparativa reproducible frente a `scikit-learn` (`KNeighborsClassifier` y `RandomForestClassifier`).

## El problema

En control de calidad de hormigon estructural, evaluar mezclas antes de completar los ensayos destructivos a 28 dias permite detectar desviaciones tempranas en proporciones de cemento, agua, escoria, ceniza volante y agregados.

## Estructura del repositorio

```text
proyectofinal/
├── examen_final.ipynb      # Notebook original exploratorio y didactico
├── src/
│   └── concrete_knn.py     # Modulo Python reproducible con CLI y comparativa de modelos
├── tests/
│   └── test_knn.py         # Pruebas unitarias con pytest
├── requirements.txt        # Dependencias del proyecto
└── LICENSE                 # Licencia GPL-3.0
```

## Como usarlo

Clone el repositorio, instale las dependencias y ejecute el benchmark o las pruebas:

```bash
git clone https://github.com/alexismuela95/proyectofinal.git
cd proyectofinal
pip install -r requirements.txt
python -m src.concrete_knn --k 5 --threshold 35.0
```

Ejecutar pruebas unitarias:

```bash
python -m pytest -v
```

<details>
<summary>Detalles tecnicos: conjunto de datos y variables</summary>

- **Fuente:** Dataset publico *Concrete Compressive Strength* (OpenML `data_id=4353`).
- **Variables de entrada:** Cemento, escoria de alto horno, ceniza volante, agua, superplastificante, agregado grueso, agregado fino y edad (dias).
- **Variable objetivo:** Resistencia a la compresion binarizada segun umbral configurable (`--threshold`, por defecto `35.0 MPa`).
- **Preprocesamiento:** Estandarizacion `StandardScaler` ajustada exclusivamente sobre el conjunto de entrenamiento para evitar fuga de datos (*data leakage*).

</details>

## Creditos y contexto

Proyecto desarrollado originalmente en equipo dentro de la formacion en Ciencia de Datos y Machine Learning (Alexis Muela, Bruno Guzman, Andres Vasquez, Santiago Pinzon y Alexis Tupiza), refactorizado posteriormente a modulo Python verificable con pruebas unitarias.
