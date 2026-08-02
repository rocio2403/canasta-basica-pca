# Análisis de Eficiencia de la Canasta Básica Argentina

Trabajo práctico de la materia **Álgebra Lineal Computacional (UBA)** — análisis del contenido nutricional y la evolución de precios de la Canasta Básica Alimentaria (CBA) argentina, usando reducción de dimensionalidad (PCA vía SVD), clustering y mínimos cuadrados.

🔗 [Ver el resumen en mi portfolio](https://rociodominguez.vercel.app/proyecto-canasta.html)

---

## Objetivos

- Analizar la evolución de los precios de los alimentos de la canasta básica (dic. 2023 – abr. 2024).
- Evaluar los cambios en el contenido nutricional de los alimentos frente a los márgenes de ingesta recomendados por la OMS.
- Determinar si existe relación entre los precios y el contenido nutricional, y qué alimentos podrían sustituir a otros ante subas de precio sin perder aporte nutricional.

## Metodología

1. **Preprocesamiento:** estandarización de la tabla nutricional (conversión de miligramos a gramos, manejo de nulos) y cruce con los datos de precios de "Consumidores Libres".
2. **Evaluación de márgenes OMS:** función que calcula si el aporte de proteínas, carbohidratos, grasas, sodio, fibra, frutas y verduras de la CBA cumple los márgenes recomendados (2750 kcal/día).
3. **Reducción de dimensionalidad (PCA vía SVD):** implementación propia (no `sklearn.decomposition.PCA`) de la descomposición en componentes principales a partir de la matriz de covarianza, para proyectar los alimentos en un espacio de 3 componentes y analizar la varianza explicada.
4. **Clustering:** agrupamiento de alimentos con K-Means sobre el espacio reducido, para identificar perfiles nutricionales similares.
5. **Mínimos cuadrados:** ajuste lineal (vía ecuaciones normales, resueltas con `np.linalg.solve`) para estimar la tasa de aumento de precio mensual de cada alimento y de cada macronutriente.
6. **Simulación de sustitución dietaria:** dado el fuerte aumento de precio de las carnes, se buscan alimentos sustitutos usando dos enfoques: (a) alimentos del mismo cluster de PCA con aumento de precio menor, y (b) alimentos más alejados de las carnes en el espacio de PCA (distancia euclidiana al centroide), evaluando en ambos casos cuánto compensan la pérdida nutricional.

## Resultados principales

- La primera componente principal explica **~90,9%** de la varianza total de los datos nutricionales — casi toda la información relevante se puede representar en una sola dirección.
- La Canasta Básica **no cumple** los márgenes de ingesta de la OMS en su composición original.
- Entre diciembre de 2023 y abril de 2024, las carnes aumentaron de precio significativamente por debajo de otros alimentos en términos porcentuales (~50%, frente a subas de hasta ~350% en productos como la acelga), pese a ser de los alimentos más caros.
- Reducir el consumo de carne según su aumento de precio sigue sin cumplir los márgenes de la OMS, pero corrige el exceso de proteínas.
- Los sustitutos identificados por precio y perfil nutricional similar fueron cebolla y manzana; por distancia en el espacio de PCA, pan francés y leche fluida entera — esta última compensa casi por completo la pérdida de proteínas.

<p align="center">
  <img src="images/01_pca_3d_alimentos.png" width="480" alt="Proyección PCA 3D de los alimentos">
  <img src="images/02_macronutrientes_por_cluster.png" width="480" alt="Macronutrientes promedio por cluster">
</p>
<p align="center">
  <img src="images/03_aumento_precios_minimos_cuadrados.png" width="480" alt="Ajuste por mínimos cuadrados de precios">
  <img src="images/04_aumento_porcentual_productos.png" width="480" alt="Aumento porcentual de precios por producto">
</p>
<p align="center">
  <img src="images/05_alimentos_mas_lejanos_de_carnes.png" width="600" alt="Alimentos más alejados de las carnes en el espacio de PCA">
</p>

## Datos

- `data/tabla_nutricional.csv` — composición nutricional de los alimentos de la CBA.
- `data/consumidores_libres.csv` — precios mensuales de los mismos productos (dic. 2023 – abr. 2024).

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/analisis_canasta_basica.py
```

## Herramientas

Python · Pandas · NumPy · Scikit-learn (K-Means) · Matplotlib · Seaborn

---

Este Trabajo Práctico fue asignado originalmente como trabajo en pareja para la cursada. El desarrollo completo del análisis, la implementación del PCA/SVD y el código fueron realizados por **Rocío Domínguez**.

**Autora:** Rocío Domínguez — Estudiante de Ciencia de Datos (UBA)
[Portfolio](https://rociodominguez.vercel.app/) · [LinkedIn](https://linkedin.com/in/rociojdominguez)
