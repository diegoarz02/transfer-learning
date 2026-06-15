# Detección de Melanoma con Transfer Learning (Inception-v3)

Proyecto de clasificación binaria de imágenes dermatoscópicas (**benigno** vs. **maligno**)
mediante *transfer learning* sobre la arquitectura **Inception-v3**, con un pipeline de
entrenamiento bifásico (extracción de características + *fine-tuning*) y un enfoque de
evaluación orientado al contexto clínico.

## Resumen de resultados

Evaluación sobre un conjunto de prueba independiente (200 imágenes, 100 por clase):

| Métrica       | Umbral 0.50 | Umbral óptimo (0.86) |
|---------------|:-----------:|:--------------------:|
| Accuracy      | 78.0 %      | —                    |
| F1-Score      | 0.817       | 0.851                |
| Sensibilidad  | 98.0 %      | 94.0 %               |
| Especificidad | 58.0 %      | 73.0 %               |
| AUC-ROC       | **0.896**   | **0.896**            |
| AUC-PR        | **0.885**   | **0.885**            |

El modelo prioriza la **sensibilidad** (solo 2 falsos negativos en 100 casos malignos),
criterio deseable en apoyo al diagnóstico oncológico, donde no detectar un melanoma real
es el error de mayor costo clínico. Mejora al modelo de referencia del curso en accuracy
(+3.5 pp), F1 (+0.036) y AUC-ROC (+0.062).

## Contenido del notebook

`Portafolio_Melanoma_InceptionV3.ipynb` desarrolla el proyecto completo:

1. Contexto clínico y justificación
2. Planteamiento del problema
3. Configuración del entorno
4. Adquisición y estructura del dataset
5. Análisis exploratorio de datos
6. Preprocesamiento y aumento de datos
7. Arquitectura Inception-v3 con transfer learning
8. Pipeline de entrenamiento bifásico
9. Análisis de convergencia
10. Evaluación clínica integral (matriz de confusión, ROC/PR, umbral óptimo)
11. Interpretabilidad con Grad-CAM
12. Inferencia visual sobre casos desconocidos
13. Comparativa con el modelo de referencia
14. Conclusiones y consideraciones de despliegue

## Estructura del proyecto

```
.
├── Portafolio_Melanoma_InceptionV3.ipynb   # Notebook principal
├── training_history.npy                    # Historial de entrenamiento
├── requirements.txt                        # Dependencias
└── README.md
```

> **Nota:** el dataset y los modelos entrenados (`*.keras`) no se incluyen en el
> repositorio por su tamaño. El notebook documenta cómo obtener los datos y
> reproducir el entrenamiento.

## Stack tecnológico

- Python · TensorFlow / Keras
- NumPy · scikit-learn
- Matplotlib · Seaborn

## Cómo reproducirlo

```bash
pip install -r requirements.txt
jupyter notebook Portafolio_Melanoma_InceptionV3.ipynb
```

El dataset debe ubicarse en `Data_Melanoma_Cancer/` con subcarpetas
`train/`, `validation/` y `test/`, cada una con las clases `benign/` y `malignant/`.

---

Autor: **Diego Araujo**
