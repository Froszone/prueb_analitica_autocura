## ÍNDICE
1. [Introducción](#introducción)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Analisis Exploratorio de Datos](#analisis-exploratorio-de-datos)
4. [Explorar Modelos](#explorar-modelos)
5. [Entrenamiento Modelo](#entrenamiento-del-modelo-con-todos-los-datos)
6. [Predicción](#predicción)



---

## INTRODUCCIÓN

El área de conciliación con el cliente es un área con gran impacto sobre el 
cliente y la organización, ya que es la encargada de velar para que los 
indicadores de cartera vencida y el valor de provisiones se encuentren dentro 
de márgenes sanos para la organización. Parte del trabajo de esta área consiste 
en no permitir que los clientes vencidos en sus cuotas o pagos se incrementen 
a través del tiempo, para lo cual, es importante la prevención del vencimiento 
de las obligaciones en las edades de mora más tempranas. Es por esto que el 
área de conciliación propuso anteriormente que una vez la obligación entra en 
mora, ésta sea gestionada enviando mensajes de texto (SMS), correos 
electrónicos y llamadas personalizadas. 


Esto ha incrementado considerablemente el costo de gestión, por lo que el área de conciliación 
quiere desarrollar un modelo analítico de auto-cura. 
El modelo de auto-cura tiene como objetivo predecir de manera oportuna, qué 
cliente que recién entra en mora, pagará su obligación, en menos de 15 días 
sin realizarle ningún tipo de gestión o solo realizando gestiones indirectas. 
Entiéndase gestión indirecta como gestiones de tipo masivo, es decir, SMS o 
correo electrónico (las cuales tienen un valor muy bajo). Este modelo permitirá 
determinar a qué clientes gestionar desde etapas más tempranas y, por 
consiguiente, disminuir los costos en gestiones innecesarias a clientes que 
realmente pagarían sin gestiones directas. En otras palabras, auto-cura se 
define como aquellos clientes que de manera oportuna (y sin contacto directo) 
se ponen al día en menos de 15 días (a partir del momento en que entran en 
mora). 

### Modelo de Gestión Actual

![Modelo Gestión Actual](raw_data\img\modelo_gestion_actual.png)

### Modelo de Gestión Propuesto

![Modelo GEstión Propuesto](raw_data\img\modelo_gestion_propuesto.png)

## Estructura del proyecto

Este proyecto agrupa el flujo de exploracion, entrenamiento e inferencia para el caso de autocura.

### Arbol general

```text
adjuntos_prueba_autocura/
|-- EDA/
|   `-- EDA.ipynb
|-- Exp_models/
|   |-- artefactos/
|   |-- best_xgb_params.json
|   `-- explorar_modelos.ipynb
|-- predict/
|   `-- Base_prueba_evaluado.csv
|-- raw_data/
|   |-- Base_entrenamiento.csv
|   |-- Base_prueba.csv
|   |-- Descrip_Variables.xlsx
|   `-- Prueba de conocimiento analitico.pdf
|-- venv/
|-- __pycache__/
|-- model_requirements.txt
|-- requirements_eda.txt
|-- train_model.py
`-- predict.py
```

### Descripcion por carpeta y archivo

### `raw_data/`

Contiene las fuentes de datos y material de apoyo:

- `Base_entrenamiento.csv`: dataset usado para entrenar el modelo.
- `Base_prueba.csv`: dataset usado para ejecutar inferencia.
- `Descrip_Variables.xlsx`: diccionario o descripcion de variables.
- `Prueba de conocimiento analitico.pdf`: documento de soporte del caso.

### `EDA/`

Contiene el notebook `EDA.ipynb`, orientado al analisis exploratorio inicial de los datos.

### `Exp_models/`

Agrupa los insumos y experimentos de modelacion:

- `explorar_modelos.ipynb`: notebook para comparar alternativas de modelos como Logistic Regression, Random Forest y XGBoost.
- `best_xgb_params.json`: archivo con los mejores hiperparametros seleccionados en el proceso con Optuna.
- `artefactos/`: carpeta destinada a guardar artefactos del modelo entrenado, como:
  - modelo serializado en formato `.joblib`
  - variables usadas en entrenamiento en formato `.json`
  - metadata del entrenamiento
  - importancias de variables en `.csv`

### `train_model.py`

Script de entrenamiento final del modelo XGBoost.

### `predict.py`

Script de inferencia sobre el conjunto de prueba.

### `predict/`

Directorio de salida para las predicciones generadas por `predict.py`. Contiene el archivo `Base_prueba_evaluado.csv` con la inferencia sobre la base de prueba.

### `model_requirements.txt`

Dependencias principales del flujo de modelado e inferencia, incluyendo:

### `requirements_eda.txt`

Dependencias minimas para el analisis exploratorio de datos.

## Analisis Exploratorio de Datos

### 1. Calidad de los datos

Se revisó: 
 - Dimensiones de la base
 - Tipos de datos
 - Valores Nulos
 - Duplicados 

### 2. Análisis de la variable Objetivo
#### Balance de clases 

Se encontró un desbalance moderado:
 - La clase 1 tiene el 31% de los datos
 - La clase 0 tiene el 69% de los datos

 Para este caso, no es necesario aplicar tecnicas de rebalanceo.

#### Proporción por ciclos

Se analizó la tasa de la autocur por ciclos para determinar estabilidad temporal.

![Auto Cura por ciclos](raw_data\img\proporcion_autocuro_ciclos.png)

Se concluyé que la tasa se mantiene relativamente estable entre ciclos.

### 3. Análisis de variables
#### Variables constantes

Se identificaron variables con un unico valor observado o con una proporcion de ceros del 100%, candidatas a exclusion del modelado:

| variable | tipo | nulos | unicos | pct_ceros |
|---|---|---:|---:|---:|
| segmentoestructural | str | 0 | 1 | 0.0 |
| subsegmentoestructural | str | 0 | 1 | 0.0 |
| cp_inicial_menos_saldo | float64 | 0 | 1 | 100.0 |
| cp_cuotas_falta | float64 | 0 | 1 | 100.0 |
| cp_nro_cuota | float64 | 0 | 1 | 100.0 |
| cp_valor_inicial | float64 | 0 | 1 | 100.0 |
| cp_cuota_sobre_saldo | float64 | 0 | 1 | 100.0 |
| cp_saldo_sobre_inicial | float64 | 0 | 1 | 100.0 |
| cp_esta_cuota_otro | int64 | 0 | 1 | 100.0 |
| cp_porc_valorcuot_ing | float64 | 0 | 1 | 100.0 |
| cp_saldo | float64 | 0 | 1 | 100.0 |
| cp_cuota_sobre_inicial | float64 | 0 | 1 | 100.0 |
| cp_porc_saldo_ing | float64 | 0 | 1 | 100.0 |
| cp_valor_cuota | float64 | 0 | 1 | 100.0 |
| banca_completa | int64 | 0 | 1 | 100.0 |

Se decide excluir estas variables del modelo dado que no son informativas (var = 0).

#### Variables de Gestión

Son variables con las que no se cuenta a la hora de realizar la predicción.

* gestiones_eficaces
* gestiones_prod
* mejor_gestion
* nro_gestiones

Se decide excluir estas variables.

#### Variables con alta concentración en cero o baja variabilidad

Identificar estás variables nor permite hacerles seguimiento durante el proceso de experimentación para determinar su aporte predictivo.

### 4. Relación Univariada con y

Se revisó las correlaciones con la variable objetivo. 

| variable | corr_y | corr_absoluta | Nombre variable | Descripcion variable |
|---|---:|---:|---|---|
| desv_sem | -0.243318 | 0.243318 | desv_sem | desviación estándar del máximo de moras en el ... |
| max_sem | -0.234419 | 0.234419 | max_sem | máximo días de mora en el semestre anterior |
| max_trim | -0.234079 | 0.234079 | max_trim | máximo días de mora en el trimestre anterior |
| max_bim | -0.223322 | 0.223322 | max_bim | máximo días de mora en el bimestre anterior |
| desv_trim | -0.220012 | 0.220012 | desv_trim | desviación estándar del máximo de moras en el ... |
| prom_trim | -0.213810 | 0.213810 | prom_trim | promedio del máximo de moras en el trimestre a... |
| prom_bim | -0.207218 | 0.207218 | prom_bim | promedio del máximo de moras en el bimestre an... |
| prom_sem | -0.205150 | 0.205150 | prom_sem | promedio del máximo de moras en el semestre an... |
| pc_cant_moras_30_ult_12_meses | -0.190447 | 0.190447 | pc_cant_moras_30_ult_12_meses | Cantidad de moras 30 en los últimos 12 meses <... |
| prom_mes_anterior | -0.181297 | 0.181297 | prom_mes_anterior | Promedio de los dias de mora en el mes anterior |
| max_mes_anterior | -0.181297 | 0.181297 | max_mes_anterior | días de mora máximo en el mes anterior |
| pc_cant_moras_30_ult_3_meses | -0.181012 | 0.181012 | pc_cant_moras_30_ult_3_meses | Cantidad de moras 30 en los últimos 3 meses = ... |



![Relacion Univariada](raw_data\img\relacion_univariada_y.png)



Se concluye y como era de esperarse que las variables asociadas con el histórico de mora tienen la señal más clara de relación con la variable objetivo.

### 5. Correlación entre variables predictoras

Detectar redundancia de variables y posibles problemas de multicolinealidad.

![Correlación](raw_data\img\corr_mtrz.png)

Se evidencia que las variables provenientes de una misma familia de variables tienden a estar muy correlacionadas. Este elemento es clave para el análisis de la importancia de variables.

## Explorar Modelos

En la fase de modelado inicial como exploración de modelos, se probaron:

- LogisticRegresion
- RandomForest
- XGBoost

### Selección de variables

La selección se realizó conforme a la información provista por el EDA.

- Eliminar variables constantes
- Eliminar variables por fuga de información 
- Excluir variables de identificación

### Definir Pipeline de procesamiento y grilla inicial

Se definió tanto el pipeline de procesamiento como la grilla inicial para la selección del mejor modelo

### Resultados y Elección Modelo

Los resultados obtenidos después de la primera ronda de búsqueda de hiperparámetros y entrenamiento de los modelos:

| model_name | best_val_auc | mean_val_auc | std_val_auc | best_train_auc | mean_train_auc | std_train_auc | best_params |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost | 0.80 | 0.78 | 0.01 | 0.93 | 0.84 | 0.04 | {'n_estimators': 500, 'max_depth': 4, 'learning_rate': ...} |
| RandomForest | 0.80 | 0.77 | 0.02 | 0.98 | 0.88 | 0.06 | {'n_estimators': 300, 'max_depth': 12, 'min_samples_leaf': ...} |
| LogisticRegression | 0.71 | 0.71 | 0.00 | 0.71 | 0.71 | 0.00 | {'model__C': 10.0, 'model__class_weight': 'balanced', ...} |

Dados los resultados anteriores, se concluyé que el modelo lineal no es suficiente. Se evidencia una mejora sustancial de los modelos No lineales. Los modelo RandomForest y XGBoost muestran valores similares en validación, pero XGBoost mostró menor tendencia al Sobreajuste.

### Ajuste Fino de hiperparámetros con Optuna

Se amplió la busqueda de hiperparámetros con Optuna para optimizar XGBoost. Se realizó media CV estratificada para obtener una estimación robusta del desempeño del modelo.

Se obtuvo un valor de auc = 0.7991

#### Importancia de variables 

![Importancia de variables](raw_data\img\feature_importance.png)

Se evidencia que las variables más importantes son las relacionadas con el histórico de mora.

### Explicabilidad con SHAP

Se utilizó Shap para entender las relaciones de las variables con los umbrales de decisiones y la variable respuesta.

![SHAP](raw_data\img\expli_shap.png)


## Entrenamiento del modelo con todos los datos

En el archivo train_model.py se realizó el entrenamiento del modelo con el 100% de los datos de la base de entrenamiento y con los hiperparámetros de Optuna.

## Predicción

El archivo predict.py permite cargar un modelo serializado y realizar la inferencia.













