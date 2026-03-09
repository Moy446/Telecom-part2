# Predicción de Churn de Clientes (Telecom)

Este proyecto analiza datos de clientes de telecomunicaciones para **predecir el churn** (cancelación del servicio) a partir de variables demográficas, de contrato, facturación y servicios contratados.

## Propósito Del Análisis

El objetivo principal es **identificar qué factores explican la cancelación de clientes** y construir modelos de clasificación que permitan:

- Estimar la probabilidad de churn de un cliente.
- Detectar variables clave para estrategias de retención.
- Comparar modelos y seleccionar el más útil para el problema.

En este análisis se evalúan principalmente **KNN** y **Random Forest**, con resultados orientados tanto a desempeño predictivo como a interpretabilidad de variables.


## Preparación De Datos

### 1. Carga Y Revisión Inicial

Se cargan los datos tratados y se revisa la estructura con `df.info()` para validar tipos de datos, columnas y posibles nulos.

### 2. Clasificación De Variables

Durante el análisis se trabajan dos grupos principales:

- Variables categóricas (ejemplos):
	`internet_InternetService`, `account_Contract`, `account_PaymentMethod`.
- Variables numéricas (ejemplos):
	`customer_SeniorCitizen`, `customer_tenure`, `account_Charges.Monthly`, `account_Charges.Total`, `cuentas_diarias`.

### 3. Codificación De Variables

Las variables categóricas se transforman con **one-hot encoding** usando `pd.get_dummies(...)` para que los algoritmos trabajen con datos numéricos.

### 4. Normalización

Para el modelo **KNN** se aplica `MinMaxScaler`, ya que este algoritmo depende de distancias y es sensible a escalas distintas entre variables.

### 5. División Entrenamiento/Prueba

Se separan variables predictoras (`X`) y objetivo (`y = Churn`) y luego se realiza `train_test_split` para evaluar generalización en datos no vistos.

## Modelización Y Decisiones Tomadas

### Modelos Utilizados

- **Decision Tree** (baseline interpretativo).
- **KNN** (modelo basado en proximidad).
- **Random Forest** (ensamble robusto y con importancia de variables).

### Balanceo De Clases

Se utiliza **NearMiss (undersampling)** para tratar el desbalanceo de la variable `Churn` y mejorar la capacidad del modelo para detectar la clase minoritaria.

### Justificación De Decisiones

- Se codifican variables categóricas para habilitar su uso en modelos de ML.
- Se normaliza para KNN por sensibilidad a magnitudes.
- Se prueba balanceo por la naturaleza desbalanceada del churn.
- Se compara más de un algoritmo para balancear desempeño y explicabilidad.
- Se incorpora análisis de importancia de variables para convertir resultados en acciones de negocio.

## EDA: Gráficos E Insights

Durante el análisis exploratorio se usan:

- Histogramas por categoría y `Churn` para ver distribución de cancelación.
- Boxplots de variables numéricas contra `Churn` para detectar diferencias de comportamiento.
- Mapa de calor de correlación para relaciones entre variables.
- Matriz de confusión para evaluar errores de clasificación.
- Gráfico de importancia de variables (Random Forest).

Insights observados:

- Menor antiguedad (`customer_tenure`) suele asociarse con mayor churn.
- Cargos mensuales altos (`account_Charges.Monthly`) tienden a elevar la cancelación.
- Contratos de largo plazo se asocian con menor churn frente a planes mensuales.
- Variables de servicio y facturación aportan señal relevante para el modelo.

## Instrucciones De Ejecución

### 1. Requisitos

Se recomienda Python 3.10+ y un entorno virtual.

### 2. Instalar Bibliotecas

Ejecuta en terminal:

```bash
pip install pandas seaborn plotly matplotlib scikit-learn imbalanced-learn jupyter
```

### 3. Ubicación Del Dataset

Verifica que el archivo exista en:

- `data/datos_tratados.csv`

En el notebook, para evitar errores de ruta, usa preferentemente:

```python
df = pd.read_csv('data/datos_tratados.csv')
```

### 4. Ejecutar El Cuaderno

Abre y ejecuta:

- `challenge_3_telecom_2.ipynb`

Puedes correr todas las celdas en orden para reproducir:

- preparación de datos,
- EDA,
- entrenamiento de modelos,
- evaluación de métricas,
- importancia de variables.

## Métricas A Revisar

Para comparar modelos, prioriza:

- `accuracy`
- `precision`
- `recall`
- `f1-score`

En problemas de churn, `recall` y `f1-score` suelen ser especialmente importantes para no dejar escapar clientes en riesgo.

## Resultado Esperado

El análisis permite identificar clientes con mayor probabilidad de cancelación y variables clave para diseñar acciones de retención, como:

- campañas para clientes nuevos,
- incentivos a contratos de largo plazo,
- ajustes en estrategias de precio/valor percibido.
