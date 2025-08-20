import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
# Para K-Means (si decides implementar la agrupación de coordenadas)
from sklearn.cluster import KMeans

# Ruta a tu archivo CSV descargado
file_path = 'Crimes_-_2001_to_Present_20250611.csv'

# Cargar el dataset. Puede tomar un tiempo debido a su tamaño.
# Considera usar 'low_memory=False' si tienes problemas de dtype inferencia.
try:
    df = pd.read_csv(file_path, low_memory=False)
    print(f"Dataset cargado. Filas: {df.shape[0]}, Columnas: {df.shape[1]}")
except Exception as e:
    print(f"Error al cargar el archivo: {e}")
    print("Asegúrate de que la ruta del archivo sea correcta y el archivo exista.")

# Mostrar las primeras filas y la información del dataset
print("\nPrimeras 5 filas del dataset:")
print(df.head())
print("\nInformación del dataset:")
df.info()

# Renombrar columnas para estandarizar según la Tabla 2 del documento
# Mapeo de nombres de columnas del dataset de Chicago a los nombres estandarizados
column_mapping = {
    'ID': 'ID',
    'Case Number': 'INumber',
    'IUCR': 'ICode', # IUCR es el código de reporte de crimen
    'Date': 'Date',
    'Arrest': 'Arrest', # No en la Tabla 2, pero útil
    'Domestic': 'Domestic', # No en la Tabla 2, pero útil
    'Beat': 'District', # 'Beat' es similar a 'District'
    'X Coordinate': 'X',
    'Y Coordinate': 'Y',
    'Primary Type': 'Category', # Tipo de crimen
    'Description': 'Description', # No en la Tabla 2, pero útil
    'Location Description': 'Location_Description', # No en la Tabla 2, pero útil
    'Ward': 'Ward', # No en la Tabla 2
    'Community Area': 'Community_Area', # No en la Tabla 2
    'FBI Code': 'FBI_Code', # Código FBI, relacionado con ICode
    'Year': 'Year_Original', # Renombrar para no confundir con Year_Derived
    'Updated On': 'Updated_On',
    'Latitude': 'Latitude', # Utilizaremos estas para el geoanálisis
    'Longitude': 'Longitude'
}

df = df.rename(columns=column_mapping)

# Seleccionar solo las columnas comunes mencionadas en la Tabla 2 del documento,
# más algunas adicionales que son útiles para el análisis
common_cols = ['ID', 'INumber', 'ICode', 'Date', 'District', 'X', 'Y', 'Category',
               'Latitude', 'Longitude', 'Arrest', 'Domestic', 'Year_Original']
df = df[common_cols]

# Eliminar filas con valores faltantes
print(f"\nFilas antes de eliminar NAs: {df.shape[0]}")
df.dropna(inplace=True)
print(f"Filas después de eliminar NAs: {df.shape[0]}")

# Eliminar filas duplicadas
print(f"\nFilas antes de eliminar duplicados: {df.shape[0]}")
df.drop_duplicates(inplace=True)
print(f"Filas después de eliminar duplicados: {df.shape[0]}")

# Convertir la columna 'Date' a formato datetime
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
df.dropna(subset=['Date'], inplace=True) # Eliminar filas donde la conversión de fecha falló

# Extraer atributos de fecha y hora (Tabla 3 del documento)
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['dayOfWeek'] = df['Date'].dt.dayofweek # Lunes=0, Domingo=6
df['dayOfMonth'] = df['Date'].dt.day
df['dayOfYear'] = df['Date'].dt.dayofyear
df['weekOfMonth'] = (df['Date'].dt.day - 1) // 7 + 1
df['weekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
df['Hour'] = df['Date'].dt.hour
df['Minute'] = df['Date'].dt.minute

# Derivar atributos adicionales de tiempo (Tabla 3)
df['Hour_Zone'] = pd.cut(df['Hour'], bins=[-1, 5, 11, 17, 23], labels=['Noche', 'Mañana', 'Tarde', 'Noche_Tarde'], right=True)
df['Business_Hour'] = df['Hour'].apply(lambda x: 1 if 9 <= x <= 17 else 0) # 9 AM - 5 PM
df['Weekend'] = df['dayOfWeek'].apply(lambda x: 1 if x >= 5 else 0) # Sábado=5, Domingo=6

# Para 'Holiday', se necesitaría un dataset externo de días festivos de Chicago/USA.
# Por simplicidad, lo omitiremos en este ejemplo, pero se podría integrar si se tiene la data.
df['Holiday'] = 0 # Placeholder, asumir 0 (no festivo)

# Para 'Season', se puede derivar del mes
def get_season(month):
    if month in [12, 1, 2]: return 'Invierno'
    if month in [3, 4, 5]: return 'Primavera'
    if month in [6, 7, 8]: return 'Verano'
    if month in [9, 10, 11]: return 'Otoño'
df['Season'] = df['Month'].apply(get_season)

print("\nColumnas después de ingeniería de características de tiempo:")
print(df[['Date', 'Year', 'Month', 'Hour', 'dayOfWeek', 'Season', 'Weekend']].head())

# Para el atributo 'Cluster' usando K-Means en X e Y
# Eliminar filas con NaN en X o Y antes de K-Means
df_coords = df.dropna(subset=['X', 'Y']).copy()

if not df_coords.empty:
    # Usar un subconjunto más pequeño si el dataset es demasiado grande para K-Means
    # O muestrear los datos si el entrenamiento es muy lento
    sample_size = min(100000, len(df_coords)) # Usar un máximo de 100,000 muestras
    df_kmeans_sample = df_coords.sample(n=sample_size, random_state=42)

    # El documento menciona 50 clusters, pero para un dataset tan grande, puede ser computacionalmente intensivo.
    # Usaremos un número más pequeño para el ejemplo.
    n_clusters = 10 # Puedes ajustar este número
    print(f"\nRealizando K-Means con {n_clusters} clusters en {len(df_kmeans_sample)} muestras...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10) # n_init para evitar warnings
    df_kmeans_sample['Cluster'] = kmeans.fit_predict(df_kmeans_sample[['X', 'Y']])

    # Mapear los clusters de vuelta al DataFrame original
    # Esto es una simplificación; en un caso real, entrenarías KMeans en todo el dataset
    # o usarías un modelo pre-entrenado para predecir en el dataset completo.
    # Aquí, simplemente unimos el cluster a las filas muestreadas.
    df = df.merge(df_kmeans_sample[['ID', 'Cluster']], on='ID', how='left')
    df['Cluster'].fillna(-1, inplace=True) # Rellenar NaN para filas no muestreadas
    df['Cluster'] = df['Cluster'].astype(int)
    print("Agrupación K-Means completada.")
else:
    df['Cluster'] = -1 # Si no hay coordenadas válidas
    print("No hay coordenadas válidas para K-Means.")

# Atributos de rotación (simplificado conceptualmente)
# El documento menciona Rot30_X, Rot45_Y, etc.
# Esto implica transformaciones de coordenadas Cartesianas a Polares o rotaciones.
# Para una implementación completa, necesitarías funciones matemáticas para rotaciones.
# Aquí, simplemente creamos placeholders o transformaciones simples.
df['Radius'] = np.sqrt(df['X']**2 + df['Y']**2) # Distancia desde un origen
df['Angle'] = np.arctan2(df['Y'], df['X']) # Ángulo

# Placeholder para atributos rotados.
# En una implementación real, calcularías esto:
# df['Rot30_X'] = df['X'] * np.cos(np.deg2rad(30)) - df['Y'] * np.sin(np.deg2rad(30))
# df['Rot30_Y'] = df['X'] * np.sin(np.deg2rad(30)) + df['Y'] * np.cos(np.deg2rad(30))
# ... y así sucesivamente para 45 y 60 grados.
df['Rot30_X'] = df['X'] # Simplificación
df['Rot30_Y'] = df['Y'] # Simplificación
df['Rot45_X'] = df['X'] # Simplificación
df['Rot45_Y'] = df['Y'] # Simplificación
df['Rot60_X'] = df['X'] # Simplificación
df['Rot60_Y'] = df['Y'] # Simplificación

print("\nColumnas después de ingeniería de características de coordenadas (simplificado):")
print(df[['X', 'Y', 'Cluster', 'Radius', 'Angle']].head())

# Codificar la variable objetivo 'Category' (tipo de crimen)
le_category = LabelEncoder()
df['Category_Encoded'] = le_category.fit_transform(df['Category'])
print(f"\nCategorías de crimen originales: {le_category.classes_[:5]}...")
print(f"Categorías de crimen codificadas (primeras 5 filas): {df['Category_Encoded'].head()}")

# Codificar otras variables categóricas (como 'Season', 'Hour_Zone')
le_season = LabelEncoder()
df['Season_Encoded'] = le_season.fit_transform(df['Season'])

le_hour_zone = LabelEncoder()
df['Hour_Zone_Encoded'] = le_hour_zone.fit_transform(df['Hour_Zone'])

# --- INICIO DE LA CORRECCIÓN ---
# Manejo más robusto de la columna 'District' para codificación
try:
    # Asegurarse de que la columna 'District' sea una Serie de tipo string
    # Esto maneja casos donde los elementos pueden ser de tipos mixtos o no escalares.
    district_series = df['District'].astype(str)

    # Intentar convertir 'District' a numérico.
    # Usar errors='coerce' para convertir valores no numéricos a NaN.
    numeric_district = pd.to_numeric(district_series, errors='coerce')

    # Si la mayoría de los valores son numéricos (menos del 50% son NaN después de coerce),
    # lo consideramos numérico. De lo contrario, LabelEncode los valores originales de cadena.
    if numeric_district.isnull().sum() / len(numeric_district) < 0.5:
        df['District_Encoded'] = numeric_district
        print("Columna 'District' tratada como numérica (con coerciones a NaN para no-numéricos).")
    else:
        # Si no es predominantemente numérico, o si la conversión falló significativamente,
        # tratarlo como categórico y aplicar LabelEncoder a la versión string.
        print("Columna 'District' contiene valores no numéricos predominantes, tratando como categórica.")
        le_district = LabelEncoder()
        df['District_Encoded'] = le_district.fit_transform(district_series)

except Exception as e:
    # Fallback en caso de cualquier otro error inesperado, tratar como categórico.
    print(f"Error inesperado al procesar 'District': {e}. Tratando como categórica.")
    le_district = LabelEncoder()
    df['District_Encoded'] = le_district.fit_transform(df['District'].astype(str)) # Asegurar string para fallback
# --- FIN DE LA CORRECCIÓN ---

print("\nColumnas categóricas después de la codificación:")
print(df[['Category', 'Category_Encoded', 'Season', 'Season_Encoded', 'Hour_Zone', 'Hour_Zone_Encoded']].head())


# Seleccionar las características numéricas para escalado
# Excluir 'ID', 'INumber', 'Date', 'Category', 'Year_Original' y las ya codificadas
features_to_scale = [
    'Year', 'Month', 'dayOfWeek', 'dayOfMonth', 'dayOfYear', 'weekOfMonth',
    'weekOfYear', 'Hour', 'Minute', 'Business_Hour', 'Weekend', 'Holiday',
    'X', 'Y', 'Latitude', 'Longitude', 'Radius', 'Angle',
    'Rot30_X', 'Rot30_Y', 'Rot45_X', 'Rot45_Y', 'Rot60_X', 'Rot60_Y'
]

# Asegurarse de que todas las columnas existan antes de seleccionarlas
features_to_scale = [col for col in features_to_scale if col in df.columns]

# Añadir las columnas codificadas que son numéricas y no son la variable objetivo
features_to_scale.extend(['Cluster', 'District_Encoded', 'Season_Encoded', 'Hour_Zone_Encoded'])

# Eliminar duplicados si se agregaron por error
features_to_scale = list(set(features_to_scale))

# Crear un DataFrame solo con las características a escalar para evitar modificar las originales
df_scaled = df[features_to_scale].copy()

scaler = StandardScaler()
df_scaled[features_to_scale] = scaler.fit_transform(df_scaled[features_to_scale])

# Reemplazar las columnas originales con las escaladas en el DataFrame principal
for col in features_to_scale:
    df[col] = df_scaled[col]

print("\nCaracterísticas después del escalado (primeras 5 filas de algunas):")
print(df[['X', 'Y', 'Hour', 'Month', 'Year']].head())

# Definir características (X) y variable objetivo (y)
# Usar las características procesadas y la categoría de crimen codificada
# Excluir columnas de ID, texto original, y la categoría original
X = df.drop(columns=['ID', 'INumber', 'Date', 'Category', 'Year_Original', 'Category_Encoded',
                     'Season', 'Hour_Zone', 'District']) # Excluir las originales y la objetivo
y = df['Category_Encoded']

# Asegurarse de que X solo contenga columnas numéricas
X = X.select_dtypes(include=np.number)

print(f"\nDimensiones de X antes de la selección de características: {X.shape}")

# Calcular la Información Mutua
# Puede tomar un tiempo debido al tamaño del dataset
print("Calculando Información Mutua (esto puede tardar)...")
mi_scores = mutual_info_classif(X, y, random_state=42)
mi_series = pd.Series(mi_scores, index=X.columns)
mi_series = mi_series.sort_values(ascending=False)

print("\nTop 20 características por Información Mutua:")
print(mi_series.head(20))

# Seleccionar características basándose en un umbral o un número fijo de top features
# El documento menciona que las top 10 características comunes son:
# ICode, Radius, Rot30_X, Rot60_X, Rot45_Y, Rot60_Y, Rot30_Y, Angle, Y, X
# Aquí usaremos un umbral o un número de características basado en los resultados de MI
# Para este ejemplo, seleccionaremos las top N características más importantes.
num_top_features = 20 # Puedes ajustar este número
selected_features = mi_series.head(num_top_features).index.tolist()

X_selected = X[selected_features]

print(f"\nCaracterísticas seleccionadas para el modelado: {X_selected.columns.tolist()}")
print(f"Dimensiones de X después de la selección de características: {X_selected.shape}")


# Ejemplo de EDA: Tendencias de crímenes por año
plt.figure(figsize=(12, 6))
df['Year'].value_counts().sort_index().plot(kind='line', marker='o', color='red')
plt.title('Tendencia de Crímenes por Año en Chicago')
plt.xlabel('Año')
plt.ylabel('Número de Crímenes')
plt.grid(True)
plt.show()

# Ejemplo de EDA: Tendencias de crímenes por mes
plt.figure(figsize=(10, 5))
df['Month'].value_counts().sort_index().plot(kind='line', marker='o', color='blue')
plt.title('Tendencia de Crímenes por Mes en Chicago')
plt.xlabel('Mes')
plt.ylabel('Número de Crímenes')
plt.xticks(range(1, 13), ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'])
plt.grid(True)
plt.show()

# Ejemplo de EDA: Top 10 tipos de crimen
plt.figure(figsize=(12, 7))
df['Category'].value_counts().head(10).plot(kind='barh', color='purple')
plt.title('Top 10 Tipos de Crímenes en Chicago')
plt.xlabel('Número de Crímenes')
plt.ylabel('Tipo de Crimen')
plt.gca().invert_yaxis() # Para tener el más alto arriba
plt.show()

# Visualización adicional: Tendencias de crímenes por día de la semana
plt.figure(figsize=(10, 5))
df['dayOfWeek'].value_counts().sort_index().plot(kind='line', marker='o', color='green')
plt.title('Tendencia de Crímenes por Día de la Semana en Chicago')
plt.xlabel('Día de la Semana (0=Lunes, 6=Domingo)')
plt.ylabel('Número de Crímenes')
plt.xticks(range(7), ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom'])
plt.grid(True)
plt.show()

# Visualización adicional: Tendencias de crímenes por hora
plt.figure(figsize=(12, 6))
df['Hour'].value_counts().sort_index().plot(kind='line', marker='o', color='orange')
plt.title('Tendencia de Crímenes por Hora en Chicago')
plt.xlabel('Hora del Día (0-23)')
plt.ylabel('Número de Crímenes')
plt.xticks(range(0, 24))
plt.grid(True)
plt.show()

# Visualización adicional: Tendencias de crímenes por distrito (Top 15)
# Asegúrate de que 'District' o 'District_Encoded' sea la columna correcta para el análisis
# Si 'District' es numérico y representa los distritos, úsalo directamente.
# Si 'District' es categórico y se codificó a 'District_Encoded', usa la codificada.
# Aquí asumimos que 'District' es el identificador relevante para la visualización.
plt.figure(figsize=(14, 7))
df['District'].value_counts().head(15).plot(kind='bar', color='teal')
plt.title('Top 15 Distritos Policiales con Más Crímenes en Chicago')
plt.xlabel('Distrito Policial')
plt.ylabel('Número de Crímenes')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y')
plt.tight_layout()
plt.show()