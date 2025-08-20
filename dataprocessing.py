import pandas as pd

# Cargar el archivo (descargado previamente en CSV)
df = pd.read_csv("Crimes_-_2001_to_Present_20250611.csv")  # Renombra según tu archivo

# Ver las primeras filas
print(df.head())

# Ver resumen de columnas y tipos de datos
print(df.info())

df = df[[
    'ID', 'Case Number', 'IUCR', 'Primary Type', 'Date', 'District',
    'Latitude', 'Longitude'
]]

# Eliminar duplicados y registros sin coordenadas
df.drop_duplicates(inplace=True)
df.dropna(subset=['Latitude', 'Longitude', 'Date'], inplace=True)

# Convertir columna 'date' a formato datetime
df[('Date')] = pd.to_datetime(df['Date'], errors='coerce')

df['year'] = df['Date'].dt.year
df['month'] = df['Date'].dt.month
df['day'] = df['Date'].dt.day
df['day_of_week'] = df['Date'].dt.dayofweek
df['hour'] = df['Date'].dt.hour
df['minute'] = df['Date'].dt.minute
df['week_of_year'] = df['Date'].dt.isocalendar().week
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

import numpy as np

# Distancia al centro aproximado (puedes ajustar lat/lon del centro)
city_center = (41.8781, -87.6298)
df['distance_to_center'] = np.sqrt(
    (df['Latitude'] - city_center[0])**2 +
    (df['Longitude'] - city_center[1])**2
)

# Coordenadas rotadas como en el paper (30°, 45°, 60°)
theta = np.radians([30, 45, 60])
for angle in theta:
    df[f'rot_x_{int(np.degrees(angle))}'] = df['Longitude'] * np.cos(angle) + df['Latitude'] * np.sin(angle)
    df[f'rot_y_{int(np.degrees(angle))}'] = -df['Longitude'] * np.sin(angle) + df['Latitude'] * np.cos(angle)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['crime_code'] = le.fit_transform(df['Primary Type'])  # o usa 'iucr'

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[['Latitude', 'Longitude', 'distance_to_center']] = scaler.fit_transform(df[['Latitude', 'Longitude', 'distance_to_center']])

df.to_csv("chicago_crime_clean.csv", index=False)
