import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("chicago_crime_clean.csv")
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Crímenes por día de la semana
df['day_of_week'] = df['Date'].dt.dayofweek
df['day_of_week'].value_counts().sort_index().plot(kind='bar')
plt.title("Número de crímenes por día de la semana")
plt.xlabel("0=Lunes ... 6=Domingo")
plt.ylabel("Número de crímenes")
plt.show()


df['Primary Type'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 tipos de crimen")
plt.xlabel("Tipo")
plt.ylabel("Frecuencia")
plt.xticks(rotation=45)
plt.show()

df['District'].value_counts().sort_index().plot(kind='bar')
plt.title("Crímenes por distrito policial")
plt.xlabel("Distrito")
plt.ylabel("Número de crímenes")
plt.show()

import folium
from folium.plugins import HeatMap

m = folium.Map(location=[41.8781, -87.6298], zoom_start=11)
heat_data = [[row['Latitude'], row['Longitude']] for _, row in df.sample(10000).iterrows()]
HeatMap(heat_data).add_to(m)
m.save('crime_heatmap.html')

pd.crosstab(df['Primary Type'], df['day_of_week']).head(10).plot(kind='bar', stacked=True)
plt.title("Crímenes por tipo y día de la semana")
plt.ylabel("Frecuencia")
plt.xticks(rotation=45)
plt.show()

df.set_index('Date').resample('ME').size().plot()
plt.title("Tendencia mensual de crímenes")
plt.ylabel("Número de crímenes")
plt.show()
