import pandas as pd
from sqlalchemy import create_engine

# Sustituye 'tu_archivo.csv' por la ruta de tu archivo
csv_file = 'chicago_crime_clean.csv'
# Nombra tu nuevo archivo de base de datos SQLite
db_file = 'criminalistica_data.sqlite'

try:
    # Cargar el CSV en un DataFrame de pandas
    df = pd.read_csv(csv_file)
    print(f"Archivo CSV '{csv_file}' cargado con éxito.")

    # Crear la conexión a la base de datos SQLite.
    # Si el archivo no existe, lo creará.
    engine = create_engine(f'sqlite:///{db_file}')

    # Guardar el DataFrame en una tabla de la base de datos SQLite
    table_name = 'crimes'
    df.to_sql(table_name, con=engine, index=False, if_exists='replace')

    print(f"Datos guardados en la tabla '{table_name}' del archivo '{db_file}'.")

except FileNotFoundError:
    print(f"Error: El archivo '{csv_file}' no fue encontrado.")
except Exception as e:
    print(f"Ocurrió un error: {e}")



