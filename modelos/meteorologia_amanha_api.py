import requests
import pandas as pd
from datetime import datetime
import pytz

# Coordenadas de Tucuruí
latitude = -3.7657
longitude = -49.6797

# Montar a URL de consulta à API
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,direct_radiation,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

# Fazer a requisição
response = requests.get(url)
data = response.json()

# Criar DataFrame com os dados
df = pd.DataFrame(data['hourly'])
df['time'] = pd.to_datetime(df['time'])

# Filtrar dados de amanhã, entre 06:00 e 19:00
tz = pytz.timezone("America/Belem")
amanha = datetime.now(tz).date() + pd.Timedelta(days=1)
df = df[(df['time'].dt.date == amanha) & (df['time'].dt.hour >= 6) & (df['time'].dt.hour <= 19)]

# Renomear colunas conforme o modelo espera
df = df.rename(columns={
    'direct_radiation': "Radiacao (KJ/m²)",
    'temperature_2m': "Temp. Ins. (C)",
    'surface_pressure': "Pressao Ins. (hPa)",
    'dew_point_2m': "Pto Orvalho Ins. (C)",
    'windgusts_10m': "Raj. Vento (m/s)",
    'relative_humidity_2m': "Umi. Ins. (%)",
    'windspeed_10m': "Vel. Vento (m/s)",
    'winddirection_10m': "Dir. Vento (m/s)"
})

# Criar colunas derivadas
df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["Pressao Max. (hPa)"] = df["Pressao Ins. (hPa)"]
df["Pressao Min. (hPa)"] = df["Pressao Ins. (hPa)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month

# Reorganizar colunas
colunas = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)", "Pto Orvalho Ins. (C)",
    "Raj. Vento (m/s)", "Umi. Ins. (%)", "Temp. Max. (C)", "Vel. Vento (m/s)",
    "Temp. Min. (C)", "Pressao Max. (hPa)", "Pressao Min. (hPa)", "Dir. Vento (m/s)",
    "ano", "mes"
]
df_saida = df[colunas]

# Salvar CSV
df_saida.to_csv("meteorologia_amanha_api_tucurui.csv", index=False)
print("✅ Arquivo salvo: meteorologia_amanha_api_tucurui.csv")
