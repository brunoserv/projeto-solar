import requests
import pandas as pd
from datetime import datetime
import pytz

# Coordenadas de Tucuruí
latitude = -3.7657
longitude = -49.6797

# === 1. Consultar a API da Open-Meteo com GHI ===
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=shortwave_radiation,temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

response = requests.get(url)
data = response.json()

# === 2. Converter em DataFrame ===
df = pd.DataFrame(data['hourly'])
df['time'] = pd.to_datetime(df['time'])

# === 3. Filtrar apenas o dia de amanhã entre 06:00 e 19:00 ===
tz = pytz.timezone("America/Belem")
amanha = datetime.now(tz).date() + pd.Timedelta(days=6)
df = df[(df['time'].dt.date == amanha) & (df['time'].dt.hour >= 6) & (df['time'].dt.hour <= 19)]

# === 4. Converter shortwave_radiation (GHI) de Wh/m² para kJ/m² ===
df["Radiacao (KJ/m²)"] = df["shortwave_radiation"] * 3.6

# === 5. Renomear demais colunas para o formato que o modelo espera ===
df = df.rename(columns={
    'temperature_2m': "Temp. Ins. (C)",
    'surface_pressure': "Pressao Ins. (hPa)",
    'dew_point_2m': "Pto Orvalho Ins. (C)",
    'windgusts_10m': "Raj. Vento (m/s)",
    'relative_humidity_2m': "Umi. Ins. (%)",
    'windspeed_10m': "Vel. Vento (m/s)",
    'winddirection_10m': "Dir. Vento (m/s)"
})

# === 6. Criar colunas derivadas necessárias ===
df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["Pressao Max. (hPa)"] = df["Pressao Ins. (hPa)"]
df["Pressao Min. (hPa)"] = df["Pressao Ins. (hPa)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month

# === 7. Selecionar colunas no formato do seu dataset ===
colunas = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)", "Pto Orvalho Ins. (C)",
    "Raj. Vento (m/s)", "Umi. Ins. (%)", "Temp. Max. (C)", "Vel. Vento (m/s)",
    "Temp. Min. (C)", "Pressao Max. (hPa)", "Pressao Min. (hPa)", "Dir. Vento (m/s)",
    "ano", "mes"
]
df_saida = df[colunas]

# === 8. Salvar ===
df_saida.to_csv("meteorologia_amanha_api_tucurui certo.csv", index=False)
print("✅ Arquivo meteorológico do dia seguinte salvo com sucesso.")
