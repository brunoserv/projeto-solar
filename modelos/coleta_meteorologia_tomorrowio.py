import requests
import pandas as pd
from datetime import datetime, timedelta

# CONFIGURAÇÕES
API_KEY = "XzXTgqZDVmszSmUN50KHQnX1c7GzhHS9"  # 🔑 Substitua pela sua chave da Tomorrow.io
LAT = -3.7656    # 🌍 Latitude de Tucuruí
LON = -49.6797   # 🌍 Longitude de Tucuruí

# PARÂMETROS DA REQUISIÇÃO
ENDPOINT = "https://api.tomorrow.io/v4/timelines"
start_time = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
end_time = start_time + timedelta(hours=24)

params = {
    "location": f"{LAT},{LON}",
    "fields": [
        "temperature", "dewPoint", "humidity", "windSpeed", "windGust",
        "pressureSurfaceLevel", "solarGHI", "uvIndex", "temperatureMax", "temperatureMin"
    ],
    "units": "metric",
    "timesteps": "1h",
    "startTime": start_time.isoformat() + "Z",
    "endTime": end_time.isoformat() + "Z",
    "apikey": API_KEY
}

# REQUISIÇÃO
response = requests.get(ENDPOINT, params=params)
data = response.json()

# PROCESSAMENTO DOS DADOS
intervals = data["data"]["timelines"][0]["intervals"]

dados_formatados = []
for h in intervals:
    valores = h["values"]
    dados_formatados.append({
        "DataHora": h["startTime"],
        "Radiacao (KJ/m²)": valores.get("solarGHI", 0) * 3.6,  # conversão de W/m² para KJ/m²
        "Temp. Ins. (C)": valores.get("temperature"),
        "Pressao Ins. (hPa)": valores.get("pressureSurfaceLevel"),
        "Pto Orvalho Ins. (C)": valores.get("dewPoint"),
        "Raj. Vento (m/s)": valores.get("windGust"),
        "Umi. Ins. (%)": valores.get("humidity"),
        "Temp. Max. (C)": valores.get("temperatureMax"),
        "Vel. Vento (m/s)": valores.get("windSpeed"),
        "Temp. Min. (C)": valores.get("temperatureMin"),
        "UV Index": valores.get("uvIndex")
    })

# CONVERSÃO PARA DATAFRAME
df = pd.DataFrame(dados_formatados)

# SALVA EM CSV
df.to_csv("meteorologia_amanha.csv", index=False, encoding='utf-8-sig')

print("✅ Arquivo 'meteorologia_amanha.csv' salvo com sucesso.")
