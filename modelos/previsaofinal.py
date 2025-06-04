import requests
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import pytz

# === 1. Coordenadas de Tucuruí ===
latitude = -3.7657
longitude = -49.6797

# === 2. URL com variável válida: shortwave_radiation (equiv. GHI)
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=shortwave_radiation,temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

# === 3. Requisição e diagnóstico da resposta ===
response = requests.get(url)
print("🔍 Status da resposta:", response.status_code)
print("📡 URL requisitada:", response.url)

try:
    data = response.json()
    if "hourly" not in data:
        print("❌ A chave 'hourly' não está presente no JSON!")
        print("📨 Conteúdo retornado:")
        print(data)
        exit()
    else:
        print("✅ Chave 'hourly' encontrada com sucesso.")
except Exception as e:
    print("❌ Erro ao interpretar JSON:", e)
    print("📨 Conteúdo bruto:")
    print(response.text)
    exit()

# === 4. Converter dados para DataFrame ===
df = pd.DataFrame(data['hourly'])
df['time'] = pd.to_datetime(df['time'])

# === 5. Filtrar dados de amanhã entre 06h e 19h ===
tz = pytz.timezone("America/Belem")
amanha = datetime(2025, 5, 30).date()
df = df[(df['time'].dt.date == amanha) & (df['time'].dt.hour >= 6) & (df['time'].dt.hour <= 19)]

# === 6. Converter radiação de Wh/m² para kJ/m² ===
df["Radiacao (KJ/m²)"] = df["shortwave_radiation"] * 3.6

# === 7. Renomear colunas para compatibilidade com modelo ===
df = df.rename(columns={
    'temperature_2m': "Temp. Ins. (C)",
    'surface_pressure': "Pressao Ins. (hPa)",
    'dew_point_2m': "Pto Orvalho Ins. (C)",
    'windgusts_10m': "Raj. Vento (m/s)",
    'relative_humidity_2m': "Umi. Ins. (%)",
    'windspeed_10m': "Vel. Vento (m/s)",
    'winddirection_10m': "Dir. Vento (m/s)"
})

df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["Pressao Max. (hPa)"] = df["Pressao Ins. (hPa)"]
df["Pressao Min. (hPa)"] = df["Pressao Ins. (hPa)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month

# === 8. Selecionar features esperadas pelo modelo ===
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[FEATURES]

# === 9. Carregar scaler e modelo ===
scaler = joblib.load("escalonador_hist_gradient_boost.pkl")
modelo = joblib.load("modelo_hist_gradient_boost.pkl")

# === 10. Fazer predição ===
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled)

# === 11. Salvar resultados ===
df_resultado = pd.DataFrame({
    "Hora": df["time"].dt.strftime("%H:%M"),
    "Previsao_Geracao_kWh": y_pred
})
df_resultado.to_csv("previsao_geracao_24h.csv", index=False)

# === 12. Total diário
total_kwh = y_pred.sum()
print(df_resultado)
print(f"\n🔆 Geração total prevista entre 06h e 19h: {total_kwh:.2f} kWh")
print("✅ Previsão salva em 'previsao_geracao_24h.csv'")
