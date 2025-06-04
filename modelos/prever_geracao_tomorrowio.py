import requests
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import pytz

# === CONFIGURAÇÕES ===
API_KEY = "XzXTgqZDVmszSmUN50KHQnX1c7GzhHS9"
LATITUDE = -3.7657
LONGITUDE = -49.6797

# === 1. Obter previsão meteorológica corrigida do Tomorrow.io ===
url = (
    f"https://api.tomorrow.io/v4/timelines?location={LATITUDE},{LONGITUDE}"
    f"&fields=temperature,humidity,pressureSurfaceLevel,dewPoint,windGust,windSpeed,windDirection,solarGHI"
    f"&timesteps=1h&units=metric&apikey={API_KEY}"
)

response = requests.get(url)
data = response.json()

# DEBUG: mostrar resposta bruta caso falhe
if "data" not in data:
    print("❌ Erro na resposta da API:")
    print(data)
    exit()

horas = data['data']['timelines'][0]['intervals']

# === 2. Converter resposta para DataFrame ===
df = pd.DataFrame([
    {
        "time": h["startTime"],
        "Radiacao (KJ/m²)": h["values"].get("solarGHI", 0) * 3.6,
        "Temp. Ins. (C)": h["values"].get("temperature"),
        "Pressao Ins. (hPa)": h["values"].get("pressureSurfaceLevel"),
        "Pto Orvalho Ins. (C)": h["values"].get("dewPoint"),
        "Raj. Vento (m/s)": h["values"].get("windGust"),
        "Umi. Ins. (%)": h["values"].get("humidity"),
        "Vel. Vento (m/s)": h["values"].get("windSpeed"),
        "Dir. Vento (m/s)": h["values"].get("windDirection")
    }
    for h in horas
])

# Conversões adicionais
df['time'] = pd.to_datetime(df['time'])
df = df[df['time'].dt.hour.between(6, 19)]
df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["Pressao Max. (hPa)"] = df["Pressao Ins. (hPa)"]
df["Pressao Min. (hPa)"] = df["Pressao Ins. (hPa)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month

# Reorganizar colunas como o modelo espera
colunas = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[colunas]

# === 3. Carregar scaler e modelo ===
scaler = joblib.load("escalonador_hist_gradient_boost.pkl")
modelo = joblib.load("modelo_hist_gradient_boost.pkl")

# === 4. Previsão ===
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled)

# === 5. Exportar previsão ===
df_resultado = pd.DataFrame({
    "Hora": df["time"].dt.strftime("%Y-%m-%d %H:%M"),
    "Previsao_Geracao_kWh": y_pred
})
df_resultado.to_csv("previsao_24h_tomorrowio.csv", index=False)

# === 6. Geração total prevista
print(df_resultado)
print(f"\n🔆 Geração solar total prevista (06h–19h): {y_pred.sum():.2f} kWh")
print("✅ Previsão salva em 'previsao_24h_tomorrowio.csv'")
