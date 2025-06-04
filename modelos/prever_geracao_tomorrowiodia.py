import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
import joblib

# === 1. Coordenadas de Tucuruí ===
latitude = -3.7657
longitude = -49.6797
api_key = "XzXTgqZDVmszSmUN50KHQnX1c7GzhHS9"  # Substitua pela sua chave válida

# === 2. Solicitação de dados ao Tomorrow.io ===
url = f"https://api.tomorrow.io/v4/timelines"
params = {
    "location": f"{latitude},{longitude}",
    "fields": [
        "temperature", "humidity", "dewPoint", "windGust", "windSpeed",
        "cloudCover", "solarGHI"
    ],
    "timesteps": "1h",
    "startTime": datetime.utcnow().replace(minute=0, second=0, microsecond=0).isoformat() + "Z",
    "endTime": (datetime.utcnow() + timedelta(days=2)).replace(minute=0, second=0, microsecond=0).isoformat() + "Z",
    "timezone": "America/Belem",
    "apikey": api_key
}

response = requests.get(url, params=params)
data = response.json()

# === 3. Verificação de sucesso da API ===
if "data" not in data:
    print("❌ Erro na resposta da API:")
    print(data)
    exit()

horas = data['data']['timelines'][0]['intervals']

# === 4. Construção do DataFrame ===
df = pd.DataFrame([{
    "Hora": h["startTime"],
    "Radiacao (KJ/m²)": h["values"].get("solarGHI", 0) * 3.6,  # W/m² → kJ/m²
    "Temp. Ins. (C)": h["values"]["temperature"],
    "Pressao Ins. (hPa)": 1005,  # valor médio fixo
    "Pto Orvalho Ins. (C)": h["values"]["dewPoint"],
    "Raj. Vento (m/s)": h["values"]["windGust"],
    "Umi. Ins. (%)": h["values"]["humidity"],
    "Vel. Vento (m/s)": h["values"]["windSpeed"]
} for h in horas])

# Conversão da hora e filtro de 06h às 19h do dia seguinte
df["Hora"] = pd.to_datetime(df["Hora"]).dt.tz_convert("America/Belem")
amanha = datetime.now(pytz.timezone("America/Belem")).date() + timedelta(days=1)
df = df[(df["Hora"].dt.date == amanha) & (df["Hora"].dt.hour >= 6) & (df["Hora"].dt.hour <= 19)]

# === 5. Colunas complementares ===
df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]

# Ordenar colunas conforme modelo treinado
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[FEATURES]

# === 6. Carregar scaler e modelo treinado ===
scaler = joblib.load("escalonador_hist_gradient_boost.pkl")
modelo = joblib.load("modelo_hist_gradient_boost.pkl")

# === 7. Previsão ===
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled)

# === 8. Resultado final ===
df_resultado = pd.DataFrame({
    "Hora": df["Hora"].dt.strftime("%Y-%m-%d %H:%M"),
    "Previsao_Geracao_kWh": y_pred / 1000  # Convertendo Wh para kWh
})

# === 9. Salvar e exibir ===
df_resultado.to_csv("previsao_geracao_dia_seguinte.csv", index=False)
print(df_resultado)

geracao_total = df_resultado["Previsao_Geracao_kWh"].sum()
print(f"\n🔆 Geração solar total prevista (06h–19h): {geracao_total:.2f} kWh")
print("✅ Previsão salva em 'previsao_geracao_dia_seguinte.csv'")
