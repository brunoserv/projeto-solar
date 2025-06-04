import pandas as pd
import numpy as np
import joblib
import requests
from datetime import datetime
import pytz

# === 1. Buscar previsão meteorológica da API ===
latitude = -3.7638954741820703
longitude = -38.57474629371734
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,direct_radiation,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

response = requests.get(url)
data = response.json()
df = pd.DataFrame(data["hourly"])
df["time"] = pd.to_datetime(df["time"])

# === 2. Filtrar só entre 06h e 19h do dia seguinte ===
tz = pytz.timezone("America/Belem")
amanha = datetime.now(tz).date() + pd.Timedelta(days=1)
df = df[(df["time"].dt.date == amanha) & (df["time"].dt.hour >= 6) & (df["time"].dt.hour <= 19)]

# === 3. Ajustar colunas conforme o modelo ===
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
df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["Pressao Max. (hPa)"] = df["Pressao Ins. (hPa)"]
df["Pressao Min. (hPa)"] = df["Pressao Ins. (hPa)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month

# === 4. Selecionar as 9 features usadas no modelo ===
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[FEATURES]

# === 5. Carregar scaler e modelo ===
scaler = joblib.load("scaler_hist_gradient_boost.pkl")
modelo = joblib.load("modelo_hist_gradient_boost.pkl")
X_scaled = scaler.transform(X)

# === 6. Previsão ===
y_pred = modelo.predict(X_scaled)

# === 7. Resultado final ===
horas = df["time"].dt.strftime("%H:%M").tolist()
df_resultado = pd.DataFrame({
    "Hora": horas,
    "Geração_Prevista_Wh": y_pred,
    "Geração_Prevista_kWh": y_pred / 1000
})

# === 8. Geração total do dia ===
geracao_total_kwh = df_resultado["Geração_Prevista_kWh"].sum()

# === 9. Salvar CSV ===
nome_arquivo = f"geracao_prevista_amanha_{amanha}.csv"
df_resultado.to_csv(nome_arquivo, index=False)

# === 10. Exibir no console ===
print("🔆 Previsão de geração solar para amanhã:")
print(df_resultado)
print(f"\n⚡ Geração total estimada: {geracao_total_kwh:.2f} kWh")
print(f"✅ CSV salvo como: {nome_arquivo}")
