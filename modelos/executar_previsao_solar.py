import requests
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import pytz
import os

# === 1. Coordenadas de Tucuruí ===
latitude = -3.7657
longitude = -49.6797

# === 2. URL com variáveis necessárias ===
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=shortwave_radiation,temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

# === 3. Requisição ===
response = requests.get(url)
print("🔍 Status da resposta:", response.status_code)
print("📡 URL requisitada:", response.url)

try:
    data = response.json()
    if "hourly" not in data:
        print("❌ A chave 'hourly' não está presente no JSON!")
        print(data)
        exit()
    else:
        print("✅ Chave 'hourly' encontrada com sucesso.")
except Exception as e:
    print("❌ Erro ao interpretar JSON:", e)
    print(response.text)
    exit()

# === 4. Converter para DataFrame ===
df = pd.DataFrame(data['hourly'])
df['time'] = pd.to_datetime(df['time'])

# === 5. Solicitar data desejada no terminal ===
hoje = datetime.now().date()
data_limite = hoje + timedelta(days=16)
print("📆 Informe a data da previsão desejada (AAAA-MM-DD), até:", data_limite)
data_input = input("Data: ").strip()

try:
    data_alvo = datetime.strptime(data_input, "%Y-%m-%d").date()
    if not (hoje <= data_alvo <= data_limite):
        raise ValueError("Data fora do intervalo permitido.")
except Exception as e:
    print(f"❌ Erro: {e}")
    exit(1)

print(f"📅 Gerando previsão para: {data_alvo}")

# === 6. Filtrar dados da data alvo entre 06h e 19h ===
df = df[(df['time'].dt.date == data_alvo) & (df['time'].dt.hour >= 6) & (df['time'].dt.hour <= 19)]

if df.empty:
    print(f"⚠️ Nenhum dado encontrado para {data_alvo} entre 06h e 19h.")
    exit()

# === 7. Converter radiação de Wh/m² para kJ/m² ===
df["Radiacao (KJ/m²)"] = df["shortwave_radiation"] * 3.6

# === 8. Renomear colunas ===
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

# === 9. Features esperadas pelo modelo ===
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[FEATURES]

# === 10. Carregar modelo e scaler com verificação ===
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
modelo_path = os.path.join(BASE_PATH, "modelohibrido_hist_gradient_boost.pkl")
scaler_path = os.path.join(BASE_PATH, "scalerhibrido_hist_gradient_boost.pkl")

if not os.path.exists(modelo_path):
    raise FileNotFoundError(f"❌ Arquivo do modelo não encontrado: {modelo_path}")
if not os.path.exists(scaler_path):
    raise FileNotFoundError(f"❌ Arquivo do scaler não encontrado: {scaler_path}")

modelo = joblib.load(modelo_path)
scaler = joblib.load(scaler_path)

# === 11. Predição ===
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled) / 1000  # Convertido de Wh para kWh

# === 12. Resultados ===
df_resultado = pd.DataFrame({
    "Hora": df["time"].dt.strftime("%H:%M"),
    "Previsao_Geracao_kWh": y_pred
})
df_resultado.to_csv("previsao_geracao_24h.csv", index=False)

# === 13. Total ===
total_kwh = y_pred.sum()
print(df_resultado)
print(f"\n🔆 Geração total prevista entre 06h e 19h: {total_kwh:.2f} kWh")
print("✅ Previsão salva em 'previsao_geracao_24h.csv'")
