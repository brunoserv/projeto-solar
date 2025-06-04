import requests
import pandas as pd

# === 1. Parâmetros ===
latitude = -3.7657
longitude = -49.6797
start_date = "2018-01-01"
end_date = "2023-12-31"
timezone = "America%2FBelem"

# === 2. URL corrigida com shortwave_radiation ===
url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={latitude}&longitude={longitude}"
    f"&start_date={start_date}&end_date={end_date}"
    f"&hourly=shortwave_radiation,temperature_2m,dew_point_2m,surface_pressure,"
    f"windgusts_10m,windspeed_10m,relative_humidity_2m"
    f"&timezone={timezone}"
)

# === 3. Requisição ===
response = requests.get(url)
print("🔍 Status da resposta:", response.status_code)
if response.status_code != 200:
    print("❌ Erro ao consultar a API.")
    print(response.json())
    exit()

data = response.json()

# === 4. Converter para DataFrame ===
df = pd.DataFrame(data["hourly"])
df["time"] = pd.to_datetime(df["time"])

# === 5. Conversão e padronização ===
df["Radiacao (KJ/m²)"] = df["shortwave_radiation"] * 3.6  # MJ/m² → kJ/m²

df = df.rename(columns={
    "temperature_2m": "Temp. Ins. (C)",
    "surface_pressure": "Pressao Ins. (hPa)",
    "dew_point_2m": "Pto Orvalho Ins. (C)",
    "windgusts_10m": "Raj. Vento (m/s)",
    "relative_humidity_2m": "Umi. Ins. (%)",
    "windspeed_10m": "Vel. Vento (m/s)"
})

df["Temp. Max. (C)"] = df["Temp. Ins. (C)"]
df["Temp. Min. (C)"] = df["Temp. Ins. (C)"]
df["ano"] = df["time"].dt.year
df["mes"] = df["time"].dt.month
df["dia"] = df["time"].dt.day
df["hora"] = df["time"].dt.hour

# === 6. Selecionar colunas compatíveis com modelo ===
colunas_finais = [
    "time", "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]

df_saida = df[colunas_finais]

# === 7. Salvar CSV ===
df_saida.to_csv("dados_historicos_openmeteo_2023.csv", index=False, encoding="utf-8-sig")
print("✅ Arquivo 'dados_historicos_openmeteo_2023.csv' salvo com sucesso.")
