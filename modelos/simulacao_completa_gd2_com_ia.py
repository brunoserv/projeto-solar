# simulacao_completa_gd2.py

import pandas as pd
import numpy as np
import requests
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# === 1. Parâmetros e entrada do usuário ===
print("📆 Informe a data da previsão desejada (formato AAAA-MM-DD):")
hoje = datetime.now().date()
data_limite = hoje + timedelta(days=16)
data_input = input(f"Data (até {data_limite}): ").strip()
data_alvo = datetime.strptime(data_input, "%Y-%m-%d").date()

capacidade_bateria_kwh = float(input("🔋 Capacidade da bateria (kWh): "))
custo_bateria_reais = float(input("💰 Custo total da bateria (R$): "))
tarifa_rede_r_kwh = float(input("⚡ Tarifa da rede (R$/kWh): "))
percentual_fio_b = 0.35  # Padrão Equatorial

# === 2. Simular perfil de consumo GD2 ===
print("🔧 Gerando perfil de consumo...")
consumo_total_diario = 33.33
horas_pico = [18, 19, 20, 21, 22]
horas_restantes = [h for h in range(24) if h not in horas_pico]
pico_total = 0.80 * consumo_total_diario
fora_pico_total = 0.20 * consumo_total_diario
dist_pico = pico_total / len(horas_pico)
dist_fora_pico = fora_pico_total / len(horas_restantes)
DISTRIBUICAO_24H = {h: round(dist_pico / consumo_total_diario, 6) if h in horas_pico else round(dist_fora_pico / consumo_total_diario, 6) for h in range(24)}
DISTRIBUICAO_24H[23] += 1.0 - sum(DISTRIBUICAO_24H.values())

horas = [f"{h:02d}:00" for h in range(24)]
consumo_kwh = [round(DISTRIBUICAO_24H[h] * consumo_total_diario, 2) for h in range(24)]
critica = [round(kwh * 0.3, 2) for kwh in consumo_kwh]
flexivel = [round(kwh * 0.5, 2) for kwh in consumo_kwh]
nao_prioritaria = [round(kwh * 0.2, 2) for kwh in consumo_kwh]
df_consumo = pd.DataFrame({'Hora': horas, 'critica': critica, 'flexivel': flexivel, 'nao_prioritaria': nao_prioritaria})
df_consumo.to_csv("consumo_simulado_gd2.csv", index=False)

# === 3. Previsão solar usando modelo treinado ===
print("☀️ Obtendo previsão solar com modelo IA...")
latitude = -3.7657
longitude = -49.6797
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    "&hourly=shortwave_radiation,temperature_2m,relative_humidity_2m,surface_pressure,"
    "dew_point_2m,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)
response = requests.get(url)
data = response.json()
df_meteo = pd.DataFrame(data['hourly'])
df_meteo['time'] = pd.to_datetime(df_meteo['time'])
df_meteo = df_meteo[(df_meteo['time'].dt.date == data_alvo) & (df_meteo['time'].dt.hour >= 6) & (df_meteo['time'].dt.hour <= 19)]
df_meteo["Radiacao (KJ/m²)"] = df_meteo["shortwave_radiation"] * 3.6
df_meteo = df_meteo.rename(columns={
    'temperature_2m': "Temp. Ins. (C)",
    'surface_pressure': "Pressao Ins. (hPa)",
    'dew_point_2m': "Pto Orvalho Ins. (C)",
    'windgusts_10m': "Raj. Vento (m/s)",
    'relative_humidity_2m': "Umi. Ins. (%)",
    'windspeed_10m': "Vel. Vento (m/s)",
    'winddirection_10m': "Dir. Vento (m/s)"
})
df_meteo["Temp. Max. (C)"] = df_meteo["Temp. Ins. (C)"]
df_meteo["Temp. Min. (C)"] = df_meteo["Temp. Ins. (C)"]
df_meteo["Pressao Max. (hPa)"] = df_meteo["Pressao Ins. (hPa)"]
df_meteo["Pressao Min. (hPa)"] = df_meteo["Pressao Ins. (hPa)"]

FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
modelo = joblib.load("modelohibrido_hist_gradient_boost.pkl")
scaler = joblib.load("scalerhibrido_hist_gradient_boost.pkl")
X = scaler.transform(df_meteo[FEATURES])
y_pred = modelo.predict(X) / 1000
df_prev = pd.DataFrame({"Hora": df_meteo["time"].dt.strftime("%H:%M"), "Geração (kWh)": y_pred})
df_prev = pd.DataFrame({"Hora": horas}).merge(df_prev, on="Hora", how="left").fillna(0)
df_prev.to_csv("previsao_geracao_24h.csv", index=False)

# === 4. Simulação de operação GD2 com bateria ===
print("🔋 Simulando operação da bateria GD2...")
RENDIMENTO = 0.95
df_consumo["Consumo_kWh"] = df_consumo["critica"] + df_consumo["flexivel"] + df_consumo["nao_prioritaria"]
df = pd.merge(df_consumo[["Hora", "Consumo_kWh"]], df_prev, on="Hora", how="left")
resultado = []
soc = 0.0

for _, row in df.iterrows():
    hora, consumo, geracao = row["Hora"], row["Consumo_kWh"], row["Geração (kWh)"]
    uso_local = min(geracao, consumo)
    excedente = max(geracao - consumo, 0)
    deficit = max(consumo - geracao, 0)
    bateria_usada = min(soc, deficit / RENDIMENTO)
    energia_restante = deficit - bateria_usada * RENDIMENTO
    soc = soc - bateria_usada + min(excedente * RENDIMENTO, capacidade_bateria_kwh - soc)
    injetado = max(excedente - (capacidade_bateria_kwh - soc) / RENDIMENTO, 0)
    comprado = max(energia_restante, 0)
    resultado.append({
        "Hora": hora, "Consumo (kWh)": round(consumo, 2), "Geração (kWh)": round(geracao, 2),
        "Uso Local (kWh)": round(uso_local, 2), "Bateria Usada (kWh)": round(bateria_usada, 2),
        "Injetado (kWh)": round(injetado, 2), "Comprado da Rede (kWh)": round(comprado, 2),
        "SOC (kWh)": round(soc, 2)
    })
df_resultado = pd.DataFrame(resultado)
df_resultado.to_csv("resultado_otimizacao_gd2.csv", index=False)

# === 5. Relatórios e gráficos ===
print("📊 Gerando relatórios e gráficos...")
plt.figure(figsize=(12, 6))
plt.plot(df_resultado['Hora'], df_resultado['Geração (kWh)'], label='Geração Solar')
plt.plot(df_resultado['Hora'], df_resultado['Consumo (kWh)'], label='Consumo')
plt.xticks(rotation=45)
plt.legend(); plt.grid(); plt.tight_layout()
plt.savefig("grafico_geracao_consumo.png"); plt.close()

plt.figure(figsize=(12, 4))
plt.plot(df_resultado['Hora'], df_resultado['SOC (kWh)'], label='SOC da Bateria', color='purple')
plt.xticks(rotation=45)
plt.legend(); plt.grid(); plt.tight_layout()
plt.savefig("grafico_soc_bateria.png"); plt.close()

# === 6. Cálculo de custo-benefício (IA simples) ===
energia_bat = df_resultado['Bateria Usada (kWh)'].sum()
energia_total_entregue = capacidade_bateria_kwh * 6000 * 0.95
custo_bateria_kwh = custo_bateria_reais / energia_total_entregue
custo_rede_kwh = tarifa_rede_r_kwh * (1 + percentual_fio_b)

custo_bat_dia = energia_bat * custo_bateria_kwh
custo_rede_dia = energia_bat * custo_rede_kwh

df_custo = pd.DataFrame({
    "Fonte de Energia": ["Bateria", "Rede (com Fio B)"],
    "Custo por kWh (R$)": [round(custo_bateria_kwh, 4), round(custo_rede_kwh, 4)],
    "Energia usada (kWh)": [energia_bat] * 2,
    "Custo total no dia (R$)": [round(custo_bat_dia, 2), round(custo_rede_dia, 2)]
})
df_custo.to_csv("comparativo_custo_energia.csv", index=False)

recomendacao = "✅ Use BATERIA — menor custo hoje." if custo_bat_dia < custo_rede_dia else "⚠️ Use REDE — mais barato hoje."
print("\n📌 Recomendação final:")
print(recomendacao)

# === 7. Exibe relatório no terminal ===
print("\n📋 Relatório horário completo:")
print(df_resultado.to_string(index=False))
print("\n💰 Comparativo de custo:")
print(df_custo.to_string(index=False))
