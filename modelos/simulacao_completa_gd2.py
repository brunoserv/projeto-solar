
# simulacao_completa_gd2.py

import pandas as pd
import numpy as np
import requests
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os

# === 1. Parâmetros e entrada do usuário ===
print("📆 Informe a data da previsão desejada (formato AAAA-MM-DD):")
hoje = datetime.now().date()
data_limite = hoje + timedelta(days=16)
data_input = input(f"Data (até {data_limite}): ").strip()
data_alvo = datetime.strptime(data_input, "%Y-%m-%d").date()

capacidade_bateria_kwh = float(input("🔋 Capacidade da bateria (kWh): "))
custo_bateria_reais = float(input("💰 Custo total da bateria (R$): "))
tarifa_rede_r_kwh = float(input("⚡ Tarifa da rede (R$/kWh): "))
percentual_fio_b = 0.35  # padrão da Equatorial

# === 2. Simular consumo GD2 ===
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

# === 3. Previsão solar usando API + modelo ===
print("☀️ Obtendo dados meteorológicos e gerando previsão solar...")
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
X = df_meteo[FEATURES]
modelo = joblib.load("modelohibrido_hist_gradient_boost.pkl")
scaler = joblib.load("scalerhibrido_hist_gradient_boost.pkl")
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled) / 1000
df_prev = pd.DataFrame({"Hora": df_meteo["time"].dt.strftime("%H:%M"), "Previsao_Geracao_kWh": y_pred})
df_prev.to_csv("previsao_geracao_24h.csv", index=False)

# === 4. Otimização GD2 ===
print("🔋 Simulando uso da bateria...")
RENDIMENTO = 0.95
df_geracao = df_prev.rename(columns={"Previsao_Geracao_kWh": "Geração (kWh)"})
df_geracao = pd.DataFrame({"Hora": horas}).merge(df_geracao, on="Hora", how="left").fillna(0)
df_consumo["Consumo_kWh"] = df_consumo["critica"] + df_consumo["flexivel"] + df_consumo["nao_prioritaria"]
df_total_consumo = df_consumo.groupby("Hora")["Consumo_kWh"].sum().reset_index()
df_total_consumo = pd.DataFrame({"Hora": horas}).merge(df_total_consumo, on="Hora", how="left").fillna(0)
df = pd.merge(df_total_consumo, df_geracao, on="Hora")
df = df.sort_values("Hora")
resultado = []
soc = 0.0
for _, row in df.iterrows():
    hora, geracao, consumo = row["Hora"], row["Geração (kWh)"], row["Consumo_kWh"]
    uso_local = min(geracao, consumo)
    excedente = max(geracao - consumo, 0)
    deficit = max(consumo - geracao, 0)
    bateria_usada, bateria_carregada, injetado_rede, energia_comprada = 0, 0, 0, 0
    if excedente > 0:
        capacidade_para_carga = capacidade_bateria_kwh - soc
        energia_para_carga = min(excedente * RENDIMENTO, capacidade_para_carga)
        soc += energia_para_carga
        injetado_rede = excedente - (energia_para_carga / RENDIMENTO)
        bateria_carregada = energia_para_carga
    if deficit > 0:
        energia_disponivel = min(soc, deficit / RENDIMENTO)
        bateria_usada = energia_disponivel
        soc -= energia_disponivel
        energia_restante = deficit - (energia_disponivel * RENDIMENTO)
        energia_comprada = max(energia_restante, 0)
    resultado.append({
        "Hora": hora, "Geração (kWh)": round(geracao, 2), "Consumo (kWh)": round(consumo, 2),
        "Uso Local (kWh)": round(uso_local, 2), "Bateria Usada (kWh)": round(bateria_usada, 2),
        "Bateria Carregada (kWh)": round(bateria_carregada, 2), "Injetado na Rede (kWh)": round(injetado_rede, 2),
        "Comprado da Rede (kWh)": round(energia_comprada, 2), "SOC (kWh)": round(soc, 2)
    })
df_resultado = pd.DataFrame(resultado)
df_resultado.to_csv("resultado_otimizacao_gd2.csv", index=False)

# === 5. Relatório estatístico e gráfico ===
print("📊 Gerando gráficos e relatórios...")
todas_as_horas = pd.date_range("00:00", "23:00", freq="h").strftime("%H:%M")
df_resultado = df_resultado.set_index("Hora").reindex(todas_as_horas).fillna(0).reset_index().rename(columns={"index": "Hora"})
plt.figure(figsize=(12, 6))
plt.plot(df_resultado['Hora'], df_resultado['Geração (kWh)'], label='Geração Solar', marker='o')
plt.plot(df_resultado['Hora'], df_resultado['Consumo (kWh)'], label='Consumo', marker='x')
plt.xticks(rotation=45)
plt.title('Geração vs Consumo Horário (24h)')
plt.xlabel('Hora')
plt.ylabel('Energia (kWh)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_geracao_consumo.png")
plt.close()
plt.figure(figsize=(12, 5))
plt.plot(df_resultado['Hora'], df_resultado['SOC (kWh)'], label='SOC da Bateria', color='purple', marker='s')
plt.xticks(rotation=45)
plt.title('SOC da Bateria (24h)')
plt.xlabel('Hora')
plt.ylabel('SOC (kWh)')
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_soc_bateria.png")
plt.close()
df_geracao_dia = df_resultado[df_resultado['Hora'].between("06:00", "19:00")]
totais = {
    'Total Geração (kWh)': df_geracao_dia['Geração (kWh)'].sum(),
    'Total Consumo (kWh)': df_resultado['Consumo (kWh)'].sum(),
    'Total Uso Local (kWh)': df_resultado['Uso Local (kWh)'].sum(),
    'Total Injetado na Rede (kWh)': df_resultado['Injetado na Rede (kWh)'].sum(),
    'Total Comprado da Rede (kWh)': df_resultado['Comprado da Rede (kWh)'].sum(),
    'Total Bateria Usada (kWh)': df_resultado['Bateria Usada (kWh)'].sum(),
    'Total Bateria Carregada (kWh)': df_resultado['Bateria Carregada (kWh)'].sum()
}
totais['% Autossuficiência'] = 100 * (totais['Total Uso Local (kWh)'] + totais['Total Bateria Usada (kWh)']) / totais['Total Consumo (kWh)']
pd.DataFrame([totais]).to_csv("resumo_estatistico_gd2.csv", index=False)

# === 6. Custo Bateria vs Rede ===
energia_bateria_usada = totais['Total Bateria Usada (kWh)']
ciclos_vida_util = 6000
eficiencia_bateria = 0.95
energia_total_entregue_kwh = capacidade_bateria_kwh * ciclos_vida_util * eficiencia_bateria
custo_por_kwh_bateria = custo_bateria_reais / energia_total_entregue_kwh
tarifa_rede_com_fio_b = tarifa_rede_r_kwh * (1 + percentual_fio_b)
custo_dia_bateria = energia_bateria_usada * custo_por_kwh_bateria
custo_dia_rede = energia_bateria_usada * tarifa_rede_com_fio_b
df_custo = pd.DataFrame({
    "Fonte de Energia": ["Bateria", "Rede (com Fio B)"],
    "Custo por kWh (R$)": [round(custo_por_kwh_bateria, 4), round(tarifa_rede_com_fio_b, 4)],
    "Energia usada (kWh)": [energia_bateria_usada] * 2,
    "Custo total no dia (R$)": [round(custo_dia_bateria, 2), round(custo_dia_rede, 2)]
})
df_custo.to_csv("comparativo_custo_energia.csv", index=False)
print(df_custo)


# === 7. Exibir dados completos no terminal ===
print("\n📋 Resultado horário detalhado (Geração, Consumo, Rede, Bateria):")
print(df_resultado.to_string(index=False))

print("\n📈 Resumo Estatístico da Simulação GD2:")
for chave, valor in totais.items():
    unidade = "kWh" if 'Total' in chave else "%"
    print(f"{chave}: {valor:.2f} {unidade}")

print("\n💰 Comparativo de Custo - Rede vs Bateria:")
print(df_custo.to_string(index=False))

recomendacao = "✅ Usar bateria é mais econômico." if custo_dia_bateria < custo_dia_rede else "⚠️ Usar energia da rede é mais barato hoje."
print("\n📌 Recomendação Final:")
print(recomendacao)
