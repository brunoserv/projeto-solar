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
percentual_fio_b = 0.22  # custo adicional pelo uso da rede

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


# === 3. Previsão solar usando API + modelo IA ===
print("☀️ Obtendo dados meteorológicos e gerando previsão solar...")
latitude = -3.7657
longitude = -49.6797

# Monta URL com data exata
url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={latitude}&longitude={longitude}"
    f"&start_date={data_alvo}&end_date={data_alvo}"
    "&hourly=shortwave_radiation,temperature_2m,relative_humidity_2m,"
    "surface_pressure,dew_point_2m,windspeed_10m,windgusts_10m,winddirection_10m"
    "&timezone=America%2FBelem"
)

response = requests.get(url)

# === Verificação da resposta ===
if response.status_code != 200:
    print(f"❌ Erro na requisição da API. Status {response.status_code}")
    print("📨 Conteúdo retornado:")
    print(response.text)
    exit()

data = response.json()

# Verifica se dados foram retornados
if "hourly" not in data:
    print("❌ A API não retornou dados horários válidos.")
    exit()

# Cria DataFrame com os dados meteorológicos
df_meteo = pd.DataFrame(data['hourly'])
df_meteo['time'] = pd.to_datetime(df_meteo['time'])

# Validação das datas retornadas
datas_disponiveis = df_meteo['time'].dt.date.unique()
print(f"📆 Datas retornadas pela API: {datas_disponiveis}")
if data_alvo not in datas_disponiveis:
    print(f"❌ Nenhum dado encontrado para a data escolhida: {data_alvo}")
    exit()

# Filtro do período útil de geração solar
df_meteo = df_meteo[
    (df_meteo['time'].dt.date == data_alvo) &
    (df_meteo['time'].dt.hour >= 6) &
    (df_meteo['time'].dt.hour <= 19)
]

# Conversões e renomeações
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

# Features para o modelo
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df_meteo[FEATURES]

# Carregar modelo e scaler
modelo = joblib.load("modelohibrido_hist_gradient_boost.pkl")
scaler = joblib.load("scalerhibrido_hist_gradient_boost.pkl")
X_scaled = scaler.transform(X)
y_pred = modelo.predict(X_scaled) / 1000  # Wh → kWh

# Gerar DataFrame com 24h
horas_geracao = [f"{h:02d}:00" for h in range(6, 20)]
df_prev = pd.DataFrame({"Hora": horas_geracao, "Geração (kWh)": y_pred})

# Preencher horário fora do sol com 0.0 kWh
df_prev = pd.concat([
    df_prev,
    pd.DataFrame({"Hora": [f"{h:02d}:00" for h in list(range(0, 6)) + list(range(20, 24))], "Geração (kWh)": [0.0] * 10})
], ignore_index=True)

# Ordenar e salvar CSV
df_prev = df_prev.sort_values(by="Hora")
df_prev.to_csv("previsao_geracao_24h.csv", index=False)
print("✅ Previsão salva em 'previsao_geracao_24h.csv'")


# === 4. Otimização GD2 com IA heurística ===
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")
df_geracao = pd.read_csv("previsao_geracao_24h.csv")
df_consumo["Consumo_Total"] = df_consumo[['critica', 'flexivel', 'nao_prioritaria']].sum(axis=1)

# Custo unitário da bateria (R$/kWh)
custo_unitario_bateria = custo_bateria_reais / (capacidade_bateria_kwh * 365 * 10)
energia_em_bateria = capacidade_bateria_kwh
resultados = []

# 1. Pré-processar valores por hora
consumo_horario = df_consumo["Consumo_Total"].values
geracao_horaria = df_geracao["Geração (kWh)"].values
horas = df_consumo["Hora"].values

# 2. Calcular o "custo evitado" de usar a rede em cada hora (tarifa + fio B)
custo_rede_por_kwh = tarifa_rede_r_kwh * (1 + percentual_fio_b)
custo_evitar_rede = consumo_horario * custo_rede_por_kwh

# 3. Classificar as horas com maior custo evitado
indices_ordenados = np.argsort(-custo_evitar_rede)  # horas com maior custo evitado primeiro

# 4. Inicializar estrutura para armazenar energia em bateria por hora
uso_bateria_decidido = np.zeros(24)
energia_em_bateria = capacidade_bateria_kwh

# 5. Heurística de decisão: usar bateria nas horas mais caras
for i in indices_ordenados:
    consumo = consumo_horario[i]
    geracao = geracao_horaria[i]
    uso_direto = min(consumo, geracao)
    falta = consumo - uso_direto

    if falta > 0:
        if energia_em_bateria >= falta:
            uso_bateria_decidido[i] = falta
            energia_em_bateria -= falta
        else:
            uso_bateria_decidido[i] = energia_em_bateria
            energia_em_bateria = 0

# 6. Simulação hora a hora
energia_em_bateria = capacidade_bateria_kwh
for i in range(24):
    hora = horas[i]
    consumo = consumo_horario[i]
    geracao = geracao_horaria[i]

    uso_direto = min(consumo, geracao)
    sobra_geracao = max(geracao - uso_direto, 0)
    falta = max(consumo - uso_direto, 0)

    if falta == 0:
        fonte = "Geração Direta"
        custo = 0
    elif uso_bateria_decidido[i] > 0:
        energia_usada_bateria = uso_bateria_decidido[i]
        energia_em_bateria -= energia_usada_bateria
        fonte = "Bateria"
        custo = energia_usada_bateria * custo_unitario_bateria
        if falta > energia_usada_bateria:
            energia_rede = falta - energia_usada_bateria
            custo += energia_rede * custo_rede_por_kwh
            fonte = "Bateria+Rede"
    else:
        fonte = "Rede"
        custo = falta * custo_rede_por_kwh

    # Armazenar excedente, se possível
    if sobra_geracao > 0:
        espaco = capacidade_bateria_kwh - energia_em_bateria
        armazenar = min(sobra_geracao, espaco)
        energia_em_bateria += armazenar

    resultados.append({
        "Hora": hora,
        "Consumo (kWh)": round(consumo, 2),
        "Geração (kWh)": round(geracao, 2),
        "Energia em Bateria (kWh)": round(energia_em_bateria, 2),
        "Fonte Escolhida": fonte,
        "Custo Energia (R$)": round(custo, 4)
    })

df_resultado = pd.DataFrame(resultados)
df_resultado.to_csv("resultado_ia_otimizacao_gd2.csv", index=False)
print("📁 Resultado salvo como 'resultado_ia_otimizacao_gd2.csv'")

# Relatório
custo_total = df_resultado["Custo Energia (R$)"].sum()
uso_bateria = df_resultado[df_resultado["Fonte Escolhida"].str.contains("Bateria")]["Consumo (kWh)"].sum()
uso_rede = df_resultado[df_resultado["Fonte Escolhida"].str.contains("Rede")]["Consumo (kWh)"].sum()
uso_geracao_direta = df_resultado[df_resultado["Fonte Escolhida"] == "Geração Direta"]["Consumo (kWh)"].sum()
consumo_total = df_resultado["Consumo (kWh)"].sum()

print(f"🔎 Consumo total do cliente: {round(consumo_total, 2)} kWh")
print(f"🔋 Energia fornecida pela bateria: {round(uso_bateria, 2)} kWh")
print(f"⚡ Energia retirada da rede: {round(uso_rede, 2)} kWh")
print(f"☀️ Energia atendida por geração direta: {round(uso_geracao_direta, 2)} kWh")
print(f"💵 Custo total do dia: R$ {round(custo_total, 2)}")

# Relatório final
custo_total = df_resultado["Custo Energia (R$)"].sum()
uso_bateria = df_resultado[df_resultado["Fonte Escolhida"] == "Bateria"]["Consumo (kWh)"].sum()
uso_rede = df_resultado[df_resultado["Fonte Escolhida"] == "Rede"]["Consumo (kWh)"].sum()
uso_geracao_direta = df_resultado[df_resultado["Fonte Escolhida"] == "Geração Direta"]["Consumo (kWh)"].sum()
consumo_total = df_resultado["Consumo (kWh)"].sum()


print(f"📈 Geração solar total do dia: {round(df_resultado['Geração (kWh)'].sum(), 2)} kWh")

# === 5. Gráfico das curvas ===
plt.figure(figsize=(12, 6))
plt.plot(df_resultado["Hora"], df_resultado["Consumo (kWh)"], label="Consumo", marker='o')
plt.plot(df_resultado["Hora"], df_resultado["Geração (kWh)"], label="Geração Solar", marker='s')
plt.plot(df_resultado["Hora"], df_resultado["Energia em Bateria (kWh)"], label="Energia em Bateria", marker='^')
plt.xticks(rotation=45)
plt.xlabel("Hora")
plt.ylabel("Energia (kWh)")
plt.title("Curvas Horárias - Consumo, Geração e Bateria")
plt.legend()
plt.tight_layout()
plt.grid(True)
plt.show()
