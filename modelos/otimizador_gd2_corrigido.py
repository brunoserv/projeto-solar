
# otimizador_gd2_corrigido.py
# Etapa 2 — Simulação GD2 com uso inteligente da bateria e preservação do consumo noturno

import pandas as pd

# === 1. Parâmetros da bateria e sistema ===
CAPACIDADE_BATERIA_KWH = 10
SOC_INICIAL = 0.0 # bateria começa 100% carregada
RENDIMENTO_CARGA_DESCARGA = 0.95

# === 2. Carregar dados ===
df_geracao = pd.read_csv("previsao_geracao_24h.csv")
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")
df_consumo["Consumo_kWh"] = df_consumo["critica"] + df_consumo["flexivel"] + df_consumo["nao_prioritaria"]

# === 3. Garantir DataFrame de 24h ===
todas_as_horas = pd.date_range("00:00", "23:00", freq="h").strftime("%H:%M")
df_total_consumo = df_consumo.groupby("Hora")["Consumo_kWh"].sum().reset_index()
df_total_consumo = pd.DataFrame({"Hora": todas_as_horas}).merge(df_total_consumo, on="Hora", how="left").fillna(0)

df_geracao = df_geracao.rename(columns={"Previsao_Geracao_kWh": "Geração (kWh)"})
df_geracao = pd.DataFrame({"Hora": todas_as_horas}).merge(df_geracao, on="Hora", how="left").fillna(0)

df = pd.merge(df_total_consumo, df_geracao, on="Hora")
df = df.sort_values("Hora")

# === 4. Inicialização ===
resultado = []
soc = CAPACIDADE_BATERIA_KWH * SOC_INICIAL

for _, row in df.iterrows():
    hora = row["Hora"]
    geracao = row["Geração (kWh)"]
    consumo = row["Consumo_kWh"]

    uso_local = min(geracao, consumo)
    excedente = max(geracao - consumo, 0)
    deficit = max(consumo - geracao, 0)

    bateria_usada = 0
    bateria_carregada = 0
    injetado_rede = 0
    energia_comprada = 0

    # Caso com excedente solar
    if excedente > 0:
        capacidade_para_carga = CAPACIDADE_BATERIA_KWH - soc
        energia_para_carga = min(excedente * RENDIMENTO_CARGA_DESCARGA, capacidade_para_carga)
        soc += energia_para_carga
        injetado_rede = excedente - (energia_para_carga / RENDIMENTO_CARGA_DESCARGA)
        bateria_carregada = energia_para_carga

    # Caso com déficit
    if deficit > 0:
        energia_disponivel = min(soc, deficit / RENDIMENTO_CARGA_DESCARGA)
        bateria_usada = energia_disponivel
        soc -= energia_disponivel
        energia_restante = deficit - (energia_disponivel * RENDIMENTO_CARGA_DESCARGA)
        energia_comprada = max(energia_restante, 0)

    resultado.append({
        "Hora": hora,
        "Geração (kWh)": round(geracao, 2),
        "Consumo (kWh)": round(consumo, 2),
        "Uso Local (kWh)": round(uso_local, 2),
        "Bateria Usada (kWh)": round(bateria_usada, 2),
        "Bateria Carregada (kWh)": round(bateria_carregada, 2),
        "Injetado na Rede (kWh)": round(injetado_rede, 2),
        "Comprado da Rede (kWh)": round(energia_comprada, 2),
        "SOC (kWh)": round(soc, 2)
    })

# === 5. Resultado final ===
df_resultado = pd.DataFrame(resultado)
df_resultado.to_csv("resultado_otimizacao_gd2.csv", index=False)
print("\n📊 Simulação GD2 concluída com bateria de 30 kWh.")
print("✅ Resultado salvo: resultado_otimizacao_gd2.csv")
