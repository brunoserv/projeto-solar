import pandas as pd
import numpy as np

# === Parâmetros Iniciais ===
capacidade_inicial_kwh = 10.0
custo_total_bateria_reais = 12300
tarifa_rede_base = 0.93  # R$/kWh
percentual_fio_b_base = 0.22  # 22% adicional

anos = list(range(2025, 2035))
degradacao_anual = 0.03  # 3% ao ano

# Carregar dados reais do trabalho anterior
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")
df_geracao = pd.read_csv("previsao_geracao_24h.csv")
df_consumo["Consumo_Total"] = df_consumo[['critica', 'flexivel', 'nao_prioritaria']].sum(axis=1)

# === Lista para resultados por ano ===
resultados_anuais = []

for i, ano in enumerate(anos):
    capacidade_atual = capacidade_inicial_kwh * (1 - degradacao_anual)**i
    custo_bateria_kwh = custo_total_bateria_reais / (capacidade_atual * 365 * 10)
    percentual_fio_b = percentual_fio_b_base * (1 + i * 0.1)  # aumento progressivo

    tarifa_total = tarifa_rede_base * (1 + percentual_fio_b)
    custo_unitario_bateria = custo_bateria_kwh

    energia_em_bateria = capacidade_atual
    resultados_dia = []
    
    consumo_horario = df_consumo["Consumo_Total"].values
    geracao_horaria = df_geracao["Geração (kWh)"].values
    horas = df_consumo["Hora"].values

    custo_total_diario = 0
    uso_rede = 0
    uso_bateria = 0
    uso_geracao_direta = 0

    for i in range(24):
        consumo = consumo_horario[i]
        geracao = geracao_horaria[i]

        uso_direto = min(consumo, geracao)
        sobra_geracao = max(geracao - uso_direto, 0)
        falta = max(consumo - uso_direto, 0)

        if falta == 0:
            fonte = "Geração Direta"
            custo = 0
            uso_geracao_direta += uso_direto
        elif energia_em_bateria >= falta:
            energia_em_bateria -= falta
            fonte = "Bateria"
            custo = falta * custo_unitario_bateria
            uso_bateria += falta
        elif energia_em_bateria > 0:
            energia_bateria_usada = energia_em_bateria
            energia_em_bateria = 0
            energia_rede = falta - energia_bateria_usada
            fonte = "Bateria+Rede"
            custo = (energia_bateria_usada * custo_unitario_bateria) + (energia_rede * tarifa_total)
            uso_bateria += energia_bateria_usada
            uso_rede += energia_rede
        else:
            fonte = "Rede"
            custo = falta * tarifa_total
            uso_rede += falta

        # Armazenar energia excedente
        if sobra_geracao > 0:
            espaco = capacidade_atual - energia_em_bateria
            armazenar = min(sobra_geracao, espaco)
            energia_em_bateria += armazenar

        custo_total_diario += custo

    # Resultado anual
    consumo_total = consumo_horario.sum()
    custo_total_ano = custo_total_diario * 365

    if custo_unitario_bateria * uso_bateria * 365 < uso_rede * tarifa_total * 365:
        fonte_preferencial = "Bateria"
    else:
        fonte_preferencial = "Rede"

    resultados_anuais.append({
        "Ano": ano,
        "Capacidade Bateria (kWh)": round(capacidade_atual, 2),
        "Custo Bateria kWh (R$)": round(custo_unitario_bateria, 3),
        "Tarifa Rede Total (R$)": round(tarifa_total, 4),
        "Consumo Total (kWh)": round(consumo_total, 2),
        "Rede (kWh)": round(uso_rede, 2),
        "Bateria (kWh)": round(uso_bateria, 2),
        "Geração Direta (kWh)": round(uso_geracao_direta, 2),
        "Custo Total do Ano (R$)": round(custo_total_ano, 2),
        "Fonte Preferencial": fonte_preferencial
    })

# === Salvar resultado final ===
df_final = pd.DataFrame(resultados_anuais)
df_final.to_csv("projecao_custo_multianual.csv", index=False)
print("✅ Simulação multianual concluída e salva em 'projecao_custo_multianual.csv'")
