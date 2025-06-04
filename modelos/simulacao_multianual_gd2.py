# simulacao_multianual_gd2.py

import pandas as pd
import numpy as np

# === CONFIGURAÇÕES ===
capacidade_inicial_kwh = 10
custo_total_bateria = 12300
tarifa_rede_inicial = 0.93
fio_b_inicial = 0.22
ano_inicial = 2025
anos_simulacao = 10
degradacao_anual_bateria = 0.03  # 3% por ano

# === DADOS DE ENTRADA EXISTENTES ===
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")
df_geracao = pd.read_csv("previsao_geracao_24h.csv")
df_consumo["Consumo_Total"] = df_consumo[['critica', 'flexivel', 'nao_prioritaria']].sum(axis=1)

consumo_horario = df_consumo["Consumo_Total"].values
geracao_horaria = df_geracao["Geração (kWh)"].values

# === RESULTADOS POR ANO ===
resultados_anuais = []

for ano in range(ano_inicial, ano_inicial + anos_simulacao):
    fator_degradacao = max(1 - degradacao_anual_bateria * (ano - ano_inicial), 0.7)
    capacidade_bateria_kwh = capacidade_inicial_kwh * fator_degradacao

    # custo unitário da bateria para o ano
    ciclos_uteis_ano = 365  # 1 ciclo/dia
    custo_unitario_bateria = custo_total_bateria / (capacidade_bateria_kwh * ciclos_uteis_ano * anos_simulacao)

    # atualização da tarifa da rede com aumento do fio B
    percentual_fio_b_ano = min(fio_b_inicial + 0.07 * (ano - ano_inicial), 1.0)
    custo_rede_por_kwh = tarifa_rede_inicial * (1 + percentual_fio_b_ano)

    energia_bateria_disponivel = capacidade_bateria_kwh
    custo_total = 0
    energia_total = 0
    rede_total = 0
    bateria_total = 0
    geracao_direta_total = 0

    for i in range(24):
        consumo = consumo_horario[i]
        geracao = geracao_horaria[i]

        uso_direto = min(consumo, geracao)
        sobra_geracao = max(geracao - uso_direto, 0)
        falta = consumo - uso_direto
        fonte = ""
        custo_hora = 0

        if falta > 0:
            if custo_unitario_bateria < custo_rede_por_kwh and energia_bateria_disponivel >= falta:
                energia_bateria_disponivel -= falta
                bateria_total += falta
                fonte = "Bateria"
                custo_hora = falta * custo_unitario_bateria
            elif custo_unitario_bateria < custo_rede_por_kwh and energia_bateria_disponivel > 0:
                bateria_total += energia_bateria_disponivel
                rede_uso = falta - energia_bateria_disponivel
                custo_hora = energia_bateria_disponivel * custo_unitario_bateria + rede_uso * custo_rede_por_kwh
                energia_bateria_disponivel = 0
                rede_total += rede_uso
                fonte = "Bateria+Rede"
            else:
                rede_total += falta
                custo_hora = falta * custo_rede_por_kwh
                fonte = "Rede"
        else:
            fonte = "Geração Direta"

        # armazenar excedente solar, se possível
        if sobra_geracao > 0:
            espaco = capacidade_bateria_kwh - energia_bateria_disponivel
            armazenar = min(sobra_geracao, espaco)
            energia_bateria_disponivel += armazenar

        geracao_direta_total += uso_direto
        energia_total += consumo
        custo_total += custo_hora

    resultados_anuais.append({
        "Ano": ano,
        "Capacidade Bateria (kWh)": round(capacidade_bateria_kwh, 2),
        "Custo Bateria kWh (R$)": round(custo_unitario_bateria, 4),
        "Tarifa Rede Total (R$)": round(custo_rede_por_kwh, 4),
        "Consumo Total (kWh)": round(energia_total, 2),
        "Rede (kWh)": round(rede_total, 2),
        "Bateria (kWh)": round(bateria_total, 2),
        "Geração Direta (kWh)": round(geracao_direta_total, 2),
        "Custo Total do Ano (R$)": round(custo_total, 2),
        "Fonte Preferencial": "Bateria" if custo_unitario_bateria < custo_rede_por_kwh else "Rede"
    })

# === EXPORTAÇÃO FINAL ===
df_resultado = pd.DataFrame(resultados_anuais)
df_resultado.to_csv("analise_multianual_gd2.csv", index=False)
print("✅ Análise multianual salva em 'analise_multianual_gd2.csv'")
