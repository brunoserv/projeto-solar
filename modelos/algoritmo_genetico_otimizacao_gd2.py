import pandas as pd
import numpy as np
import random

# === CONFIGURAÇÕES ===
capacidade_inicial_kwh = 10
custo_total_bateria = 12300
tarifa_rede_inicial = 0.93
fio_b_inicial = 0.22
ano = 2025
anos_vida_util = 10
ciclos_por_ano = 365
degradacao_anual = 0.03

# === PARÂMETROS DO GA ===
populacao_size = 100
geracoes = 200
taxa_mutacao = 0.1
seed = 42
random.seed(seed)
np.random.seed(seed)

# === DADOS DE ENTRADA ===
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")
df_geracao = pd.read_csv("previsao_geracao_24h.csv")

consumo_horario = df_consumo[['critica', 'flexivel', 'nao_prioritaria']].sum(axis=1).values
geracao_horaria = df_geracao["Geração (kWh)"].values

# === CÁLCULOS DE CUSTOS ===
fator_degradacao = max(1 - degradacao_anual * (ano - 2025), 0.7)
capacidade_bateria_kwh = capacidade_inicial_kwh * fator_degradacao
custo_bateria_kwh = custo_total_bateria / (capacidade_bateria_kwh * anos_vida_util * ciclos_por_ano)
percentual_fio_b = min(fio_b_inicial + 0.07 * (ano - 2025), 1.0)
tarifa_rede_total = tarifa_rede_inicial * (1 + percentual_fio_b)

# === CÓDIGO GENÉTICO: 0 = rede, 1 = bateria ===
def fitness(individuo):
    bateria_disp = capacidade_bateria_kwh
    custo_total = 0
    rede_kwh = 0
    bateria_kwh = 0
    geracao_direta_kwh = 0

    for i in range(24):
        consumo = consumo_horario[i]
        geracao = geracao_horaria[i]
        uso_direto = min(consumo, geracao)
        falta = consumo - uso_direto
        sobra_geracao = max(geracao - uso_direto, 0)

        if falta > 0:
            if individuo[i] == 1 and bateria_disp >= falta:
                bateria_disp -= falta
                custo_total += falta * custo_bateria_kwh
                bateria_kwh += falta
            else:
                custo_total += falta * tarifa_rede_total
                rede_kwh += falta
        geracao_direta_kwh += uso_direto

        # Armazenar excedente
        if sobra_geracao > 0:
            espaco = capacidade_bateria_kwh - bateria_disp
            bateria_disp += min(sobra_geracao, espaco)

    return custo_total, rede_kwh, bateria_kwh, geracao_direta_kwh

def gerar_populacao(n):
    return [np.random.randint(0, 2, 24).tolist() for _ in range(n)]

def cruzar(pai1, pai2):
    ponto = random.randint(1, 22)
    filho = pai1[:ponto] + pai2[ponto:]
    return filho

def mutar(individuo, taxa=0.1):
    return [1 - g if random.random() < taxa else g for g in individuo]

# === EXECUÇÃO DO GA ===
populacao = gerar_populacao(populacao_size)
melhor_individuo = None
melhor_custo = float("inf")

for _ in range(geracoes):
    nova_pop = []
    for _ in range(populacao_size):
        pais = random.sample(populacao, 2)
        filho = cruzar(pais[0], pais[1])
        filho = mutar(filho, taxa_mutacao)
        nova_pop.append(filho)
    populacao = nova_pop

    for individuo in populacao:
        custo, _, _, _ = fitness(individuo)
        if custo < melhor_custo:
            melhor_custo = custo
            melhor_individuo = individuo

# === RESULTADOS FINAIS ===
custo_final, rede_final, bateria_final, geracao_direta_final = fitness(melhor_individuo)

df_resultado = pd.DataFrame({
    "Hora": list(range(24)),
    "Consumo (kWh)": consumo_horario,
    "Geração Solar (kWh)": geracao_horaria,
    "Uso de Bateria (1=Sim)": melhor_individuo
})
df_resultado.to_csv("melhor_estrategia_diaria_ga.csv", index=False)

# === RESUMO ===
print(f"🔋 Capacidade útil da bateria: {capacidade_bateria_kwh:.2f} kWh")
print(f"💰 Custo por kWh da bateria: R$ {custo_bateria_kwh:.3f}")
print(f"⚡ Tarifa total da rede: R$ {tarifa_rede_total:.3f}")
print(f"📈 Custo total otimizado do dia: R$ {custo_final:.2f}")
print(f"🔌 Energia da rede: {rede_final:.2f} kWh")
print(f"🔋 Energia da bateria: {bateria_final:.2f} kWh")
print(f"☀️ Energia da geração direta: {geracao_direta_final:.2f} kWh")
print("📁 Resultado salvo em 'melhor_estrategia_diaria_ga.csv'")
