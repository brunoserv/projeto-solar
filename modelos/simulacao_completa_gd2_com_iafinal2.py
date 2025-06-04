import pandas as pd

# Entradas do usuário
data = input("📆 Informe a data da previsão desejada (formato AAAA-MM-DD): ")
bateria_kwh = float(input("🔋 Capacidade da bateria (kWh): "))
custo_bateria_total = float(input("💰 Custo total da bateria (R$): "))
tarifa_rede = float(input("⚡ Tarifa da rede (R$/kWh): "))

# Taxa do Fio B (ajustável)
taxa_fio_b = 0.22  # 22% da tarifa como custo extra

# Leitura dos dados
df_geracao = pd.read_csv("previsao_geracao_24h.csv")
df_consumo = pd.read_csv("consumo_simulado_gd2.csv")

# Mostrar colunas disponíveis para o usuário escolher a coluna de geração correta
print("📊 Colunas disponíveis no CSV de geração:", list(df_geracao.columns))
col_geracao = input("🔍 Digite o nome exato da coluna de geração conforme acima: ")

# Cálculo do custo unitário da bateria por kWh
custo_unitario_bateria = custo_bateria_total / (bateria_kwh * 365 * 10)  # 10 anos

# Soma consumo total do dia
df_consumo["Consumo_Total"] = df_consumo[['critica', 'flexivel', 'nao_prioritaria']].sum(axis=1)

# Inicialização
energia_em_bateria = bateria_kwh  # começa cheia
resultados = []

for i in range(24):
    hora = df_consumo.loc[i, "Hora"]
    consumo = df_consumo.loc[i, "Consumo_Total"]
    geracao = df_geracao.loc[i, col_geracao]

    # Etapa 1: uso direto da geração
    uso_direto = min(consumo, geracao)
    sobra_geracao = max(geracao - uso_direto, 0)
    falta_consumo = max(consumo - uso_direto, 0)

    # Etapa 2: usa a bateria se necessário
    if falta_consumo > 0 and energia_em_bateria >= falta_consumo:
        energia_em_bateria -= falta_consumo
        fonte = "Bateria"
        custo = falta_consumo * custo_unitario_bateria
    elif falta_consumo > 0 and energia_em_bateria < falta_consumo:
        energia_bateria_usada = energia_em_bateria
        energia_em_bateria = 0
        energia_rede = falta_consumo - energia_bateria_usada
        fonte = "Rede"
        custo = (energia_bateria_usada * custo_unitario_bateria) + (energia_rede * tarifa_rede * (1 + taxa_fio_b))
    else:
        fonte = "Geração Direta"
        custo = 0

    # Etapa 3: armazena o excedente solar se possível
    if sobra_geracao > 0:
        espaco_bateria = bateria_kwh - energia_em_bateria
        energia_armazenada = min(sobra_geracao, espaco_bateria)
        energia_em_bateria += energia_armazenada

    resultados.append({
        "Hora": hora,
        "Consumo (kWh)": round(consumo, 2),
        "Geração (kWh)": round(geracao, 2),
        "Energia em Bateria (kWh)": round(energia_em_bateria, 2),
        "Fonte Escolhida": fonte,
        "Custo Energia (R$)": round(custo, 4)
    })

# Gera DataFrame final
df_resultado = pd.DataFrame(resultados)
df_resultado.to_csv("resultado_ia_otimizacao_gd2.csv", index=False)
print("📁 Resultado salvo como 'resultado_ia_otimizacao_gd2.csv'")

# Relatório final
custo_total = df_resultado["Custo Energia (R$)"].sum()
uso_bateria = df_resultado[df_resultado["Fonte Escolhida"] == "Bateria"]["Consumo (kWh)"].sum()
uso_rede = df_resultado[df_resultado["Fonte Escolhida"] == "Rede"]["Consumo (kWh)"].sum()
uso_geracao_direta = df_resultado[df_resultado["Fonte Escolhida"] == "Geração Direta"]["Consumo (kWh)"].sum()
consumo_total = df_resultado["Consumo (kWh)"].sum()

print(f"🔎 Consumo total do cliente: {round(consumo_total, 2)} kWh")
print(f"🔋 Energia fornecida pela bateria: {round(uso_bateria, 2)} kWh")
print(f"⚡ Energia retirada da rede: {round(uso_rede, 2)} kWh")
print(f"☀️ Energia atendida por geração direta: {round(uso_geracao_direta, 2)} kWh")
print(f"💵 Custo total do dia: R$ {round(custo_total, 2)}")
