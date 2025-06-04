import pandas as pd

# Entradas do usuário
data_previsao = input("📆 Informe a data da previsão desejada (formato AAAA-MM-DD): ")
bateria_kwh = float(input("🔋 Capacidade da bateria (kWh): "))
custo_total_bateria = float(input("💰 Custo total da bateria (R$): "))
tarifa_rede = float(input("⚡ Tarifa da rede (R$/kWh): "))

# Custo por kWh da bateria
custo_kwh_bateria = custo_total_bateria / (bateria_kwh * 6000)  # 6000 ciclos (aprox. 15 anos se 1 ciclo/dia)

# Carregar consumo e geração
consumo_df = pd.read_csv("consumo_simulado_gd2.csv")
geracao_df = pd.read_csv("previsao_geracao_24h.csv")

# Verificação e seleção da coluna de geração
print("📊 Colunas disponíveis no CSV de geração:", list(geracao_df.columns))
col_geracao = input("🔍 Digite o nome exato da coluna de geração conforme acima: ")

# Garantir somatório das cargas
colunas_consumo = ['critica', 'flexivel', 'nao_prioritaria']
for col in colunas_consumo:
    if col not in consumo_df.columns:
        raise KeyError(f"❌ Coluna '{col}' não encontrada em consumo_simulado_gd2.csv")
consumo_df['Consumo_Total'] = consumo_df[colunas_consumo].sum(axis=1)

# Inicialização
energia_bateria = bateria_kwh
historico = []

for i in range(24):
    hora = consumo_df.loc[i, "Hora"]
    consumo = consumo_df.loc[i, "Consumo_Total"]
    geracao = geracao_df.loc[i, col_geracao]

    # Atualizar carga da bateria com geração solar
    energia_bateria += geracao
    if energia_bateria > bateria_kwh:
        energia_bateria = bateria_kwh  # não ultrapassar limite

    # Decisão: bateria ou rede?
    custo_bat = custo_kwh_bateria
    custo_red = tarifa_rede

    if consumo <= energia_bateria and custo_bat < custo_red:
        fonte = "Bateria"
        energia_bateria -= consumo
        custo_energia = consumo * custo_bat
    else:
        fonte = "Rede"
        custo_energia = consumo * custo_red

    historico.append({
        "Hora": hora,
        "Consumo (kWh)": round(consumo, 2),
        "Geração (kWh)": round(geracao, 2),
        "Energia em Bateria (kWh)": round(energia_bateria, 2),
        "Fonte Escolhida": fonte,
        "Custo Energia (R$)": round(custo_energia, 4)
    })

# Resultado final
df_resultado = pd.DataFrame(historico)
custo_total = df_resultado["Custo Energia (R$)"].sum()

# Salvar
df_resultado.to_csv("resultado_ia_otimizacao_gd2.csv", index=False)
print(f"\n📁 Resultado salvo como 'resultado_ia_otimizacao_gd2.csv'")
print(f"💵 Custo total do dia: R$ {round(custo_total, 2)}")
