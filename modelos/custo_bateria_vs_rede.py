import pandas as pd

# 🔧 Parâmetros configuráveis
capacidade_bateria_kwh = 10  # capacidade total em kWh
custo_bateria_reais = 12916  # custo total da bateria (R$)
ciclos_vida_util = 6000  # ciclos esperados (uso 1x por dia = ~16 anos)
eficiencia_bateria = 0.95  # eficiência de carga/descarga (95%)
energia_bateria_usada_dia_kwh = 8.5  # quanto foi usado da bateria no dia (simulado)

tarifa_rede_r_kwh = 0.93845  # tarifa da Equatorial (R$/kWh)
percentual_fio_b = 0.35  # 35% sobre a tarifa

# 📉 Cálculo do custo por kWh da bateria
energia_total_entregue_kwh = capacidade_bateria_kwh * ciclos_vida_util * eficiencia_bateria
custo_por_kwh_bateria = custo_bateria_reais / energia_total_entregue_kwh

# 📈 Custo da energia da rede com Fio B
tarifa_rede_com_fio_b = tarifa_rede_r_kwh * (1 + percentual_fio_b)

# 💬 Comparação diária
custo_dia_bateria = energia_bateria_usada_dia_kwh * custo_por_kwh_bateria
custo_dia_rede = energia_bateria_usada_dia_kwh * tarifa_rede_com_fio_b

# 📊 Resultado em DataFrame
df_resultado = pd.DataFrame({
    "Fonte de Energia": ["Bateria", "Rede (com Fio B)"],
    "Custo por kWh (R$)": [round(custo_por_kwh_bateria, 4), round(tarifa_rede_com_fio_b, 4)],
    "Energia usada (kWh)": [energia_bateria_usada_dia_kwh] * 2,
    "Custo total no dia (R$)": [round(custo_dia_bateria, 2), round(custo_dia_rede, 2)]
})

# 🧠 Recomendação
recomendacao = "✅ **Usar bateria é mais econômico.**" if custo_dia_bateria < custo_dia_rede else "⚠️ **Usar energia da rede é mais barato hoje.**"

# 💾 Salvar CSV
df_resultado.to_csv("comparativo_custo_energia.csv", index=False)

# 📋 Print
print(df_resultado)
print("\nRecomendação baseada no dia simulado:")
print(recomendacao)
