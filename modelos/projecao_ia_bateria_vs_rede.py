
import pandas as pd
import matplotlib.pyplot as plt

# === Parâmetros do Cenário ===
anos = list(range(2025, 2035))
ciclos_por_ano = 365
capacidade_bateria_inicial = 30  # kWh
eficiencia_inicial = 0.95
custo_bateria_inicial = 36000  # R$
manutencao_anual = 500  # R$ por ano
ano_substituicao = 2031

# Tarifas
tarifa_inicial = 0.93
crescimento_tarifa_anual = 0.06
porcentagem_fio_b = 0.35

# Degradação anual da bateria
degradacao_anual = 0.03

resultados = []

for i, ano in enumerate(anos):
    ciclos_acumulados = (i + 1) * ciclos_por_ano
    eficiencia = eficiencia_inicial - degradacao_anual * i
    eficiencia = max(eficiencia, 0.7)

    if ano < ano_substituicao:
        custo_total_bateria = custo_bateria_inicial
    else:
        custo_total_bateria = custo_bateria_inicial * 2

    energia_total_entregue = capacidade_bateria_inicial * ciclos_acumulados * eficiencia
    custo_kwh_bateria = custo_total_bateria / energia_total_entregue
    custo_kwh_bateria += manutencao_anual * (i + 1) / energia_total_entregue

    tarifa_com_fio_b = tarifa_inicial * ((1 + crescimento_tarifa_anual) ** i)
    tarifa_com_fio_b *= (1 + porcentagem_fio_b)

    resultados.append({
        "Ano": ano,
        "Custo por kWh - Bateria (R$)": round(custo_kwh_bateria, 4),
        "Custo por kWh - Rede (R$)": round(tarifa_com_fio_b, 4),
        "Eficiência Bateria (%)": round(eficiencia * 100, 1),
        "Capacidade Real Bateria (kWh)": round(capacidade_bateria_inicial * eficiencia, 2)
    })

df = pd.DataFrame(resultados)

# === Gráficos ===
plt.figure(figsize=(12,6))
plt.plot(df["Ano"], df["Custo por kWh - Bateria (R$)"], label="Bateria", marker='o')
plt.plot(df["Ano"], df["Custo por kWh - Rede (R$)"], label="Rede (com Fio B)", marker='s')
plt.title("Comparativo de Custo por kWh - Bateria vs Rede (2025-2034)")
plt.xlabel("Ano")
plt.ylabel("Custo (R$/kWh)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("grafico_custo_kwh_bateria_vs_rede.png")
plt.show()

print("\n📊 Projeção Econômica - Bateria vs Rede (2025–2034):")
print(df.to_string(index=False))

# === Exportar CSV ===
df.to_csv("projecao_custo_kwh_bateria_vs_rede.csv", index=False)
print("\n✅ Arquivos gerados: CSV e gráfico PNG.")
