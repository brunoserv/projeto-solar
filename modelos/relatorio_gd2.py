# relatorio_gd2.py
# Etapa 3 — Relatório gráfico e estatístico da simulação GD2

import pandas as pd
import matplotlib.pyplot as plt

# === 1. Carregar dados ===
df = pd.read_csv("resultado_otimizacao_gd2.csv")

# === 1.1 Garantir que todas as 24 horas estejam presentes ===
todas_as_horas = pd.date_range("00:00", "23:00", freq="h").strftime("%H:%M")
df = df.set_index("Hora").reindex(todas_as_horas).fillna(0).reset_index().rename(columns={"index": "Hora"})

# === 2. Gráficos ===
plt.figure(figsize=(12, 6))
plt.plot(df['Hora'], df['Geração (kWh)'], label='Geração Solar', marker='o')
plt.plot(df['Hora'], df['Consumo (kWh)'], label='Consumo', marker='x')
plt.xticks(rotation=45)
plt.title('Geração vs Consumo Horário (24h)')
plt.xlabel('Hora')
plt.ylabel('Energia (kWh)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_geracao_consumo.png")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(df['Hora'], df['SOC (kWh)'], label='Estado da Carga da Bateria (SOC)', color='purple', marker='s')
plt.xticks(rotation=45)
plt.title('Estado da Bateria ao Longo do Dia (24h)')
plt.xlabel('Hora')
plt.ylabel('SOC (kWh)')
plt.grid(True)
plt.tight_layout()
plt.savefig("grafico_soc_bateria.png")
plt.show()

# === 3. Cálculo estatístico (corrigido: geração apenas 06h–19h) ===
df_geracao_dia = df[df['Hora'].between("06:00", "19:00")]

totais = {
    'Total Geração (kWh)': df_geracao_dia['Geração (kWh)'].sum(),
    'Total Consumo (kWh)': df['Consumo (kWh)'].sum(),
    'Total Uso Local (kWh)': df['Uso Local (kWh)'].sum(),
    'Total Injetado na Rede (kWh)': df['Injetado na Rede (kWh)'].sum(),
    'Total Comprado da Rede (kWh)': df['Comprado da Rede (kWh)'].sum(),
    'Total Bateria Usada (kWh)': df['Bateria Usada (kWh)'].sum(),
    'Total Bateria Carregada (kWh)': df['Bateria Carregada (kWh)'].sum()
}

totais['% Autossuficiência'] = 100 * (totais['Total Uso Local (kWh)'] + totais['Total Bateria Usada (kWh)']) / totais['Total Consumo (kWh)']

# === 4. Exibir relatório ===
print("\n📋 Relatório Estatístico GD2:")
for chave, valor in totais.items():
    unidade = "kWh" if 'Total' in chave else "%"
    print(f"{chave}: {valor:.2f} {unidade}")

# === 5. Salvar CSV de resumo ===
pd.DataFrame([totais]).to_csv("resumo_estatistico_gd2.csv", index=False)
print("\n✅ Relatório salvo: resumo_estatistico_gd2.csv")
