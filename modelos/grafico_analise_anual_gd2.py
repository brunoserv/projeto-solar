import pandas as pd
import matplotlib.pyplot as plt

# === 1. Leitura dos dados da simulação anual ===
arquivo_csv = 'analise_multianual_gd2.csv'
df = pd.read_csv(arquivo_csv)

# === 2. Configuração do estilo dos gráficos ===
plt.style.use('ggplot')  # estilo seguro e compatível

# === 3. Cálculo do cenário alternativo: uso total da rede ===
# Custo hipotético se toda a energia (exceto geração direta) viesse da rede
df['Custo Apenas Rede (R$)'] = (df['Consumo Total (kWh)'] - df['Geração Direta (kWh)']) * df['Tarifa Rede Total (R$)']

# === 4. Gráfico 1: Custo total anual (bateria x rede) ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Custo Total do Ano (R$)'], label='Com Uso da Bateria', marker='o')
plt.plot(df['Ano'], df['Custo Apenas Rede (R$)'], label='Somente Rede (Hipotético)', marker='s', linestyle='--')
plt.title('Comparação do Custo Total Anual: Bateria vs. Apenas Rede')
plt.xlabel('Ano')
plt.ylabel('Custo (R$)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_comparativo_custo.png')
plt.show()

# === 5. Gráfico 2: Tarifa da rede e custo total ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Custo Total do Ano (R$)'], label='Custo Total Anual (R$)', marker='o')
plt.plot(df['Ano'], df['Tarifa Rede Total (R$)'], label='Tarifa da Rede (R$/kWh)', marker='s')
plt.title('Custo Anual e Tarifa da Rede (com Fio B)')
plt.xlabel('Ano')
plt.ylabel('Valor (R$)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_custo_tarifa.png')
plt.show()

# === 6. Gráfico 3: Fontes de Energia por Ano ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Rede (kWh)'], label='Energia da Rede (kWh)', marker='o')
plt.plot(df['Ano'], df['Bateria (kWh)'], label='Energia da Bateria (kWh)', marker='o')
plt.plot(df['Ano'], df['Geração Direta (kWh)'], label='Geração Direta (kWh)', marker='o')
plt.title('Distribuição da Fonte de Energia ao Longo dos Anos')
plt.xlabel('Ano')
plt.ylabel('Energia (kWh por dia)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_fontes_energia.png')
plt.show()

# === 7. Gráfico 4: Capacidade da bateria ao longo dos anos ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Capacidade Bateria (kWh)'], label='Capacidade da Bateria (kWh)', marker='^', color='darkgreen')
plt.title('Degradação da Capacidade da Bateria ao Longo dos Anos')
plt.xlabel('Ano')
plt.ylabel('Capacidade (kWh)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_capacidade_bateria.png')
plt.show()
