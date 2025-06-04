import pandas as pd
import matplotlib.pyplot as plt

# === 1. Leitura dos dados ===
arquivo_csv = 'analise_multianual_gd2.csv'
df = pd.read_csv(arquivo_csv)

# === 2. Parâmetros iniciais ===
investimento_bateria = 12300  # R$ investimento inicial
custo_rede_puro = df['Consumo Total (kWh)'] * df['Tarifa Rede Total (R$)']  # custo se usasse só rede
df['Economia Anual (R$)'] = custo_rede_puro - df['Custo Total do Ano (R$)']
df['Economia Acumulada (R$)'] = df['Economia Anual (R$)'].cumsum()

# === 3. Cálculo do Payback ===
payback_ano = df[df['Economia Acumulada (R$)'] >= investimento_bateria]['Ano'].min()

# === 4. Cálculo do LCOE (Custo Nivelado da Energia) ===
energia_total = df['Bateria (kWh)'] + df['Geração Direta (kWh)']
df['Custo Nivelado Energia (R$/kWh)'] = df['Custo Total do Ano (R$)'] / energia_total

# === 5. Gráfico: Custo x Tarifa Rede ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Custo Total do Ano (R$)'], label='Custo Total com GD2', marker='o')
plt.plot(df['Ano'], custo_rede_puro, label='Custo com Rede Pura', marker='s', linestyle='--')
plt.title('Comparação de Custos Anuais (Rede x GD2)')
plt.xlabel('Ano')
plt.ylabel('Custo (R$)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_comparacao_custo.png')
plt.show()

# === 6. Gráfico: Economia Anual e Acumulada ===
plt.figure(figsize=(10, 6))
plt.bar(df['Ano'], df['Economia Anual (R$)'], label='Economia Anual')
plt.plot(df['Ano'], df['Economia Acumulada (R$)'], color='green', label='Economia Acumulada', marker='o')
plt.axhline(y=investimento_bateria, color='red', linestyle='--', label='Investimento Bateria')
plt.text(payback_ano, investimento_bateria + 200, f'Payback: {payback_ano}', color='red')
plt.title('Economia ao Longo dos Anos e Payback')
plt.xlabel('Ano')
plt.ylabel('Valor (R$)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_economia_payback.png')
plt.show()

# === 7. Gráfico: Custo Nivelado da Energia (LCOE) ===
plt.figure(figsize=(10, 6))
plt.plot(df['Ano'], df['Custo Nivelado Energia (R$/kWh)'], label='LCOE (R$/kWh)', color='purple', marker='D')
plt.title('Custo Nivelado da Energia (LCOE) por Ano')
plt.xlabel('Ano')
plt.ylabel('Custo (R$/kWh)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('grafico_lcoe.png')
plt.show()

# === 8. Exportar nova análise ===
df.to_csv('analise_multianual_gd2_expandida.csv', index=False)
