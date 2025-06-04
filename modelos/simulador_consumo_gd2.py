# simulador_consumo_gd2.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

consumo_total_diario = 33.33  # Aproximadamente 1000 kWh/mês

# Distribuição: 80% entre 18h–22h, 20% entre 0h–17h e 23h
horas_pico = [18, 19, 20, 21, 22]
horas_restantes = [h for h in range(24) if h not in horas_pico]

pico_total = 0.80 * consumo_total_diario
fora_pico_total = 0.20 * consumo_total_diario

dist_pico = pico_total / len(horas_pico)
dist_fora_pico = fora_pico_total / len(horas_restantes)

DISTRIBUICAO_24H = {h: round(dist_pico / consumo_total_diario, 6) if h in horas_pico else round(dist_fora_pico / consumo_total_diario, 6) for h in range(24)}
DISTRIBUICAO_24H[23] += 1.0 - sum(DISTRIBUICAO_24H.values())  # correção

horas = [f"{h:02d}:00" for h in range(24)]
consumo_kwh = [round(DISTRIBUICAO_24H[h] * consumo_total_diario, 2) for h in range(24)]

critica = [round(kwh * 0.3, 2) for kwh in consumo_kwh]
flexivel = [round(kwh * 0.5, 2) for kwh in consumo_kwh]
nao_prioritaria = [round(kwh * 0.2, 2) for kwh in consumo_kwh]

df_consumo = pd.DataFrame({
    'Hora': horas,
    'critica': critica,
    'flexivel': flexivel,
    'nao_prioritaria': nao_prioritaria
})

df_consumo.to_csv("consumo_simulado_gd2.csv", index=False)
print("\n📊 Consumo horário simulado com carga concentrada entre 18h–22h.")
print("✅ Arquivo salvo: consumo_simulado_gd2.csv")

# Plot
df_consumo['total'] = df_consumo['critica'] + df_consumo['flexivel'] + df_consumo['nao_prioritaria']
plt.figure(figsize=(12,6))
plt.plot(df_consumo['Hora'], df_consumo['total'], label='Consumo Total (kWh)', marker='o')
plt.title('Perfil de Consumo Residencial Simulado (24h, 80% entre 18h–22h)')
plt.xlabel('Hora')
plt.ylabel('Energia (kWh)')
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
