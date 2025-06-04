
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ============================
# Parâmetros econômicos e técnicos
# ============================
anos = list(range(2025, 2035))
tarifa_rede_inicial = 1.2555  # R$/kWh
crescimento_tarifario = 0.06  # 6% ao ano
capacidade_inicial = 30.0  # kWh
eficiencia_inicial = 0.95  # 95%
degradacao_anual = 0.97  # 3% de perda por ano
custo_bateria_total = 36000  # R$
dias_utilizacao_ano = 300
uso_medio_diario_bateria = 28.5  # kWh por dia (ajustável conforme simulação)

# ============================
# Simulação ano a ano
# ============================
resultados = []
for i, ano in enumerate(anos):
    eficiencia = eficiencia_inicial * (degradacao_anual ** i)
    capacidade_real = capacidade_inicial * (degradacao_anual ** i)
    energia_util_anual = uso_medio_diario_bateria * eficiencia * dias_utilizacao_ano
    custo_kwh_bateria = custo_bateria_total / energia_util_anual
    custo_kwh_rede = tarifa_rede_inicial * ((1 + crescimento_tarifario) ** i)

    melhor = 'Bateria' if custo_kwh_bateria < custo_kwh_rede else 'Rede'
    classe = 1 if melhor == 'Bateria' else 0

    resultados.append({
        'Ano': ano,
        'Custo por kWh - Bateria (R$)': round(custo_kwh_bateria, 4),
        'Custo por kWh - Rede (R$)': round(custo_kwh_rede, 4),
        'Eficiência Bateria (%)': round(eficiencia * 100, 1),
        'Capacidade Real Bateria (kWh)': round(capacidade_real, 1),
        'Melhor Escolha': melhor,
        'Classe': classe
    })

df = pd.DataFrame(resultados)

# ============================
# Modelo de Classificação
# ============================
features = df[['Custo por kWh - Bateria (R$)', 'Custo por kWh - Rede (R$)', 
               'Eficiência Bateria (%)', 'Capacidade Real Bateria (kWh)']]
labels = df['Classe']

X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)

modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)

print("\n📊 Relatório de Classificação:")
print(classification_report(y_test, y_pred, zero_division=0))

df['IA_Recomendacao'] = modelo.predict(features)
df['IA_Recomendacao'] = df['IA_Recomendacao'].map({1: 'Bateria', 0: 'Rede'})

# ============================
# Salvar resultados
# ============================
df.to_csv('projecao_ia_resultado.csv', index=False)
print("\n✅ Resultados salvos em 'projecao_ia_resultado.csv'")
