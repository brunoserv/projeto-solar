import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# 1. Carregar dados meteorológicos do dia seguinte
df = pd.read_csv("meteorologia_amanha_api_tucurui certo.csv")

# 2. Selecionar apenas as 9 features usadas no modelo
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
X = df[FEATURES]

# 3. Carregar o scaler e aplicar
scaler = joblib.load("escalonador_hist_gradient_boost.pkl")
X_scaled = scaler.transform(X)

# 4. Carregar o modelo
modelo = joblib.load("modelo_hist_gradient_boost.pkl")

# 5. Fazer a previsão
y_pred = modelo.predict(X_scaled)



# 6. Salvar previsões
# Salvar apenas a coluna de geração prevista
pd.DataFrame({"Previsao_Geracao_kWh": y_pred}).to_csv("previsao_geracao_24h.csv", index=False)

# 7. Calcular a geração total diária prevista (soma de kWh)
geracao_total = y_pred.sum()
print(f"🔆 Geração solar total prevista (06h–19h): {geracao_total:.2f} kWh")

# Supondo que a previsão esteja em Wh
geracao_total_wh = y_pred.sum()
geracao_total_kwh = geracao_total_wh / 1000

print(f"🔆 Geração total prevista: {geracao_total_kwh:.2f} kWh")



print("✅ Previsão de geração solar para as próximas 24h salva em 'previsao_geracao_24h.csv'.")