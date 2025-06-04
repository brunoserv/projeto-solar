import sys
import os

# Garante acesso à raiz do projeto para importar módulos locais
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_PATH)

import pandas as pd
import numpy as np
from datetime import datetime
from hist_gradient_boost_model import treinar_modelo_hist_gb
from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import FEATURES_PADRAO
import joblib

# === Caminho base ===
CSV_COMPLETO = os.path.join(BASE_PATH, 'dados', 'OpenMeteo_com_Produ__o_Fotovoltaica.csv')
PASTA_RESULTADOS = os.path.join(BASE_PATH, 'resultados')

# === 1. Carregar dados completos e treinar ===
X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
    caminho_csv=CSV_COMPLETO,
    metodo_imputacao='drop',
    escalonamento='standard'
)

modelo = treinar_modelo_hist_gb(X_train, y_train)

# === 2. Carregar CSV bruto e filtrar horário 06h–19h para predição ===
df = pd.read_csv(CSV_COMPLETO, parse_dates=['timestamp'])
df_pred = df[(df['timestamp'].dt.hour >= 6) & (df['timestamp'].dt.hour <= 19)]
df_pred = df_pred[df_pred['Radiacao (KJ/m²)'] > 0]  # remove ruídos sem sol

X_pred = df_pred[FEATURES_PADRAO]
X_pred = scaler.transform(X_pred)

# === 3. Fazer predição somente sobre dados filtrados ===
y_real = df_pred['Produção fotovoltaica'].values
y_pred = modelo.predict(X_pred)

# ✅ Remove pares com NaN
mask = ~np.isnan(y_real) & ~np.isnan(y_pred)
y_real = y_real[mask]
y_pred = y_pred[mask]
X_pred = X_pred[mask]

# === 4. Avaliar ===
avaliar_modelo(modelo, X_pred, y_real, nome_modelo='HistGB_Hibrido')

# === 5. Salvar previsão ===
pred_df = df_pred[['timestamp']].iloc[mask].copy()
pred_df['y_real'] = y_real
pred_df['y_pred'] = y_pred
pred_df.to_csv(os.path.join(PASTA_RESULTADOS, 'previsoes_hibrido.csv'), index=False)

# === 6. Salvar modelo e scaler com nome padrão ===
joblib.dump(modelo, os.path.join(BASE_PATH, 'modelohibrido_hist_gradient_boost.pkl'))
joblib.dump(scaler, os.path.join(BASE_PATH, 'scalerhibrido_hist_gradient_boost.pkl'))

print("✅ Modelo híbrido finalizado com sucesso!")
