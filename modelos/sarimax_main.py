import sys
import os
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO

# --- Pré-processamento ---
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento=None,
    test_size=0.3
)

# --- Combinar treino + validação ---
X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

# --- SARIMAX (ajuste manual, pode-se usar auto_arima posteriormente) ---
modelo_sarimax = SARIMAX(y_train_full, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24))
modelo_sarimax = modelo_sarimax.fit(disp=False)

# --- Previsões ---
previsoes = modelo_sarimax.forecast(steps=len(y_test))
previsoes = pd.Series(previsoes, index=y_test.index)  # Garante alinhamento dos índices

# --- Corrigir possíveis NaNs ---
previsoes = previsoes.dropna()
y_test = y_test.loc[previsoes.index]

# --- Avaliação ---
avaliar_modelo(modelo_sarimax, None, y_test, nome_modelo='SARIMAX', y_pred_override=previsoes)
