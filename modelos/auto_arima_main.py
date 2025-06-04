import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from pmdarima import auto_arima
from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO

# Pré-processamento
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento=None,  # Não aplicar escalonamento para ARIMA
    test_size=0.3
)

# Concatenar treino + validação
y_train_full = pd.concat([pd.Series(y_train), pd.Series(y_val)], ignore_index=True)

# Treinamento do modelo com auto_arima
modelo_autoarima = auto_arima(
    y_train_full,
    seasonal=False,
    stepwise=True,
    suppress_warnings=True,
    error_action='ignore',
    trace=True
)

# Previsão
n_passos = len(y_test)
previsoes = modelo_autoarima.predict(n_periods=n_passos)

# Garantir que previsões e y_test tenham o mesmo tamanho
y_test = pd.Series(y_test).reset_index(drop=True)
previsoes = pd.Series(previsoes).reset_index(drop=True)

min_len = min(len(y_test), len(previsoes))
y_test = y_test.iloc[:min_len]
previsoes = previsoes.iloc[:min_len]

# Avaliação
avaliar_modelo(modelo_autoarima, None, y_test, nome_modelo='Auto ARIMA', y_pred_override=previsoes)
