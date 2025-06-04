import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from utils.preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO
from modelos.sarimax_model import treinar_modelo_sarimax, prever_com_sarimax

# Pré-processamento
X_train, X_val, X_test, y_train, y_val, y_test, df_filtrado = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento=None,  # SARIMAX não requer normalização
    test_size=0.3
)

# Usar série temporal univariada completa para treino
y_train_full = pd.concat([y_train, y_val])
modelo_sarimax = treinar_modelo_sarimax(y_train_full, order=(2, 1, 2), seasonal_order=(1, 1, 1, 24))

# Previsão
passos = len(y_test)
previsoes = prever_com_sarimax(modelo_sarimax, passos)

# Avaliação com função padronizada
avaliar_modelo(modelo_sarimax, None, y_test, nome_modelo='SARIMAX', y_pred_override=previsoes)
