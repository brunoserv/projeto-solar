import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from prophet import Prophet
from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO

def preparar_dados_para_prophet(X, y):
    df = X.copy()
    df['y'] = y.values
    df['ds'] = pd.to_datetime(df.index)  # Corrige o formato das datas
    return df[['ds', 'y']]

# Pré-processamento
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento='none',  # Prophet não requer escalonamento
    test_size=0.3
)

# Garantir que os índices estão em datetime
X_train.index = pd.to_datetime(X_train.index)
X_test.index = pd.to_datetime(X_test.index)

# Preparar dados no formato Prophet
df_train = preparar_dados_para_prophet(X_train, y_train)
df_test = preparar_dados_para_prophet(X_test, y_test)

# Treinamento
modelo = Prophet()
modelo.fit(df_train)

# Previsão
previsoes = modelo.predict(df_test[['ds']])
y_pred = previsoes['yhat'].values

# Avaliação
avaliar_modelo(modelo, X_test, y_test, nome_modelo='Prophet', y_pred_override=y_pred)
