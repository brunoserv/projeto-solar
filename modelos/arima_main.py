import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import train_test_split
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO

# Carregar dados
caminho_arquivo = os.path.join('dados', 'dados_refinados.csv')
df = pd.read_csv(caminho_arquivo, parse_dates=['timestamp'])
serie = df[VARIAVEL_ALVO].dropna()

# Divisão em treino e teste (sem embaralhar)
train, test = train_test_split(serie, test_size=0.3, shuffle=False)

# Treinamento do modelo ARIMA
modelo_arima = ARIMA(train, order=(5,1,0))
modelo_arima = modelo_arima.fit()

# Previsões para o mesmo tamanho da base de teste
previsoes = modelo_arima.forecast(steps=len(test))

# Avaliação com as diretrizes padronizadas
evaluated = avaliar_modelo(
    modelo_arima,
    X_test=None,
    y_test=test,
    nome_modelo='ARIMA',
    y_pred_override=previsoes
)
