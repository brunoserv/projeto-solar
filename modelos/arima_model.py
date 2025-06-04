import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def treinar_modelo_arima(y_train, ordem=(5,1,0)):
    """
    Treina o modelo ARIMA com a ordem especificada.
    """
    modelo = ARIMA(y_train, order=ordem)
    modelo_treinado = modelo.fit()
    return modelo_treinado
