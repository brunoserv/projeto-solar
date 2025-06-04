import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from lstm_model import treinar_modelo_lstm, reshape_para_lstm
import pandas as pd

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
        caminho_csv='../dados/OpenMeteo_com_Produ__o_Fotovoltaica.csv',
        metodo_imputacao='drop',
        escalonamento='standard',
        test_size=0.3
    )

    modelo = treinar_modelo_lstm(X_train, y_train, X_val, y_val)

    X_test_lstm = reshape_para_lstm(X_test)
    y_pred = modelo.predict(X_test_lstm).flatten()

    metricas = avaliar_modelo(modelo=None, X_test=X_test, y_test=y_test, nome_modelo='LSTM', y_pred_override=y_pred)

    df = pd.DataFrame([metricas])
    df.to_csv('../resultados/temp_lstm.csv', index=False)
