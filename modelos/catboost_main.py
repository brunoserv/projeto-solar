import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from catboost_model import treinar_modelo_catboost
import pandas as pd

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
        caminho_csv='../dados/dados_refinados.csv',
        metodo_imputacao='drop',
        escalonamento='standard',
        test_size=0.3
    )

    modelo = treinar_modelo_catboost(X_train, y_train)

    metricas = avaliar_modelo(modelo, X_test, y_test, nome_modelo='CatBoost')

    df = pd.DataFrame([metricas])
    df.to_csv('../resultados/temp_catboost.csv', index=False)
