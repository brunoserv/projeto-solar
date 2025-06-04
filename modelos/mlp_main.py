import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from mlp_model import treinar_modelo_mlp
import pandas as pd

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
        caminho_csv='../dados/dados_refinados.csv',
        metodo_imputacao='drop',
        escalonamento='standard',
        test_size=0.3
    )

    modelo = treinar_modelo_mlp(X_train, y_train)

    metricas = avaliar_modelo(modelo, X_test, y_test, nome_modelo='MLP')

    df = pd.DataFrame([metricas])
    df.to_csv('../resultados/temp_mlp.csv', index=False)
