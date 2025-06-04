import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import VARIAVEL_ALVO
from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from gru_model import treinar_modelo_gru, reshape_para_gru


# Pré-processamento padronizado
X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
    caminho_csv='../dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento='standard',
    test_size=0.3
)

# Treinamento
modelo = treinar_modelo_gru(X_train, y_train, X_val, y_val)

# Previsão e avaliação
X_test_gru = reshape_para_gru(X_test)
y_pred = modelo.predict(X_test_gru).flatten()

avaliar_modelo(modelo=None, X_test=X_test, y_test=y_test, nome_modelo='GRU', y_pred_override=y_pred)
