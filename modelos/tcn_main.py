import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from preprocessamento import preprocessar_dados
from config import VARIAVEL_ALVO
from utils.avaliacao import avaliar_modelo
from tcn_model import treinar_modelo_tcn, reshape_para_tcn

# Pré-processamento
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='../dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento='standard',
    test_size=0.3
)

# Treinamento
modelo = treinar_modelo_tcn(X_train, y_train, X_val, y_val)

# Avaliação
X_test_tcn = reshape_para_tcn(X_test)
y_pred = modelo.predict(X_test_tcn).flatten()
avaliar_modelo(modelo=None, X_test=None, y_test=y_test, nome_modelo='TCN', y_pred_override=y_pred)
