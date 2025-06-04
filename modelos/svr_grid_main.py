import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO
from svr_grid_model import treinar_modelo_svr_grid

# Pré-processamento
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='drop',
    escalonamento='standard',
    test_size=0.3
)

# Treinamento com GridSearch
modelo = treinar_modelo_svr_grid(X_train, y_train)

# Avaliação padronizada
avaliar_modelo(modelo, X_test, y_test, nome_modelo='SVR GridSearch')
