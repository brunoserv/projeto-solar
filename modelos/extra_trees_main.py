# extra_trees_main.py

import os
import sys

# Adiciona o diretório raiz do projeto ao sys.path para importar corretamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from extra_trees_model import treinar_modelo_extra_trees

# Caminho para o CSV
caminho_csv = os.path.join(os.path.dirname(__file__), '..', 'dados', 'dados_refinados.csv')

# Pré-processamento padronizado
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv=caminho_csv,
    metodo_imputacao='drop',
    escalonamento='standard',
    test_size=0.3
)

# Treinamento
modelo = treinar_modelo_extra_trees(X_train, y_train)

# Avaliação
avaliar_modelo(modelo, X_test, y_test, nome_modelo='Extra Trees')
