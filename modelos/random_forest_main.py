import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from random_forest_model import treinar_modelo_random_forest
import pandas as pd

if __name__ == "__main__":
    # 🔧 Mesmo padrão de pré-processamento para comparação justa
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
        caminho_csv='../dados/dados_refinados.csv',
        metodo_imputacao='drop',      # ⚠️ Remoção de NaNs para consistência
        escalonamento='standard',     # Mesmo tipo de normalização
        test_size=0.3
    )

    # 🚀 Treinamento do modelo Random Forest
    modelo = treinar_modelo_random_forest(X_train, y_train)

    # 📊 Avaliação e salvamento dos resultados
    metricas = avaliar_modelo(modelo, X_test, y_test, nome_modelo='Random Forest')

    # (opcional) salvar resultados temporários
    df = pd.DataFrame([metricas])
    df.to_csv('../resultados/temp_random_forest.csv', index=False)
