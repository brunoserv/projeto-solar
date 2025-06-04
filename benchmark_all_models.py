from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from modelos.regressao_linear_model import treinar_modelo_regressao_linear
import pandas as pd

# Etapa 1: carregar e preparar os dados
X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
    caminho_csv='dados/dados_refinados.csv',
    metodo_imputacao='interpolacao',
    escalonamento='standard',
    test_size=0.3
)

# Etapa 2: treinar o modelo de Regressão Linear
modelo = treinar_modelo_regressao_linear(X_train, y_train)

# Etapa 3: avaliar no conjunto de teste
metricas = avaliar_modelo(modelo, X_test, y_test, nome_modelo='Regressão Linear')

# Etapa 4: salvar resultados
df_resultados = pd.DataFrame([metricas])
df_resultados.to_csv('resultados/metricas.csv', index=False)
print("✅ Resultados salvos em resultados/metricas.csv")
