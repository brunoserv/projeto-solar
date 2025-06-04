import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

# Adiciona caminho para módulos personalizados
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import VARIAVEL_ALVO
from hist_gradient_boost_model import treinar_modelo_hist_gb

# === 1. Pré-processamento ===
X_train, X_val, X_test, y_train, y_val, y_test, _ = preprocessar_dados(
    caminho_csv='../dados/OpenMeteo_com_Produ__o_Fotovoltaica.csv',
    metodo_imputacao='drop',
    escalonamento='standard',
    test_size=0.3
)

# === 2. Treinamento do modelo ===
modelo = treinar_modelo_hist_gb(X_train, y_train)

# === 3. Avaliação padrão ===
avaliar_modelo(modelo, X_test, y_test, nome_modelo='HistGradientBoosting')

# === 4. Previsões e resíduos ===
y_pred = modelo.predict(X_test)
residuos = y_test - y_pred

# === 5. Gráfico de dispersão dos resíduos ===
plt.figure(figsize=(10, 5))
sns.scatterplot(x=y_pred, y=residuos)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Valor Predito')
plt.ylabel('Resíduo')
plt.title('Dispersão dos Resíduos - HistGradientBoosting')
plt.grid(True)
plt.tight_layout()
plt.show()

# === 6. Histograma dos resíduos ===
plt.figure(figsize=(8, 4))
sns.histplot(residuos, kde=True, bins=30, color='orange')
plt.axvline(0, color='red', linestyle='--')
plt.title('Distribuição dos Resíduos')
plt.xlabel('Resíduo')
plt.ylabel('Frequência')
plt.grid(True)
plt.tight_layout()
plt.show()

# === 7. Métricas da análise residual ===
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Análise Residual ---")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")

# === 8. Importância das variáveis (com nomes manuais) ===
import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance

# Lista dos nomes das variáveis usadas (ajuste se necessário)
feature_names = [f'Feature {i}' for i in range(X_test.shape[1])]

# Calcular importâncias com permutation_importance
print("\nCalculando importância das variáveis via permutation_importance...")
result = permutation_importance(modelo, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

# Criar DataFrame com as importâncias
importancia_df = pd.DataFrame({
    'Variável': feature_names,
    'Importância Média': result.importances_mean,
    'Desvio Padrão': result.importances_std
}).sort_values(by='Importância Média', ascending=False)

# Mostrar top 10
print("\nTop 10 variáveis mais importantes:")
print(importancia_df.head(10))

# Plotar gráfico
plt.figure(figsize=(10, 6))
sns.barplot(x='Importância Média', y='Variável', data=importancia_df, palette='viridis')
plt.title('Importância das Variáveis - Permutation (HistGradientBoosting)')
plt.tight_layout()
plt.show()
