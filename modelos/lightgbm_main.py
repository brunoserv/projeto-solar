import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from lightgbm_model import treinar_modelo_lightgbm
import pandas as pd

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
        caminho_csv='../dados/dados_refinados.csv',
        metodo_imputacao='drop',
        escalonamento='standard',
        test_size=0.3
    )

    modelo = treinar_modelo_lightgbm(X_train, y_train)

    metricas = avaliar_modelo(modelo, X_test, y_test, nome_modelo='LightGBM')

    df = pd.DataFrame([metricas])
    df.to_csv('../resultados/temp_lightgbm.csv', index=False)
# === Análise Residual e Importância das Variáveis ===
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# 1. Previsões e resíduos
y_pred = modelo.predict(X_test)
residuos = y_test - y_pred

# 2. Gráfico de dispersão dos resíduos
plt.figure(figsize=(10, 5))
sns.scatterplot(x=y_pred, y=residuos)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Valor Predito')
plt.ylabel('Resíduo')
plt.title('Dispersão dos Resíduos - LightGBM')
plt.grid(True)
plt.tight_layout()
plt.show()

# 3. Histograma dos resíduos
plt.figure(figsize=(8, 4))
sns.histplot(residuos, kde=True, bins=30, color='orange')
plt.axvline(0, color='red', linestyle='--')
plt.title('Distribuição dos Resíduos - LightGBM')
plt.xlabel('Resíduo')
plt.ylabel('Frequência')
plt.grid(True)
plt.tight_layout()
plt.show()

# 4. Métricas de desempenho
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\n--- Análise Residual LightGBM ---")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")

# 5. Importância das variáveis via permutation_importance
print("\nCalculando importância das variáveis via permutation_importance...")
result = permutation_importance(modelo, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

feature_names = [f'Feature {i+1}' for i in range(X_test.shape[1])]
importancia_df = pd.DataFrame({
    'Variável': feature_names,
    'Importância Média': result.importances_mean,
    'Desvio Padrão': result.importances_std
}).sort_values(by='Importância Média', ascending=False)

print("\nTop 10 variáveis mais importantes:")
print(importancia_df.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(x='Importância Média', y='Variável', data=importancia_df, palette='viridis')
plt.title('Importância das Variáveis - Permutation (LightGBM)')
plt.tight_layout()
plt.show()

