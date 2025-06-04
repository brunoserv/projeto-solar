import sys
import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# === Caminho absoluto do projeto raiz ===
PROJETO_PATH = r"C:\Users\bruno\OneDrive\Projeto Solar\projeto_previsao_solar"
sys.path.append(PROJETO_PATH)

# === Imports funcionais ===
from preprocessamento import preprocessar_dados
from utils.avaliacao import avaliar_modelo
from config import FEATURES_PADRAO, VARIAVEL_ALVO, RANDOM_STATE
from hist_gradient_boost_model import treinar_modelo_hist_gb

# === 1. Pré-processamento ===
X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocessar_dados(
    caminho_csv=os.path.join(PROJETO_PATH, 'dados', 'OpenMeteo_com_Produ__o_Fotovoltaica.csv'),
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

# === 8. Importância das variáveis ===
print("\nCalculando importância das variáveis via permutation_importance...")
result = permutation_importance(modelo, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

importancia_df = pd.DataFrame({
    'Variável': FEATURES_PADRAO,
    'Importância Média': result.importances_mean,
    'Desvio Padrão': result.importances_std
}).sort_values(by='Importância Média', ascending=False)

print("\nTop 10 variáveis mais importantes:")
print(importancia_df.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(x='Importância Média', y='Variável', data=importancia_df, palette='viridis')
plt.title('Importância das Variáveis - Permutation (HistGradientBoosting)')
plt.tight_layout()
plt.show()

# === 9. Salvamento do modelo e scaler ===
joblib.dump(modelo, "modelo_hist_gradient_boost.pkl")
joblib.dump(scaler, "scaler_hist_gradient_boost.pkl")
print("✅ Modelo e scaler salvos com sucesso.")
