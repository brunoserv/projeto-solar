import sys
import os
import pandas as pd

# ✅ Força inclusão da raiz do projeto no sys.path
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_PATH)

from hist_gradient_boost_model import treinar_modelo_hist_gb
from utils.avaliacao import avaliar_modelo
from preprocessamento import preprocessar_dados
from config import FEATURES_PADRAO, VARIAVEL_ALVO, RANDOM_STATE

# === Caminho base ===
CSV_ORIGINAL = os.path.join(BASE_PATH, 'dados', 'OpenMeteo_com_Produ__o_Fotovoltaica.csv')
CSV_FILTRADO = os.path.join(BASE_PATH, 'dados', 'OpenMeteo_filtrado_06h_19h.csv')

# === Carregar original e gerar versão filtrada ===
df = pd.read_csv(CSV_ORIGINAL, parse_dates=['timestamp'])
df_filtrado = df[(df['timestamp'].dt.hour >= 6) & (df['timestamp'].dt.hour <= 19)]
df_filtrado = df_filtrado[df_filtrado['Radiacao (KJ/m²)'] > 0]
df_filtrado.to_csv(CSV_FILTRADO, index=False)

# === Treinar com arquivo original ===
print("\n📊 Modelo A - Sem filtro (00h–23h, inclui radiação zero)")
X_train_a, X_val_a, X_test_a, y_train_a, y_val_a, y_test_a, scaler_a = preprocessar_dados(
    caminho_csv=CSV_ORIGINAL,
    metodo_imputacao='drop',
    escalonamento='standard'
)
modelo_a = treinar_modelo_hist_gb(X_train_a, y_train_a)
avaliar_modelo(modelo_a, X_test_a, y_test_a, nome_modelo='HistGB_SemFiltro')

# === Treinar com arquivo filtrado ===
print("\n📊 Modelo B - Com filtro (06h–19h, sem radiação zero)")
X_train_b, X_val_b, X_test_b, y_train_b, y_val_b, y_test_b, scaler_b = preprocessar_dados(
    caminho_csv=CSV_FILTRADO,
    metodo_imputacao='drop',
    escalonamento='standard'
)
modelo_b = treinar_modelo_hist_gb(X_train_b, y_train_b)
avaliar_modelo(modelo_b, X_test_b, y_test_b, nome_modelo='HistGB_ComFiltro')

print("\n✅ Pipeline comparativo finalizado com sucesso.")
