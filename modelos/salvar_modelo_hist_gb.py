
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from hist_gradient_boost_model import treinar_modelo_hist_gb

# === 1. Carregar os dados refinados ===
df = pd.read_csv("../dados/dados_refinados.csv")

# === 2. Selecionar as colunas de entrada ===
FEATURES_PADRAO = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)", "Pto Orvalho Ins. (C)",
    "Raj. Vento (m/s)", "Umi. Ins. (%)", "Temp. Max. (C)", "Vel. Vento (m/s)",
    "Temp. Min. (C)", "Pressao Max. (hPa)", "Pressao Min. (hPa)", "Dir. Vento (m/s)"
]

X = df[FEATURES_PADRAO]
y = df["Produção fotovoltaica"]

# === 3. Normalizar os dados ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === 4. Dividir os dados para treinamento (mesmo padrão) ===
X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# === 5. Treinar o modelo ===
modelo = treinar_modelo_hist_gb(X_train, y_train)

# === 6. Salvar o modelo treinado ===
joblib.dump(modelo, "modelo_hist_gradient_boost.pkl")
print("✅ Modelo salvo com sucesso como 'modelo_hist_gradient_boost.pkl'")
