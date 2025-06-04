
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt

# === 1. Carregar a projeção econômica ===
df = pd.read_csv("projecao_custo_kwh_bateria_vs_rede.csv")

# === 2. Criar coluna de decisão ideal ===
df["Melhor Escolha"] = df.apply(lambda row: "Bateria" if row["Custo por kWh - Bateria (R$)"] < row["Custo por kWh - Rede (R$)"] else "Rede", axis=1)

# === 3. Codificar a saída ===
df["Classe"] = df["Melhor Escolha"].map({"Bateria": 1, "Rede": 0})

# === 4. Selecionar variáveis para o modelo ===
X = df[[
    "Ano", 
    "Custo por kWh - Bateria (R$)", 
    "Custo por kWh - Rede (R$)", 
    "Eficiência Bateria (%)", 
    "Capacidade Real Bateria (kWh)"
]]
y = df["Classe"]

# === 5. Divisão treino/teste (não necessário aqui, mas deixado para generalização futura) ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === 6. Treinamento do modelo ===
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# === 7. Predição e avaliação ===
y_pred = modelo.predict(X_test)
print("\n📊 Relatório de Classificação:")
print(classification_report(y_test, y_pred))
print("Acurácia:", accuracy_score(y_test, y_pred))

# === 8. Prever a melhor escolha para todo o período ===
df["IA_Recomendacao"] = modelo.predict(X)
df["IA_Recomendacao"] = df["IA_Recomendacao"].map({1: "Bateria", 0: "Rede"})

# === 9. Salvar resultado com decisão IA ===
df.to_csv("projecao_com_ia_recomendada.csv", index=False)

# === 10. Gráfico das recomendações ===
plt.figure(figsize=(12,6))
plt.plot(df["Ano"], df["Custo por kWh - Bateria (R$)"], label="Custo Bateria", marker='o')
plt.plot(df["Ano"], df["Custo por kWh - Rede (R$)"], label="Custo Rede", marker='s')
for i in range(len(df)):
    cor = "green" if df["IA_Recomendacao"][i] == "Bateria" else "red"
    plt.scatter(df["Ano"][i], min(df["Custo por kWh - Bateria (R$)"][i], df["Custo por kWh - Rede (R$)"][i]), 
                color=cor, s=100, label=df["IA_Recomendacao"][i] if i==0 else "")
plt.title("Recomendação Inteligente: Bateria vs Rede")
plt.xlabel("Ano")
plt.ylabel("Custo (R$/kWh)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("grafico_ia_recomendacao.png")
plt.show()

print("\n✅ Recomendação inteligente salva em 'projecao_com_ia_recomendada.csv'")
