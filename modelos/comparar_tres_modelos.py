import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === Diretório base ===
PASTA_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')

# === Função para ler arquivos .txt ===
def ler_resumo_txt(path_txt):
    with open(path_txt, 'r', encoding='latin1') as f:
        linhas = [linha.strip().split(':', 1) for linha in f if ':' in linha]
    return pd.DataFrame(linhas, columns=['Métrica', 'Valor']).assign(
        Valor=lambda df: pd.to_numeric(df['Valor'].str.replace(',', '').str.strip(), errors='coerce')
    )

# === Carregar os 3 resumos ===
res_a = ler_resumo_txt(os.path.join(PASTA_RESULTADOS, 'resumo_HistGB_SemFiltro.txt'))
res_b = ler_resumo_txt(os.path.join(PASTA_RESULTADOS, 'resumo_HistGB_ComFiltro.txt'))
res_c = ler_resumo_txt(os.path.join(PASTA_RESULTADOS, 'resumo_HistGB_Hibrido.txt'))

# === Combinar ===
comparativo = pd.DataFrame({
    'Métrica': res_a['Métrica'],
    'Sem Filtro': res_a['Valor'],
    'Com Filtro': res_b['Valor'],
    'Híbrido': res_c['Valor']
})

# === Plotar gráfico de comparação ===
plt.figure(figsize=(14, 7))
comparativo_plot = comparativo.set_index('Métrica').T
sns.barplot(data=comparativo_plot)
plt.title('Comparativo de Métricas - Modelos Sem Filtro vs Com Filtro vs Híbrido')
plt.ylabel('Valor')
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'comparativo_metricas_3modelos.png'))
plt.show()

# === Exportar CSV ===
comparativo.to_csv(os.path.join(PASTA_RESULTADOS, 'comparativo_metricas_3modelos.csv'), index=False)
print("✅ Comparativo de 3 modelos salvo com sucesso!")
