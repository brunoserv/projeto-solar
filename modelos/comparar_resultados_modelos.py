import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === Diretório base ===
PASTA_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')

# === Função para ler txt como DataFrame ===
def ler_resumo_txt(path_txt):
    with open(path_txt, 'r', encoding='latin1') as f:
        linhas = [linha.strip().split(':', 1) for linha in f if ':' in linha]
    return pd.DataFrame(linhas, columns=['Métrica', 'Valor']).assign(Valor=lambda df: pd.to_numeric(df['Valor'].str.replace(',', '').str.strip(), errors='coerce'))

# === Carregar os resultados dos arquivos .txt ===
res_a = ler_resumo_txt(os.path.join(PASTA_RESULTADOS, 'resumo_HistGB_SemFiltro.txt'))
res_b = ler_resumo_txt(os.path.join(PASTA_RESULTADOS, 'resumo_HistGB_ComFiltro.txt'))

# === Agrupar em um único DataFrame ===
resumo = pd.DataFrame({
    'Métrica': res_a['Métrica'],
    'Sem Filtro': res_a['Valor'],
    'Com Filtro': res_b['Valor']
})

# === Gráfico comparativo ===
plt.figure(figsize=(12, 6))
resumo_plot = resumo.set_index('Métrica').T
sns.barplot(data=resumo_plot)
plt.title('Comparação de Métricas - Modelo Sem Filtro vs Com Filtro')
plt.ylabel('Valor')
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, 'comparativo_metricas_modelos.png'))
plt.show()

# === Salvar planilha combinada ===
resumo.to_csv(os.path.join(PASTA_RESULTADOS, 'comparativo_metricas_modelos.csv'), index=False)
print("✅ Comparação de métricas gerada com sucesso!")
