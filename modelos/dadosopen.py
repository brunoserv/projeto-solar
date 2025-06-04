import pandas as pd

# === 1. Carregar os dados do OpenMeteo ===
df_open = pd.read_csv('dados_historicos_openmeteo.csv', parse_dates=['time'])

# === 2. Renomear a coluna de tempo para 'timestamp' ===
df_open.rename(columns={'time': 'timestamp'}, inplace=True)

# === 3. Selecionar apenas as colunas relevantes ===
FEATURES = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]
colunas_necessarias = ['timestamp'] + FEATURES
df_formatado = df_open[colunas_necessarias].copy()

# === 4. Ordenar por timestamp e resetar o índice ===
df_formatado = df_formatado.sort_values('timestamp').reset_index(drop=True)

# === 5. (Opcional) Salvar como novo CSV para uso direto ===
df_formatado.to_csv('dados_formatados_openmeteo_para_modelo.csv', index=False)
