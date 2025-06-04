# Caminhos de arquivos
CAMINHO_CSV = 'dados/dados_refinados.csv'

# Coluna alvo
VARIAVEL_ALVO = 'Produção fotovoltaica'

# Features utilizadas nos modelos
FEATURES_PADRAO = [
    "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)",
    "Pto Orvalho Ins. (C)", "Raj. Vento (m/s)", "Umi. Ins. (%)",
    "Temp. Max. (C)", "Vel. Vento (m/s)", "Temp. Min. (C)"
]

# Semente para reprodutibilidade
RANDOM_STATE = 42
