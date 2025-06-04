import requests
import pandas as pd
from datetime import datetime
import json
with open("resposta_api_bruta.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

# === 1. Data atual ===
hoje = datetime.now().strftime('%Y-%m-%d')

# === 2. Estado e cidades-alvo ===
estado = "PA"
cidades_alvo = ["TUCURUI", "MARABA", "ALTAMIRA"]

# === 3. Endpoint da API INMET ===
url = f"https://apitempo.inmet.gov.br/estacoes/T/{hoje}/{hoje}/{estado}"
res = requests.get(url)

from pytz import timezone
import pytz

# Ajustar hora local se necessário
start_time = datetime.now(pytz.timezone("America/Belem")).astimezone(pytz.utc)

if res.status_code == 200:
    dados = res.json()
    df = pd.DataFrame(dados)

    # === 4. Filtrar cidades desejadas ===
    df_filtrado = df[df['DC_NOME'].isin(cidades_alvo)].copy()

    if df_filtrado.empty:
        print("⚠️ Nenhuma estação encontrada em Tucuruí ou cidades próximas.")
    else:
        # === 5. Renomear e ajustar colunas para compatibilidade ===
        df_filtrado["Radiacao (KJ/m²)"] = df_filtrado["RAD_GLO"].astype(float) * 3.6  # W/m² → KJ/m²
        df_filtrado["Temp. Ins. (C)"] = df_filtrado["TEM_INS"].astype(float)
        df_filtrado["Pressao Ins. (hPa)"] = df_filtrado["PRESSAO"].astype(float)
        df_filtrado["Pto Orvalho Ins. (C)"] = df_filtrado["PTO_TPO"].astype(float)
        df_filtrado["Raj. Vento (m/s)"] = df_filtrado["VEN_RAJ"].astype(float)
        df_filtrado["Umi. Ins. (%)"] = df_filtrado["UMD_INS"].astype(float)
        df_filtrado["Vel. Vento (m/s)"] = df_filtrado["VEN_VEL"].astype(float)

        # === 6. Colunas derivadas ===
        df_filtrado["Temp. Max. (C)"] = df_filtrado["Temp. Ins. (C)"]
        df_filtrado["Temp. Min. (C)"] = df_filtrado["Temp. Ins. (C)"]
        df_filtrado["Pressao Max. (hPa)"] = df_filtrado["Pressao Ins. (hPa)"]
        df_filtrado["Pressao Min. (hPa)"] = df_filtrado["Pressao Ins. (hPa)"]
        df_filtrado["Dir. Vento (m/s)"] = 0  # Valor neutro, pois INMET não fornece direção

        df_filtrado["ano"] = pd.to_datetime(df_filtrado["DT_MEDICAO"]).dt.year
        df_filtrado["mes"] = pd.to_datetime(df_filtrado["DT_MEDICAO"]).dt.month

        # === 7. Selecionar apenas colunas que o modelo precisa ===
        colunas_modelo = [
            "Radiacao (KJ/m²)", "Temp. Ins. (C)", "Pressao Ins. (hPa)", "Pto Orvalho Ins. (C)",
            "Raj. Vento (m/s)", "Umi. Ins. (%)", "Temp. Max. (C)", "Vel. Vento (m/s)",
            "Temp. Min. (C)", "Pressao Max. (hPa)", "Pressao Min. (hPa)", "Dir. Vento (m/s)",
            "ano", "mes"
        ]

        df_saida = df_filtrado[colunas_modelo]

        # === 8. Salvar CSV final ===
        df_saida.to_csv("meteorologia_tempo_real_tucurui.csv", index=False)
        print("✅ Arquivo salvo: meteorologia_tempo_real_tucurui.csv")
else:
    print(f"❌ Falha ao acessar API do INMET. Status: {res.status_code}")
