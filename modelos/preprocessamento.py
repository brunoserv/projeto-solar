import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import FEATURES_PADRAO, VARIAVEL_ALVO, RANDOM_STATE

def preprocessar_dados(
    caminho_csv,
    metodo_imputacao='drop',  # Opções: 'media', 'mediana', 'interpolacao', 'drop' (remover NaNs)
    escalonamento='standard', # Opções: 'standard', 'minmax', None
    test_size=0.3
):
    # 📌 Leitura do dataset com parse automático da coluna de data
    df = pd.read_csv(caminho_csv, parse_dates=['timestamp'])

    # ✅ Filtragem para horário entre 06h e 19h
    df['hora'] = df['timestamp'].dt.hour
    df = df[(df['hora'] >= 6) & (df['hora'] <= 19)]
    df.drop(columns='hora', inplace=True)

    # 📌 Separação entre preditores (X) e alvo (y)
    X = df[FEATURES_PADRAO]
    y = df[VARIAVEL_ALVO]

    # 📌 Tratamento de valores ausentes
    if metodo_imputacao == 'media':
        X = X.fillna(X.mean())
    elif metodo_imputacao == 'mediana':
        X = X.fillna(X.median())
    elif metodo_imputacao == 'interpolacao':
        X = X.interpolate(method='linear')
    elif metodo_imputacao == 'drop':
        mask = X.notna().all(axis=1) & y.notna()
        X = X[mask]
        y = y[mask]

    # 📌 Escalonamento (padronização ou normalização)
    scaler = None
    if escalonamento == 'standard':
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    elif escalonamento == 'minmax':
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)

    # 📌 Divisão dos dados: treino (70%) / validação (15%) / teste (15%)
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler
