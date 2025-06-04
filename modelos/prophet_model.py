from prophet import Prophet
import pandas as pd

def preparar_dados_para_prophet(X_train, y_train, X_test, y_test):
    df_train = pd.DataFrame({'ds': pd.to_datetime(X_train['timestamp']), 'y': y_train})
    df_test = pd.DataFrame({'ds': pd.to_datetime(X_test['timestamp']), 'y': y_test})
    return df_train, df_test

def treinar_modelo_prophet(df_train):
    modelo = Prophet(daily_seasonality=True)
    modelo.fit(df_train)
    return modelo

def prever_prophet(modelo, df_test):
    future = df_test[['ds']]
    forecast = modelo.predict(future)
    return forecast['yhat']
