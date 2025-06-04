from sklearn.ensemble import HistGradientBoostingRegressor

def treinar_modelo_hist_gb(X_train, y_train):
    modelo = HistGradientBoostingRegressor(random_state=42)
    modelo.fit(X_train, y_train)
    return modelo

