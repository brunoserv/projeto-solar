from sklearn.ensemble import GradientBoostingRegressor

def treinar_modelo_gradient_boost(X_train, y_train):
    modelo = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
