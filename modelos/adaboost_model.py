from sklearn.ensemble import AdaBoostRegressor

def treinar_modelo_adaboost(X_train, y_train):
    modelo = AdaBoostRegressor(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
