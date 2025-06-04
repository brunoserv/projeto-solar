from sklearn.linear_model import PassiveAggressiveRegressor

def treinar_modelo_passive_aggressive(X_train, y_train):
    modelo = PassiveAggressiveRegressor(max_iter=1000, tol=1e-3, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
