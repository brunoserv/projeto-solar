from sklearn.linear_model import HuberRegressor

def treinar_modelo_huber(X_train, y_train):
    modelo = HuberRegressor(epsilon=1.35, max_iter=1000)
    modelo.fit(X_train, y_train)
    return modelo
