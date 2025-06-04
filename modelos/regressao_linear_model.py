from sklearn.linear_model import LinearRegression

def treinar_modelo_regressao_linear(X_train, y_train):
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    return modelo
