from sklearn.neural_network import MLPRegressor

def treinar_modelo_mlp(X_train, y_train):
    modelo = MLPRegressor(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=42
    )
    modelo.fit(X_train, y_train)
    return modelo
