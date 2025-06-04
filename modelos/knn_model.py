from sklearn.neighbors import KNeighborsRegressor

def treinar_modelo_knn(X_train, y_train):
    modelo = KNeighborsRegressor(
        n_neighbors=5,       # Número de vizinhos
        weights='uniform',   # Pode ser 'distance' para ponderar pela distância
        algorithm='auto',
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)
    return modelo
