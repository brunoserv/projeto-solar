from sklearn.svm import SVR

def treinar_modelo_svr(X_train, y_train):
    modelo = SVR(
        kernel='rbf',
        C=100.0,
        epsilon=0.1
    )
    modelo.fit(X_train, y_train)
    return modelo
