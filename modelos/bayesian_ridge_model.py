from sklearn.linear_model import BayesianRidge

def treinar_modelo_bayesian_ridge(X_train, y_train):
    modelo = BayesianRidge()
    modelo.fit(X_train, y_train)
    return modelo