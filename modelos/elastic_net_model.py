from sklearn.linear_model import ElasticNet

def treinar_modelo_elastic_net(X_train, y_train):
    modelo = ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
