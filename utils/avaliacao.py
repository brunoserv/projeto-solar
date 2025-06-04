from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, median_absolute_error,
    max_error, r2_score, explained_variance_score,
    mean_squared_log_error
)
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

def smape(y_true, y_pred):
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    diff = np.abs(y_true - y_pred) / np.where(denominator == 0, 1, denominator)
    return 100 * np.mean(diff)

def rmsle(y_true, y_pred):
    y_true = np.maximum(y_true, 0)
    y_pred = np.maximum(y_pred, 0)
    return np.sqrt(mean_squared_log_error(y_true + 1, y_pred + 1))

def bias(y_true, y_pred):
    return np.mean(y_pred - y_true)

def wape(y_true, y_pred):
    return 100 * np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

def cv_rmse(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mean_y = np.mean(y_true)
    return rmse / mean_y if mean_y != 0 else np.nan


def avaliar_modelo(modelo, X_test, y_test, nome_modelo='Modelo', y_pred_override=None):
    y_pred = y_pred_override if y_pred_override is not None else modelo.predict(X_test)
   
    # Cálculo das métricas
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    medae = median_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test == 0, 1, y_test))) * 100
    smape_ = smape(y_test, y_pred)
    rmsle_ = rmsle(y_test, y_pred)
    max_err = max_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    evs = explained_variance_score(y_test, y_pred)
    bias_ = bias(y_test, y_pred)
    wape_ = wape(y_test, y_pred)
    cvrmse_ = cv_rmse(y_test, y_pred)

    print(f"\n📊 {nome_modelo} — Avaliação completa")
    print(f"RMSE              : {rmse:.4f}")
    print(f"MAE               : {mae:.4f}")
    print(f"MedAE             : {medae:.4f}")
    print(f"MAPE (%)          : {mape:.2f}")
    print(f"SMAPE (%)         : {smape_:.2f}")
    print(f"RMSLE             : {rmsle_:.4f}")
    print(f"Max Error         : {max_err:.2f}")
    print(f"Bias              : {bias_:.4f}")
    print(f"WAPE (%)          : {wape_:.2f}")
    print(f"CV(RMSE)          : {cvrmse_:.4f}")
    print(f"R²                : {r2:.4f}")
    print(f"Explained Variance: {evs:.4f}")

    # Criar pasta de resultados caso não exista
    resultados_dir = os.path.join(os.path.dirname(__file__), '..', 'resultados')
    os.makedirs(resultados_dir, exist_ok=True)

    # Gráfico de barras
    labels = ['RMSE', 'MAE', 'MedAE', 'MAPE', 'SMAPE', 'RMSLE', 'Max Error', 'Bias', 'WAPE', 'CV(RMSE)']
    valores = [rmse, mae, medae, mape, smape_, rmsle_, max_err, bias_, wape_, cvrmse_]

    plt.figure(figsize=(10, 6))
    plt.bar(labels, valores, color='skyblue')
    plt.title(f'Métricas de Erro - {nome_modelo}')
    plt.ylabel('Valor')
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    plt.tight_layout()

    nome_formatado = nome_modelo.replace(" ", "_")
    caminho_grafico = os.path.join(resultados_dir, f'grafico_metricas_{nome_formatado}.png')
    plt.savefig(caminho_grafico)
    plt.close()

    # Exportar para CSV (append)
    caminho_csv = os.path.join(resultados_dir, 'metricas.csv')
    existe_csv = os.path.exists(caminho_csv)

    with open(caminho_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Modelo', 'RMSE', 'MAE', 'MedAE', 'MAPE (%)', 'SMAPE (%)',
            'RMSLE', 'Max Error', 'Bias', 'WAPE (%)', 'CV(RMSE)',
            'R2', 'Explained Variance'
        ])
        if not existe_csv:
            writer.writeheader()
        writer.writerow({
            'Modelo': nome_modelo,
            'RMSE': rmse,
            'MAE': mae,
            'MedAE': medae,
            'MAPE (%)': mape,
            'SMAPE (%)': smape_,
            'RMSLE': rmsle_,
            'Max Error': max_err,
            'Bias': bias_,
            'WAPE (%)': wape_,
            'CV(RMSE)': cvrmse_,
            'R2': r2,
            'Explained Variance': evs
        })

    # Exportar para TXT formatado
    caminho_txt = os.path.join(resultados_dir, f'resumo_{nome_formatado}.txt')
    with open(caminho_txt, 'w') as txtfile:
        txtfile.write(f'--- Avaliação do modelo: {nome_modelo} ---\n')
        txtfile.write(f'RMSE              : {rmse:.4f}\n')
        txtfile.write(f'MAE               : {mae:.4f}\n')
        txtfile.write(f'MedAE             : {medae:.4f}\n')
        txtfile.write(f'MAPE (%)          : {mape:.2f}\n')
        txtfile.write(f'SMAPE (%)         : {smape_:.2f}\n')
        txtfile.write(f'RMSLE             : {rmsle_:.4f}\n')
        txtfile.write(f'Max Error         : {max_err:.2f}\n')
        txtfile.write(f'Bias              : {bias_:.4f}\n')
        txtfile.write(f'WAPE (%)          : {wape_:.2f}\n')
        txtfile.write(f'CV(RMSE)          : {cvrmse_:.4f}\n')
        txtfile.write(f'R²                : {r2:.4f}\n')
        txtfile.write(f'Explained Variance: {evs:.4f}\n')

    print(f"✅ Resultados salvos: CSV, gráfico e resumo TXT para {nome_modelo}.\n")

    return {
        'Modelo': nome_modelo,
        'RMSE': rmse,
        'MAE': mae,
        'MedAE': medae,
        'MAPE (%)': mape,
        'SMAPE (%)': smape_,
        'RMSLE': rmsle_,
        'Max Error': max_err,
        'Bias': bias_,
        'WAPE (%)': wape_,
        'CV(RMSE)': cvrmse_,
        'R2': r2,
        'Explained Variance': evs
    }
