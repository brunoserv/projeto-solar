# Projeto de Previsão Solar

Este repositório contém scripts para gerar previsões de geração
fotovoltaica a partir de dados meteorológicos.

## Execução da previsão

Utilize o arquivo `executar_previsao_solar.bat` para obter a
previsão diária em máquinas Windows. O script muda o diretório para a
pasta `modelos` de forma relativa, permitindo que o projeto seja
movido para qualquer local:

```bat
cd /d "%~dp0modelos"
python executar_previsao_solar.py
```

## Caminhos relativos nos scripts Python

O script `modelos/hist_gradient_boost_main_completo.py` agora calcula o
caminho do diretório do projeto usando `pathlib`:

```python
from pathlib import Path
PROJETO_PATH = Path(__file__).resolve().parent.parent
```

A leitura dos dados é feita a partir desse diretório:

```python
preprocessar_dados(caminho_csv=PROJETO_PATH / 'dados' / 'OpenMeteo_com_Produ__o_Fotovoltaica.csv')
```

Essas alterações evitam o uso de caminhos absolutos e tornam o projeto
portável entre diferentes ambientes.
