import requests
from datetime import datetime
import pytz

latitude = -3.7657
longitude = -49.6797
API_KEY = "XzXTgqZDVmszSmUN50KHQnX1c7GzhHS9"

url = (
    f"https://api.tomorrow.io/v4/timelines?"
    f"location={latitude},{longitude}"
    f"&fields=temperature,humidity,dewPoint,windGust,windSpeed,windDirection,cloudCover,solarGHI"
    f"&timesteps=1h&units=metric&apikey={API_KEY}"
)

response = requests.get(url)
data = response.json()

# Verifica o que veio
if "data" in data and "timelines" in data["data"]:
    print("✅ Campos disponíveis no primeiro intervalo:")
    primeiro = data["data"]["timelines"][0]["intervals"][0]
    print(primeiro["values"].keys())
else:
    print("❌ Erro na resposta da API:")
    print(data)
