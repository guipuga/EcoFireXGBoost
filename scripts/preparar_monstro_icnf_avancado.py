import pandas as pd
import requests
from datetime import timedelta
import time
import sys


def obter_clima_historico_real(lat, lon, data_texto):
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={data_texto}&end_date={data_texto}&daily=temperature_2m_max,windspeed_10m_max&timezone=Europe/Lisbon"

    try:
        resposta = requests.get(url, timeout=10)
        resposta.raise_for_status()
        dados = resposta.json()

        temp_real = dados['daily']['temperature_2m_max'][0]
        vento_real = dados['daily']['windspeed_10m_max'][0]
        return temp_real, vento_real
    except Exception:
        return None, None


try:
    df_completo = pd.read_csv('../dados/ICNF_2013_2022_FULL.csv', low_memory=False)
except FileNotFoundError:
    sys.exit()

df_torres_vedras = df_completo[
    (df_completo['CONCELHO'].str.upper() == 'TORRES VEDRAS') &
    (df_completo['FALSOALARME'] == 0) &
    (df_completo['LAT'].notna())
    ].copy()

dataset_limpo = pd.DataFrame()
dataset_limpo['Local'] = df_torres_vedras['FREGUESIA']
dataset_limpo['Data'] = pd.to_datetime(df_torres_vedras['DATAALERTA'], dayfirst=True, errors='coerce').dt.strftime('%Y-%m-%d')
dataset_limpo['Lat'] = df_torres_vedras['LAT']
dataset_limpo['Lon'] = df_torres_vedras['LON']
dataset_limpo['Temp_Celsius'] = df_torres_vedras['TEMPERATURA']
dataset_limpo['Vento_Velocidade'] = df_torres_vedras['VENTOINTENSIDADE']
dataset_limpo['Elevacao'] = df_torres_vedras['ALTITUDEMEDIA']
dataset_limpo['Inclinacao'] = df_torres_vedras['DECLIVEMEDIO']
dataset_limpo['Risco'] = 1

dataset_limpo = dataset_limpo.dropna(subset=['Data']).reset_index(drop=True)

dias_pacificos = []

for _, row in dataset_limpo.iterrows():
    data_fogo = pd.to_datetime(row['Data'])
    local = row['Local']
    lat = row['Lat']
    lon = row['Lon']

    encontrou_dia_perfeito = False
    dias_a_recuar = 180
    tentativas = 0

    while not encontrou_dia_perfeito and tentativas < 10:
        data_alvo = data_fogo - timedelta(days=dias_a_recuar)
        data_alvo_str = data_alvo.strftime('%Y-%m-%d')

        fogo_no_icnf = dataset_limpo[
            (dataset_limpo['Local'] == local) &
            (dataset_limpo['Data'] == data_alvo_str)
            ]

        if fogo_no_icnf.empty:
            temp_real, vento_real = obter_clima_historico_real(lat, lon, data_alvo_str)

            if temp_real is not None:
                dias_pacificos.append({
                    'Local': local,
                    'Data': data_alvo_str,
                    'Lat': lat,
                    'Lon': lon,
                    'Temp_Celsius': temp_real,
                    'Vento_Velocidade': vento_real,
                    'Elevacao': row['Elevacao'],
                    'Inclinacao': row['Inclinacao'],
                    'Risco': 0
                })
                encontrou_dia_perfeito = True
            else:
                dias_a_recuar += 1
                tentativas += 1
                time.sleep(1)
        else:
            dias_a_recuar += 5
            tentativas += 1

    time.sleep(0.25)

df_pacificos = pd.DataFrame(dias_pacificos)
dataset_final = pd.concat([dataset_limpo, df_pacificos], ignore_index=True)
dataset_final = dataset_final.sample(frac=1, random_state=42).reset_index(drop=True)
dataset_final.to_csv('../dados/dataset_torres_vedras_limpo.csv', index=False)
