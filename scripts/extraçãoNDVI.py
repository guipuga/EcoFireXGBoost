import ee
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

MEU_PROJETO = 'previsao-e-combate-a-incendios'
BASE_DIR = Path(__file__).resolve().parent.parent
CAMINHO_DADOS = BASE_DIR / 'dados_processados' / 'icnf_2017_2022_limpo.csv'
CAMINHO_SAIDA = BASE_DIR / 'dados_processados' / 'DATASET_MASTER_XGBOOST.csv'

try:
    ee.Initialize(project=MEU_PROJETO)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=MEU_PROJETO)

df = pd.read_csv(CAMINHO_DADOS, low_memory=False)
df['Data'] = pd.to_datetime(df['DATAALERTA'], dayfirst=True, errors='coerce').dt.strftime('%Y-%m-%d')
df['Ano'] = pd.to_datetime(df['DATAALERTA'], dayfirst=True, errors='coerce').dt.year
df_master = df[df['Ano'] >= 2017].copy()


def obter_ndvi_historico(linha):
    data_fogo = datetime.strptime(linha['Data'], '%Y-%m-%d')
    data_inicio = (data_fogo - timedelta(days=30)).strftime('%Y-%m-%d')
    data_fim = (data_fogo - timedelta(days=1)).strftime('%Y-%m-%d')
    ponto = ee.Geometry.Point([linha['Lon'], linha['Lat']])

    s2 = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(ponto)
        .filterDate(data_inicio, data_fim)
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
        .sort('system:time_start', False)
    )

    if s2.size().getInfo() == 0:
        return None

    imagem_mais_recente = ee.Image(s2.first())
    ndvi = imagem_mais_recente.normalizedDifference(['B8', 'B4']).rename('NDVI')

    valor = ndvi.reduceRegion(
        reducer=ee.Reducer.first(),
        geometry=ponto,
        scale=10
    ).getInfo()

    return valor.get('NDVI')


ndvi_valores = []

for _, linha in df_master.iterrows():
    ndvi_valores.append(obter_ndvi_historico(linha))

df_master['NDVI'] = ndvi_valores
dataset_pronto = df_master.dropna(subset=['NDVI'])
dataset_pronto = dataset_pronto[['NDVI', 'Elevacao', 'Inclinacao', 'Temp_Celsius', 'Vento_Velocidade', 'Risco']]
dataset_pronto.to_csv(CAMINHO_SAIDA, index=False)
