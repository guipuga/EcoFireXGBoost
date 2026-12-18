import pandas as pd
from sklearn.model_selection import train_test_split
import pickle

df = pd.read_csv('../dados_processados/DATASET_MASTER_XGBOOST.csv')
X = df[['NDVI', 'Elevacao', 'Inclinacao', 'Temp_Celsius', 'Vento_Velocidade']]
y = df['Risco']

_, X_teste, _, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)

with open('../modelos/modelo_xgboost_treinado.pkl', 'rb') as f:
    modelo = pickle.load(f)

previsoes = modelo.predict(X_teste)
probabilidades = modelo.predict_proba(X_teste)[:, 1]

df_analise = X_teste.copy()
df_analise['Risco_Real'] = y_teste
df_analise['Previsao_IA'] = previsoes
df_analise['Certeza_Fogo_%'] = (probabilidades * 100).round(1)

erros = df_analise[df_analise['Risco_Real'] != df_analise['Previsao_IA']].copy()


def classificar_erro(row):
    if row['Risco_Real'] == 1 and row['Previsao_IA'] == 0:
        return "Falso Negativo (Ardeu de surpresa)"
    return "Falso Positivo (Alarme Falso)"


erros['Tipo_de_Erro'] = erros.apply(classificar_erro, axis=1)
erros = erros[['Tipo_de_Erro', 'Certeza_Fogo_%', 'Temp_Celsius', 'Vento_Velocidade', 'NDVI', 'Elevacao', 'Inclinacao']]
erros.to_csv('../analise_de_erros_ia.csv', index=False)
