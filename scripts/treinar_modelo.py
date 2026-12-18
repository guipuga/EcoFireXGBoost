import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
import pickle

df = pd.read_csv('../dados_processados/DATASET_MASTER_XGBOOST.csv')

X = df[['NDVI', 'Elevacao', 'Inclinacao', 'Temp_Celsius', 'Vento_Velocidade']]
y = df['Risco']

X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)

modelo_xgb = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

modelo_xgb.fit(X_treino, y_treino)

previsoes = modelo_xgb.predict(X_teste)

with open('../modelos/modelo_xgboost_treinado.pkl', 'wb') as ficheiro:
    pickle.dump(modelo_xgb, ficheiro)
