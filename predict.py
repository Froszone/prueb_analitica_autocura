import json
from pathlib import Path
import pandas as pd
import joblib
from train_model import MODEL_PATH

PATH = Path('.')
MODELS_PATH = PATH / 'Exp_models'
MODEL_ARTEFACTOS = MODELS_PATH / 'artefactos'
PREDICT_PATH = PATH / 'predict'
RAW_PATH = PATH / 'raw_data'
DATA_TEST = RAW_PATH / 'Base_prueba.csv'
MODEL_PATH = MODEL_ARTEFACTOS / 'xgb_model_20260429_215013.joblib'
FEATURES_PATH = MODEL_ARTEFACTOS / 'xgb_model_features_20260429_215013.json'


def load_feature_columns(features_path: Path) -> list:
    """Carga el archivo con las variables con las que fue entrenado el modelo

    Args:
        features_path (Path): Ruta del archivo de variables

    Returns:
        list: Lista de variables
    """
    with features_path.open('r', encoding='utf-8') as f:
        features = json.load(f)
        
        numeric_cols = features.get('numeric_cols')
        numeric_cols.remove('y_auto_cura')
        return numeric_cols

def features(test_data: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """Selecciona las columnas de interés para el modelo

    Args:
        test_data (pd.DataFrame): Dataframe con los datos de prueba
        feature_columns (list): Lista de columnas a seleccionar

    Returns:
        pd.DataFrame: Dataframe con las columnas seleccionadas
    """
    X_test = test_data[feature_columns].copy()
    return X_test

def inference(model_path: Path, features_path: Path, test_data_path: Path, predict_path: Path) -> pd.DataFrame:
    """Realiza la inferencia del modelo

    Args:
        model_path: Ruta del modelo entrenado
        features_path: Ruta del archivo de variables
        test_data_path: Ruta del archivo de datos de prueba
        predict_path: Ruta donde se guardarán las predicciones

    Returns:
        pd.DataFrame: Dataframe con las predicciones
    """
    # Cargar el modelo
    model = joblib.load(model_path)
    
    # Cargar las variables
    feature_columns = load_feature_columns(features_path)
    
    # Cargar los datos de prueba
    test_data = pd.read_csv(test_data_path)
    
    # Seleccionar las columnas de interés
    X_test = features(test_data, feature_columns)
    
    # Realizar la inferencia
    predictions = model.predict_proba(X_test)[:, 1]
    
    # Crear un dataframe con las predicciones
    results = pd.DataFrame(
        {'llave': test_data['llave'],
         'probabilidad': predictions}
    )
    
    results.to_csv(predict_path / 'Base_prueba_evaluado.csv', index=False)
    
    print(f"Predicciones guardadas en: {predict_path / 'Base_prueba_evaluado.csv'}")
    
def main():
    inference(MODEL_PATH, FEATURES_PATH, DATA_TEST, PREDICT_PATH)

if __name__ == "__main__":
    main()
