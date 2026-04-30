import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier


PATH = Path('.')
MODEL_PATH = PATH / 'Exp_models'
RAW_PATH = PATH / 'raw_data'
DATA_TRAIN = RAW_PATH / 'Base_entrenamiento.csv'
BEST_PARAMS_PATH = MODEL_PATH / 'best_xgb_params.json'
OUTPUT_MODEL_PATH = MODEL_PATH

COLUMNS_DROP = [
## Variables constantes
'segmentoestructural',
'subsegmentoestructural',
'cp_inicial_menos_saldo',
'cp_cuotas_falta',
'cp_nro_cuota',
'cp_valor_inicial',
'cp_cuota_sobre_saldo',
'cp_saldo_sobre_inicial',
'cp_esta_cuota_otro',
'cp_porc_valorcuot_ing',
'cp_saldo',
'cp_cuota_sobre_inicial',
'cp_porc_saldo_ing',
'cp_valor_cuota',
'banca_completa',
## Variables de gestión
'gestiones_eficaces', 
'gestiones_prod', 
'mejor_gestion', 
'nro_gestiones',
## Variables identificación
'llave',
'anhomes_ciclo'
]

def load_params(params_file: Path) -> dict:
    """Carga mejores hiperparámetros para el modelo

    Args:
        params_file (Path): Ruta del json con los parámetros

    Returns:
        dict: Diccionario con los mejores hiperparámetros
    """
    with params_file.open('r', encoding='utf-8') as f:
        params = json.load(f)
    return params

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Genera el dataset final con las variables para entrenar el modelo

    Args:
        df (pd.DataFrame): DataFrame con los datos originales

    Returns:
        pd.DataFrame: DataFrame para entrenamiento
    """
    
    df.drop(columns=COLUMNS_DROP, inplace=True)
    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    X = df.drop(columns=['y_auto_cura'])
    y = df['y_auto_cura']
    return X, y, numeric_cols, COLUMNS_DROP

def train_model(train_path: Path, output_path: Path, params_file: Path):
    """Entrena el modelo XGBoost con los mejores hiperparámetros encontrados

    Args:
        train_path (Path): Ruta del dataset de entrenamiento
        output_path (Path): Ruta donde se guardará el modelo entrenado
        params_file (Path): Ruta del json con los mejores hiperparámetros
    """
    # Cargar datos y parámetros
    df_train = pd.read_csv(train_path)
    best_params = load_params(params_file)
    
    params = {
        **best_params,
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'random_state': 42,
        'n_jobs': -1
        
    }

    # Preparar features y target
    X_train, y_train, numeric_cols, columns_drop = build_features(df_train)

    # Entrenar modelo
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    # Guardar modelo entrenado
    output_path.mkdir(parents=True, exist_ok=True)
    
    model_path = output_path / f"xgb_model_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.joblib"
    feature_path = output_path / f"xgb_model_features_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    metadata_path = output_path / f"xgb_model_metadata_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    importances_path = output_path / f"xgb_model_importances_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    
    joblib.dump(model, model_path)
    print(f"Modelo entrenado guardado en: {model_path}")
    
    with feature_path.open('w', encoding='utf-8') as f:
        json.dump({
            'numeric_cols': numeric_cols,
            'columns_drop': columns_drop
        }, f, ensure_ascii=False, indent=2)
        
    importances_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False).reset_index(drop=True)
    
    importances_df.to_csv(importances_path, index=False)
    
    metadata = {
        'model_type': 'XGBClassifier',
        'training_data': str(train_path),
        'parameters': params,
        'training_time': datetime.now(timezone.utc).isoformat(),
        'features_used': X_train.columns.tolist(),
        'dropped_features': columns_drop,
        'model_path': str(model_path),
        'feature_info_path': str(feature_path),
        'importances_path': str(importances_path)
    }
    
    with metadata_path.open('w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        
    print("Entrenamiento finalizado. Metadata y feature info guardados.")
    print(f"Modelo guardado en: {model_path}")
    
    
def main():
    train_model(
        train_path=DATA_TRAIN,
        output_path=OUTPUT_MODEL_PATH,
        params_file=BEST_PARAMS_PATH
    )

if __name__ == "__main__":
    main()