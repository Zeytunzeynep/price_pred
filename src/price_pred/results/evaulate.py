import joblib
import json
import pandas as pd
from typing import Dict,Any,Tuple
import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
import os

def evaluate_model(x_test:pd.DataFrame,y_test:pd.Series,config:Dict[str,Any],model_path:str,evaluate_save_path:str):

    try:
        model = joblib.load(model_path)

    except FileNotFoundError:
        print(f"Model dosyası bulunamadı:{model_path}")
        return None, {}
    
    print("----Model Değerlendirmesi Başlıyor----")

    pred=model.predict(x_test)

    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse) 
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    metrics={
        "rmse" : float(f"{rmse:.4f}"),
        "mae" : float(f"{mae:.4f}"),
        "r2" : float(f"{r2:.4f}"),
        "mean_squared_error" : float(f"{mse:.4f}")
    }

    print("Değerlendirme metrikleri:")
    for key,value in metrics.items():
        print(f"  -{key.upper()}:{value}")
    
    os.makedirs(os.path.dirname(evaluate_save_path),exist_ok=True)

    deneme_no = len(os.listdir(os.path.dirname(evaluate_save_path))) + 1
    json_data = {
        f"{deneme_no}.deneme":metrics
    }
    #(34)bu kısımda mlflowun kaydetmesinin yanı sıra json file olarak local bilgisayarda da kayıt tutuyoruz

    save_path_with_number = os.path.join(os.path.dirname(evaluate_save_path),f"{deneme_no}_evaluation_metrics,json")
    with open(save_path_with_number,"w") as f:
        json.dump(json_data,f,indent=4)
        #(35)bir çok kez çalışacağı için sayı veriyoruz

    print(f"Değerlendirme sonuçları kaydedildi")

    return metrics