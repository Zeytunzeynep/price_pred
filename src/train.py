import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score,KFold
from typing import Dict,Any,Tuple
import os

def train_model(x_train : pd.DataFrame, y_train:pd.Series,config:Dict[str,Any],model_save_path:str):

    model_config = config.get("model",{})

    model = LinearRegression()

    print(f"----------------------Model eğitimi başlıyor---------")

    cv_folds=model_config.get("cv_folds",5)
    scoring_metric = model_config.get("cv_scoring","neg_mean_squared_error")
    kf = KFold(n_splits=cv_folds,shuffle=True,random_state=model_config.get("random_state",42))
    #(29)3 değişken içinde parantezlerin içinde tırnakta bulunan kelimeler config dosyasındaki anahtar kelimelerdir ve bilgiyi getirir geri kalanlar default olarak kullanılır


    cv_scores = cross_val_score(model,x_train,y_train,scoring=scoring_metric,cv=kf,n_jobs=-1)#(30)cross-validation yapıyoruz
    model.fit(x_train,y_train)#(31) model fit ediliyor

    print(f"Model eğitildi")
    print(f"{cv_folds} katlı Cv ortalaması ({scoring_metric}):{cv_scores.mean():.4f}")
     
    save_directory = os.path.dirname(model_save_path)#(32)parametrelerde de bulunan yol kısmına modeli kaydediyoruz
    if save_directory:
        os.makedirs(save_directory, exist_ok=True)
    
    joblib.dump(model,model_save_path)
    print(f"model başarıyla kaydedildi:{model_save_path}")

    return model , cv_scores.mean()