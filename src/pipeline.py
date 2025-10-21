import yaml
import pandas as pd
import os
from typing import Dict,Any,Tuple
import mlflow
from src.price_pred.results.evaulate import evaluate_model
from src.train import train_model
from src.price_pred.data.data import load_raw_data,saved_file_path,split_data
from src.price_pred.data.preprocessing import handle_cat_values,features,handle_num_imputation


mlflow.set_tracking_uri("file:///mlruns")
mlflow.set_experiment("Price_pred takibi")

def load_config(config_path:str)->Dict[str,Any]: #(5)'->' işareti bize str şeklinde gelecek yol içerisindeki dosyaların içeriğini neye dönüştürmesini istediğimizi belirtiyoruz
    #bu durumda dictionary şeklinde değişkenin tanımlaması str ama içerisindeki değer her tür olabilir demektir[dosya_yolu:Path]
    if not os.path.exists(config_path):
        raise FileNotFoundError("Config dosyası bulunamadı")
    
    with open(config_path,'r') as file:#(6)config dosyası yaml uzantılı olduğu için sadece okuma moduyla açıyor ve okuyoruz 
        return yaml.safe_load(file)
    

def run_pipeline(config_path:str="config/config.yaml"):#(2)genel bilgileri modülerliğe uygun olması için config.yaml dosyasından aldığımız için 
 #bu dosyasının yürütülmesi sırasında gerekecek bilgileri cınfig dosyasından almak için parametre olarak verdik

 with mlflow.start_run() as run:#(3)projede mlflow ile takip yapacağımız için buradan başlıyoruz

    print("------------ İş akışı başlıyor---------")

    config = load_config(config_path)#(4) bilgileri almamız için dosyayı okumamız gerekiyor bu fonksiyonu aynı dosya içinde oluşturduk
    data_config = config['data']#(7)config dosyası içindeki data bölümünü bu değişkene kolay kullanım için atıyoruz

    impute_strategy = config.get("preprocessing",{}).get("missing_values",{}).get("numerical_strategy","median")
    #(8)config dosyasından eksik değerlere uygulanacak işlemi getiriyor
    mlflow.log_param("test_size",config["model"]["test_size"])#(9) yien config dosyasında bulunan test veri boyutunu getiriyor
    mlflow.log_param("model_name","LinearRegression")
 
    df_raw = load_raw_data(data_path=data_config['data_path'])#(10)load_raw_data fonksiyonunu kullanarak 
    df_imputed_raw = handle_num_imputation(df_raw,strategy=impute_strategy)#(13)mesela eksik değer işini bitirmek için karışıklığı önlemek amaçlı veriyi değişkenlere atıyarak ilerliyoruz
    df_features=features(df_imputed_raw)#(17)features fonksiyonuna yönlendiriyor

    impute_strategy = config.get("preprocessing",{}).get("missing_values",{}).get("numerical_strategy","median")
    df_imputed=handle_num_imputation(df_features,strategy=impute_strategy)#(19)oluşan yeni sütunlarda eksik olma ihtimalien karşın tekrardan eksik değer doldurma yapılıyor

    df_processed = handle_cat_values(df_imputed)#(20)kategorik değerleri doldurma
    initial_rows = len(df_processed)
    df_processed.dropna(inplace=True)
    final_rows = len(df_processed)

    print(f"\n✅ EK TEMİZLİK: {initial_rows - final_rows} satır (NaN içeren) düşürüldü.")
    saved_file_path(df_processed,data_config['procces_data_path'])

    if df_processed.isnull().any().any():#(21)bölünem olmadan önce datada kontroller 
         print("\n>>> UYARI: VERİ BÖLÜNMEDEN ÖNCE HALA NaN VAR! <<<")
         # NaN içeren ilk sütunu yazdır
         nan_cols = df_processed.columns[df_processed.isnull().any()].tolist()
         print(f"Hala NaN içeren sütunlar: {nan_cols}")
    else:
         print("\n>>> ONAY: VERİDE HİÇBİR EKSİK DEĞER KALMADI. DEVAM EDİLİYOR. <<<")


    x_train,x_test,y_train,y_test =split_data(df_processed,config)#(22)datayı eğitim için ayırma fonksiyonu

    model_path = config["model"]["model_path"]#(27)modeli kaydetmek için dosya yolu
    trained_model,cv_mean_score=train_model(x_train,y_train,config,model_path)#(28)train_model fonksiyonuna yönlendirme

    evaluate_dir = config["evaluate"]["results_dir"]
    test_metrics = evaluate_model(x_test,y_test,config,model_path,evaluate_dir)#(33)evaulate_model fonksiyonunu çağırır

    if test_metrics:
       mlflow.log_metrics(test_metrics)

 

    mlflow.sklearn.log_model(trained_model,"model")

    print("------------ Akış tamamlandı-------------")

    return x_train,x_test,y_train,y_test,trained_model
  