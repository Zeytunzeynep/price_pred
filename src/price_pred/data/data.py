import os
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Dict,Any,Tuple



def load_raw_data(data_path:str) -> pd.DataFrame: #(11) verilen parametreyi dataframe olarak görmek istiyoruz
    if not os.path.exists(data_path):
       raise FileNotFoundError("Dosya yolu bulunamadı",{data_path})
    
    print("Dosya yükleniyor")
    df=pd.read_csv(data_path)#(12)csv dosyasını yani veriyi okuyoruz
    return df

def saved_file_path(df:pd.DataFrame,save_path:str):

    #save_path kaydedilecek dosya yolu

    df.to_csv(save_path,index=False)
    print("Dosya kaydedildi")


def split_data(df:pd.DataFrame,config:Dict[str,Any])->Tuple[pd.DataFrame,pd.DataFrame,pd.Series,pd.Series]:#(23)series ve dataframe olmasıının nedeni X ve y'den kaynaklanıyor
    #y hedef sütun yani tek ama X geri kalan hepsi olduğu için dataframe kullanılır

    target_col=config.get("data",{}).get("target_column")#(24)Configten hedef sütunu alma
    model_config = config.get("model",{}) 
    test_size = model_config.get("test_size",0.2)#(25)0.2 vb değerler default
    random_state =model_config.get("random_state",42)

    if not target_col or target_col not in df.columns:
        raise ValueError(f"Hedef sütunu {target_col} config dosyasında bulunamadı") 
    
    x=df.drop(target_col,axis=1)
    y=df[target_col]

    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=test_size,random_state=random_state)
    print(f"Veri {test_size} oranında bölündü")#(26)bölünme yapıldı ve sonrasında kullanılacaklar return edildi

    return x_test,x_train,y_test,y_train
