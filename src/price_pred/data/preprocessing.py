import pandas as pd
from typing import Dict,Any
import numpy as np

def handle_num_imputation(df:pd.DataFrame,strategy:str="median")->pd.DataFrame:#(14)buradaki eksiklik sayısal değerler için o yüzden stratejiyi parametre kısmında belirttik
    df_clean=df.copy()

    df_clean.replace([np.inf,-np.inf],np.nan,inplace=True)
    exclude_cols = ['ocean_proximity', 'median_house_value'] # (15)Kategorik ve Hedef sütunları

    numerical_cols = [col for col in df_clean.columns 
                      if col not in exclude_cols and df_clean[col].dtype != 'object']
    
    # ÖNEMLİ EK: Eğer total_bedrooms object ise, onu da ekleyelim (Bu satır sorununuzu çözebilir!)
    if 'total_bedrooms' in df_clean.columns and df_clean['total_bedrooms'].dtype == 'object':
         # Eğer object ise, hata vermemek için önce sayıya çevirmeye zorlayın (NaN oluşabilir)
         df_clean['total_bedrooms'] = pd.to_numeric(df_clean['total_bedrooms'], errors='coerce')
         numerical_cols.append('total_bedrooms')

    for col in numerical_cols:
        if df_clean[col].isnull().any():#(16)burada ekisk değerleri dolduruyoruz
            if strategy == "median":
                filler=df_clean[col].median()

            else:
                filler = df_clean[col].mean()

    print(f"Nan meselesi çözüldü->{strategy}")
    return df_clean



def features(df:pd.DataFrame)->pd.DataFrame:#(18)bu fonksiyonda genel olarak yeni sütunlar oluşturuyoruz ve modelin öğrenmesini arttırmaya çalışıyoruz özellik mühendisliği kullanarak

    df_new = df.copy()

    if "total_rooms" in df_new.columns and "total_bedrooms" in df_new.columns:
        df_new["living_area"]=df_new["total_rooms"]-df_new["total_bedrooms"]
    
    if "median_income" in df_new.columns and "households" in df_new.columns:
        df_new["income_per_person"]=df_new["median_income"]/df_new["households"]

    print("Sütunlar eklendi")

    if "living_area" in df_new.columns:
        print("DEBUG: 'living_area' sütunu başarıyla oluşturulmuştur!")
        print(f"Mevcut Sütunlar: {df_new.columns.tolist()}")
    else:
        print("DEBUG: HATA! 'living_area' sütunu oluşturulamadı!")
        print(f"DEBUG: HATA! Koşul çalışmadı. Mevcut Sütunlar: {df_new.columns.tolist()}")

    return df_new

def handle_cat_values(df:pd.DataFrame) -> pd.DataFrame:

    cat_cols= df.select_dtypes(include=['object']).columns.to_list()

    if not cat_cols:
        print("İstenilen sütun bulunamadı")
        return df
    
    df_encoded=pd.get_dummies(df,columns=cat_cols,drop_first=True)
    print(f"OneHot encoding uygulandı:{cat_cols}")
    return df_encoded
  

   


