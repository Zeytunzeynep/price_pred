import sys
import os
from src.pipeline import run_pipeline

#temel amacım kodun akışını takip ederek mantığı daha iyi otutturmak ve kontrol etmek

def main():
    try:
        x_train,x_test,y_train,y_test,trained_model =run_pipeline(config_path="config/config.yaml")
        #(1)run_pipeline fonksiyonu bize bu değerleri döndüreceği için ve bu değerleri alacağımız yeri gösterdik


        print("Model eğitimi bunun altında başlayacak")
        print(f"test boyutu: {x_train.shape}")

    except FileNotFoundError as e:
        print(f"Hata: {e}")
        print("Config dosyasının projede yer aldığını kontrol edin")

    except ValueError as e:
        print(f"Hata:{e}")


if __name__ =="__main__": # program çalışmaya başlarken ilk etapta çalıştırılacak dosyasının adı burada verilir bu formatta
    main()


