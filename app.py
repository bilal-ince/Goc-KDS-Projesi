import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn
import nest_asyncio

# =====================================================================
# 3. ADIM: VERİ SETİNİN TASARLANMASI (SENTETİK VERİ FABRİKASI)
# =====================================================================
MODEL_FILE = 'goc_risk_modeli.pkl'

print("🔄 Adım 3: Gerçekçi göç senaryoları için sentetik veri üretiliyor...")

n_ornek = 1200 
np.random.seed(42) # Her çalıştırmada aynı verileri üreterek tutarlılık sağlar

goc_hizi = np.random.randint(100, 6000, n_ornek)
altyapi_skoru = np.random.randint(1, 11, n_ornek)
kamu_doluluk = np.random.randint(40, 101, n_ornek)

risk = []
for i in range(n_ornek):
    if goc_hizi[i] > 3500 and altyapi_skoru[i] <= 4:
        risk.append(1)
    elif kamu_doluluk[i] > 85 and altyapi_skoru[i] <= 5:
        risk.append(1)
    else:
        risk.append(0)

df = pd.DataFrame({
    'Goc_Hizi': goc_hizi,
    'Altyapi_Skoru': altyapi_skoru,
    'Kamu_Doluluk': kamu_doluluk,
    'Risk': risk
})

print("✅ Veri seti başarıyla oluşturuldu tablonun ilk 5 satırı:")
print(df.head())
print("-" * 50)

# =====================================================================
# 4. ADIM: YAPAY ZEKA MODELİNİN EĞİTİLMESİ (MACHINE LEARNING)
# =====================================================================
print("🧠 Adım 4: Yapay zeka modeli (Random Forest) eğitiliyor...")

X = df[['Goc_Hizi', 'Altyapi_Skoru', 'Kamu_Doluluk']]
y = df['Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

tahminler = model.predict(X_test)
dogruluk = accuracy_score(y_test, tahminler)

print(f"🎯 Model Eğitimi Tamamlandı! Test Doğruluk Skoru (Accuracy): %{dogruluk * 100:.2f}")
print("\n📊 Detaylı Performans Raporu (Classification Report):")
print(classification_report(y_test, tahminler))

joblib.dump(model, MODEL_FILE)
print(f"💾 Yapay zeka beyni '{MODEL_FILE}' olarak başarıyla diske kaydedildi!")
print("=" * 50)

# =====================================================================
# 5. ADIM: BACKEND API SUNUCUSUNUN YAZILMASI (FASTAPI)
# =====================================================================
print("🌐 Adım 5: FastAPI Karar Destek API sunucusu hazırlanıyor...")

app = FastAPI(title="Göç Yönetimi Karar Destek Sistemi")

# DİKKAT: Mac (Python 3.14) AnyIO hatasını aşmak için fonksiyon 'async' yapıldı.
@app.get("/tahmin")
async def tahmin_et(goc_hizi: int, altyapi_skoru: int, kamu_doluluk: int):
    yeni_veri = pd.DataFrame([[goc_hizi, altyapi_skoru, kamu_doluluk]], 
                             columns=['Goc_Hizi', 'Altyapi_Skoru', 'Kamu_Doluluk'])
    
    sonuc = model.predict(yeni_veri)
    olasilik = model.predict_proba(yeni_veri)[0][1]
    
    risk_durumu = "Yüksek Risk!" if sonuc[0] == 1 else "Güvenli Bölge"
    
    return {
        "tahmin": risk_durumu, 
        "risk_skoru": round(olasilik * 100, 2)
    }

# DİKKAT: Mac (Python 3.14) AnyIO hatasını aşmak için fonksiyon 'async' yapıldı.
@app.get("/", response_class=HTMLResponse)
async def arayuz():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h3>Hata: 'index.html' dosyası bulunamadı! Lütfen frontend dosyasını oluşturun.</h3>"

if __name__ == "__main__":
    print("🚀 KDS Sunucusu ayağa kalkıyor! http://127.0.0.1:8000 adresinden erişebilirsiniz.")
    nest_asyncio.apply()
    uvicorn.run(app, host="127.0.0.1", port=8000)