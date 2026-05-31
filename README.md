# Kentsel Göç Risk Analizi - Karar Destek Sistemi

> Ani göç dalgalarının şehir altyapısı üzerindeki risklerini **Random Forest** yapay zeka modeli ile tahmin eden web tabanlı bir Karar Destek Sistemi (KDS).

---

## Proje Hakkında

Bu sistem; göç hızı, altyapı skoru ve kamu hizmetleri doluluk oranı gibi üç temel girdiyi kullanarak bir şehir bölgesinin **yüksek risk** mi yoksa **güvenli bölge** mi olduğunu tahmin eder. Model, 1200 sentetik örnek üzerinde eğitilmiş olup test doğruluğu yüksektir.

### Giriş Parametreleri

| Parametre | Açıklama | Aralık |
|---|---|---|
| Göç Hızı | Bölgeye günlük gelen kişi sayısı | 100 - 6000 |
| Altyapı Skoru | Mevcut altyapı kalitesi (1=çok kötü, 10=mükemmel) | 1 - 10 |
| Kamu Doluluk (%) | Kamu hizmetleri (hastane, okul vb.) doluluk oranı | 40 - 100 |

### Risk Kuralları

- Göç hızı **> 3500** VE altyapı skoru **<= 4** ise → **Yüksek Risk**
- Kamu doluluk **> %85** VE altyapı skoru **<= 5** ise → **Yüksek Risk**
- Diğer durumlar → **Güvenli Bölge**

---

## Dosya Yapısı

```
Goc_KDS_Projesi/
├── app.py                  # Yapay zeka modeli + FastAPI sunucusu
├── index.html              # Web arayüzü (ön yüz)
├── goc_risk_modeli.pkl     # Eğitilmiş model dosyası (otomatik oluşur)
└── README.md               # Bu dosya
```

---

## Kurulum ve Çalıştırma

### Gereksinimler

- Python 3.9 veya üzeri
- pip paket yöneticisi

### 1. Adım: Kütüphaneleri Yükle

Terminali açın ve işletim sisteminize göre aşağıdaki komutu çalıştırın:

**Windows (Komut İstemi / PowerShell):**
```
py -m pip install pandas numpy scikit-learn joblib fastapi uvicorn nest_asyncio
```

**macOS / Linux:**
```bash
pip install pandas numpy scikit-learn joblib fastapi uvicorn nest_asyncio
```

### 2. Adım: Sunucuyu Başlat

**Windows:**
```
py app.py
```

**macOS / Linux:**
```bash
python app.py
```

İlk çalıştırmada model otomatik olarak eğitilir ve `goc_risk_modeli.pkl` dosyası oluşturulur.

### 3. Adım: Arayüze Eriş

Tarayıcınızda şu adresi açın:

```
http://127.0.0.1:8000
```

---

## API Kullanimi

Sunucu çalışırken REST API'ye doğrudan istek de gönderebilirsiniz:

```
GET http://127.0.0.1:8000/tahmin?goc_hizi=4000&altyapi_skoru=3&kamu_doluluk=90
```

**Örnek Yanıt:**

```json
{
  "tahmin": "Yüksek Risk!",
  "risk_skoru": 87.50
}
```

---

## Kullanilan Teknolojiler

| Katman | Teknoloji |
|---|---|
| Yapay Zeka | scikit-learn (Random Forest) |
| Veri İşleme | pandas, numpy |
| Backend API | FastAPI, uvicorn |
| Model Kayıt | joblib |
| Ön Yüz | HTML, CSS, JavaScript |

---

## Gelistirici

**Ali Erkan**
