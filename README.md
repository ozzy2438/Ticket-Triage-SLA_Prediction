# 🎫 Ticket Triage + SLA Prediction System

> **2026 İş Dünyası için ML Çözümü**: Otomatik ticket yönlendirme ve SLA süresi tahmini

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 Problem

Şirketlerin müşteri destek sistemlerinde karşılaştığı sorunlar:

| Problem | Sonuç |
|---------|-------|
| Yanlış departmana yönlendirme | Çözüm süresi uzar |
| Manuel önceliklendirme | Tutarsızlık |
| SLA ihlali | Ceza/itibar kaybı |
| Belirsiz durumlar | Müşteri memnuniyetsizliği |

## 💡 Çözüm

Bu proje **çok görevli (multi-task) bir ML sistemi** sunuyor:

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Müşteri Ticket │ --> │   ML Modelleri   │ --> │ Operatör Onayı  │
│  (Metin + Veri) │     │ Routing + SLA    │     │ Human-in-Loop   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Özellikler

- ✅ **Model 1**: Çok sınıflı sınıflandırma (departman routing)
- ✅ **Model 2**: SLA süresi tahmini (regresyon)
- ✅ **Human-in-the-Loop**: Düşük güvende operatöre yönlendirme
- ✅ **Monitoring**: Drift algılama ve alarm sistemi
- ✅ **Kalibrasyon**: Güvenilir belirsizlik tahmini

---

## 🏗️ Mimari

```
                    ┌─────────────────────────┐
                    │      INPUT LAYER        │
                    │  Text + Tabular Data    │
                    └───────────┬─────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        │                                               │
        ▼                                               ▼
┌───────────────────┐                         ┌───────────────────┐
│   Text Encoder    │                         │  Tabular Encoder  │
│  (Transformer)    │                         │  (Dense Layers)   │
└────────┬──────────┘                         └────────┬──────────┘
         │                                              │
         │            ┌─────────────────┐               │
         └───────────►│ Shared Backbone │◄──────────────┘
                      │  (Fusion Layer) │
                      └────────┬────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
┌───────────────────┐ ┌───────────────────┐ ┌───────────────────┐
│  Classification   │ │    Regression     │ │   Uncertainty     │
│      Head         │ │       Head        │ │       Head        │
│  (Routing Task)   │ │   (SLA Task)      │ │  (Calibration)    │
└───────────────────┘ └───────────────────┘ └───────────────────┘
```

---

## 📂 Proje Yapısı

```
ticket-triage-ml/
│
├── 📁 data/                    # Veri dosyaları
│   ├── raw/                    # Ham veri
│   ├── processed/              # İşlenmiş veri
│   └── embeddings/             # Önceden hesaplanmış embedding'ler
│
├── 📁 notebooks/               # Jupyter notebooks
│   └── 01_complete_tutorial.ipynb  # Eğitici tutorial
│
├── 📁 src/                     # Kaynak kod
│   ├── data/                   # Veri işleme
│   │   ├── preprocessing.py    # Metin ve özellik işleme
│   │   └── dataset.py          # PyTorch Dataset
│   ├── models/                 # Model tanımları
│   │   ├── multi_task_model.py # Ana multi-task model
│   │   └── losses.py           # Kayıp fonksiyonları
│   ├── training/               # Eğitim
│   │   └── trainer.py          # Eğitim döngüsü
│   ├── inference/              # Çıkarım
│   │   └── hitl.py             # Human-in-the-loop
│   └── monitoring/             # İzleme
│       └── drift_detection.py  # Drift algılama
│
├── 📁 api/                     # FastAPI uygulaması
│   └── main.py                 # API endpoints
│
├── 📁 configs/                 # Konfigürasyon
│   ├── model_config.yaml       # Model parametreleri
│   ├── training_config.yaml    # Eğitim ayarları
│   └── monitoring_config.yaml  # İzleme ayarları
│
├── 📁 tests/                   # Test dosyaları
│
├── 📄 Dockerfile               # Docker container
├── 📄 docker-compose.yml       # Docker orchestration
├── 📄 requirements.txt         # Python bağımlılıkları
└── 📄 README.md                # Bu dosya
```

---

## 🚀 Hızlı Başlangıç

### 1. Kurulum

```bash
# Repo'yu klonla
git clone https://github.com/your-org/ticket-triage-ml.git
cd ticket-triage-ml

# Virtual environment oluştur
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya: venv\Scripts\activate  # Windows

# Bağımlılıkları yükle
pip install -r requirements.txt

# NLTK data indir
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 2. API'yi Başlat

```bash
# Geliştirme modu
uvicorn api.main:app --reload --port 8000

# Production
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 3. Docker ile Başlat

```bash
# Build ve başlat
docker-compose up -d

# Logları izle
docker-compose logs -f api

# Durdur
docker-compose down
```

### 4. API Dokümantasyonu

Tarayıcıda aç:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📊 Metrikler

### Routing (Sınıflandırma)

| Metrik | Hedef | Açıklama |
|--------|-------|----------|
| **Macro-F1** | > 0.75 | Ana metrik, sınıf dengesiz |
| Accuracy | > 0.80 | Genel doğruluk |
| Top-3 Accuracy | > 0.95 | İlk 3 tahmin içinde doğru |

### SLA (Regresyon)

| Metrik | Hedef | Açıklama |
|--------|-------|----------|
| **MAE** | < 6 saat | Ortalama hata |
| **Breach Recall** | > 0.90 | İhlalleri yakalama (KRİTİK!) |
| RMSE | < 12 saat | Büyük hatalara duyarlı |

---

## 🔧 Konfigürasyon

### Model Parametreleri (`configs/model_config.yaml`)

```yaml
text_encoder:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  embedding_dim: 384

shared_backbone:
  hidden_dims: [256, 128]

regularization:
  dropout_rate: 0.3
```

### Eğitim Parametreleri (`configs/training_config.yaml`)

```yaml
training:
  batch_size: 64
  epochs: 50
  learning_rate: 0.001

loss:
  alpha: 1.0  # Classification weight
  beta: 0.5   # Regression weight
  gamma: 0.1  # Calibration weight

early_stopping:
  patience: 5
```

---

## 🔄 Human-in-the-Loop

Sistem belirsiz durumlarda otomatik eskalasyon yapar:

```python
# Eskalasyon kriterleri
confidence_threshold = 0.7      # Güven < %70 ise sor
top2_diff_threshold = 0.15      # İlk 2 tahmin < %15 fark ise sor
novelty_threshold = 3.0         # Yeni konu tespit edilirse sor
```

### API Kullanımı

```python
import requests

# Ticket tahmini
response = requests.post("http://localhost:8000/predict", json={
    "ticket_id": "T-001",
    "description": "My internet is not working",
    "created_hour": 14,
    "created_day": 2
})

result = response.json()
print(f"Department: {result['predicted_department']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"SLA: {result['sla_prediction_hours']:.1f} hours")
print(f"Escalated: {result['escalated']}")
```

---

## 📡 Monitoring

### Drift Türleri

1. **Data Drift**: Gelen veriler değişti mi?
2. **Prediction Drift**: Tahmin dağılımı değişti mi?
3. **Performance Drift**: Model performansı düştü mü?

### Alarm Seviyeleri

- 🟢 **Normal**: Her şey yolunda
- 🟡 **Warning**: Dikkat, izleme altında
- 🔴 **Critical**: Acil müdahale gerekli

---

## 🧪 Test

```bash
# Tüm testleri çalıştır
pytest tests/

# Coverage ile
pytest --cov=src tests/

# Sadece belirli testler
pytest tests/test_model.py -v
```

---

## 📈 Veri Setleri

### NYC 311 Service Requests
- URL: https://data.cityofnewyork.us/
- Kategoriler, timestamps, metin
- 10M+ kayıt

### CFPB Consumer Complaints (Alternatif)
- URL: https://www.consumerfinance.gov/
- Finansal şikayetler
- Detaylı kategorizasyon

---

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add amazing feature'`)
4. Branch'i push edin (`git push origin feature/amazing-feature`)
5. Pull Request açın

---

## 📄 Lisans

MIT License - Detaylar için `LICENSE` dosyasına bakın.

---

## 👥 Ekip

- **ML Engineering**: Model geliştirme ve eğitim
- **Backend**: API ve altyapı
- **MLOps**: Deployment ve monitoring

---

## 📞 İletişim

- **Issues**: GitHub Issues üzerinden
- **Email**: ml-team@company.com

---

<p align="center">
  <b>🎫 Ticket Triage ML System</b><br>
  <i>2026 için hazır, ölçeklenebilir, production-ready</i>
</p>
