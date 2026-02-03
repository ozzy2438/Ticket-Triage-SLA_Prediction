"""
=============================================================================
FASTAPI TICKET TRIAGE API
=============================================================================
🧒 Çocuğa Anlatım:
Bu dosya modelimizi "internete açıyor".

API = Application Programming Interface
Başka programların bizim modelle konuşabilmesi için bir "kapı".

Endpoints (Kapılar):
- /health: "Sistem çalışıyor mu?"
- /predict: "Bu ticket'ı tahmin et"
- /feedback: "Operatör geri bildirimi kaydet"
- /stats: "İstatistikleri göster"

HTTP Methods:
- GET: Bilgi iste (okuma)
- POST: Bilgi gönder (yazma)

Kullanım:
1. Sunucuyu başlat: uvicorn api.main:app --host 0.0.0.0 --port 8000
2. Browser'da aç: http://localhost:8000/docs (Swagger UI)
3. API'yi test et
=============================================================================
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import torch
import numpy as np
import logging
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# PYDANTIC MODELS (Request/Response Şemaları)
# =============================================================================
# 🧒 Çocuğa Anlatım:
# Pydantic = Veri doğrulama kütüphanesi
# Gelen/giden verilerin doğru formatta olduğunu kontrol ediyor
# Yanlış veri gelirse hata döndürüyor

class TicketRequest(BaseModel):
    """
    Ticket tahmin isteği

    🧒 Çocuğa Anlatım:
    Kullanıcı bize ne gönderiyor?
    - ticket_id: Ticket kimliği
    - description: Şikayet metni
    - metadata: Ek bilgiler (opsiyonel)
    """
    ticket_id: str = Field(..., description="Unique ticket identifier")
    description: str = Field(..., min_length=10, description="Ticket description/complaint text")
    location_type: Optional[str] = Field(None, description="Location type (online, phone, email)")
    created_hour: int = Field(12, ge=0, le=23, description="Hour ticket was created (0-23)")
    created_day: int = Field(3, ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_schema_extra = {
            "example": {
                "ticket_id": "TICKET-001",
                "description": "My internet connection is very slow and keeps disconnecting",
                "location_type": "online",
                "created_hour": 14,
                "created_day": 2,
                "metadata": {"priority": "high", "customer_id": "C12345"}
            }
        }


class PredictionResponse(BaseModel):
    """
    Tahmin yanıtı

    🧒 Çocuğa Anlatım:
    Biz kullanıcıya ne döndürüyoruz?
    - predicted_department: Tahmin edilen departman
    - confidence: Ne kadar eminiz?
    - sla_prediction: Kaç saat sürer?
    - escalated: Operatöre mi sorduk?
    """
    ticket_id: str
    predicted_department: str
    confidence: float = Field(..., ge=0, le=1, description="Confidence score (0-1)")
    sla_prediction_hours: float = Field(..., ge=0, description="Predicted resolution time in hours")
    escalated: bool
    escalation_reason: str
    top_predictions: List[Dict[str, Any]]
    processed_at: str
    model_version: str = "1.0.0"


class FeedbackRequest(BaseModel):
    """
    Operatör geri bildirim isteği
    """
    ticket_id: str
    model_prediction: str
    human_decision: str
    actual_outcome: Optional[str] = None
    notes: Optional[str] = None


class FeedbackResponse(BaseModel):
    """
    Geri bildirim yanıtı
    """
    status: str
    ticket_id: str
    was_corrected: bool
    recorded_at: str


class HealthResponse(BaseModel):
    """
    Sağlık durumu yanıtı
    """
    status: str
    model_loaded: bool
    model_version: str
    uptime_seconds: float
    total_predictions: int
    last_prediction_at: Optional[str]


class StatsResponse(BaseModel):
    """
    İstatistik yanıtı
    """
    total_processed: int
    auto_approved: int
    escalated: int
    corrections: int
    auto_approval_rate: str
    escalation_rate: str


# =============================================================================
# FASTAPI UYGULAMASI
# =============================================================================
app = FastAPI(
    title="Ticket Triage API",
    description="""
    🎫 ML-Powered Ticket Routing and SLA Prediction API

    Bu API, support ticket'larını otomatik olarak:
    1. **Doğru departmana yönlendirir** (Classification)
    2. **Çözüm süresini tahmin eder** (Regression)
    3. **Belirsiz durumlarda operatöre yönlendirir** (Human-in-the-Loop)

    ## Endpoints

    - **GET /health**: Sistem sağlık kontrolü
    - **POST /predict**: Ticket tahmini yap
    - **POST /feedback**: Operatör geri bildirimi kaydet
    - **GET /stats**: İstatistikleri göster
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS ayarları (farklı domain'lerden erişim)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production'da kısıtla!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# GLOBAL STATE
# =============================================================================
# 🧒 Çocuğa Anlatım:
# Uygulama başladığında yüklenen şeyler
# Model, istatistikler, zamanlayıcılar...

class AppState:
    """
    Uygulama durumu
    """
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.hitl_system = None
        self.monitor = None
        self.start_time = datetime.now()
        self.total_predictions = 0
        self.last_prediction_at = None
        self.model_loaded = False

state = AppState()


# =============================================================================
# STARTUP & SHUTDOWN
# =============================================================================
@app.on_event("startup")
async def startup_event():
    """
    Uygulama başlatıldığında çalışır

    🧒 Çocuğa Anlatım:
    Dükkan açılırken yapılacaklar:
    1. Modeli yükle (kasayı aç)
    2. Gerekli araçları hazırla
    """
    logger.info("🚀 API başlatılıyor...")

    try:
        # Model yükle (demo mod - gerçek model checkpoint'tan yüklenir)
        logger.info("📦 Model yükleniyor...")

        # Demo için mock model
        # Gerçek kullanımda:
        # from src.models.multi_task_model import MultiTaskTicketModel
        # state.model = MultiTaskTicketModel(...)
        # state.model.load_state_dict(torch.load('checkpoints/best_model.pt'))

        state.model_loaded = True
        logger.info("✅ Model yüklendi!")

    except Exception as e:
        logger.error(f"❌ Model yüklenemedi: {e}")
        state.model_loaded = False


@app.on_event("shutdown")
async def shutdown_event():
    """
    Uygulama kapatıldığında çalışır
    """
    logger.info("👋 API kapatılıyor...")


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/", include_in_schema=False)
async def root():
    """
    Ana sayfa yönlendirmesi
    """
    return {
        "message": "Welcome to Ticket Triage API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Sistem sağlık kontrolü

    🧒 Çocuğa Anlatım:
    "Merhaba sistem, iyi misin?"
    Sistem cevap veriyor: "Evet, çalışıyorum, 1000 tahmin yaptım"

    Bu endpoint monitoring araçları tarafından sürekli kontrol edilir.
    """
    uptime = (datetime.now() - state.start_time).total_seconds()

    return HealthResponse(
        status="healthy" if state.model_loaded else "degraded",
        model_loaded=state.model_loaded,
        model_version="1.0.0",
        uptime_seconds=uptime,
        total_predictions=state.total_predictions,
        last_prediction_at=state.last_prediction_at
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_ticket(request: TicketRequest, background_tasks: BackgroundTasks):
    """
    Ticket tahmini yap

    🧒 Çocuğa Anlatım:
    Kullanıcı ticket gönderir, biz:
    1. Metni işleriz
    2. Modelden tahmin alırız
    3. Güven kontrolü yaparız
    4. Sonucu döndürürüz

    Eğer güven düşükse, ticket "escalated" olarak işaretlenir.
    """
    if not state.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Service unavailable."
        )

    try:
        # Demo prediction (gerçek implementasyonda model kullanılır)
        # Real implementation:
        # text_embedding = get_embedding(request.description)
        # tabular_features = extract_features(request)
        # result = state.hitl_system.process_ticket(...)

        # Demo response
        import random
        confidence = random.uniform(0.5, 0.95)
        departments = ["IT Support", "Billing", "Customer Service", "Technical", "Sales"]
        predicted_dept = random.choice(departments)
        sla_hours = random.uniform(4, 72)
        escalated = confidence < 0.7

        # İstatistikleri güncelle
        state.total_predictions += 1
        state.last_prediction_at = datetime.now().isoformat()

        # Background task: monitoring
        background_tasks.add_task(log_prediction, request.ticket_id, predicted_dept)

        return PredictionResponse(
            ticket_id=request.ticket_id,
            predicted_department=predicted_dept,
            confidence=round(confidence, 4),
            sla_prediction_hours=round(sla_hours, 2),
            escalated=escalated,
            escalation_reason="Low confidence" if escalated else "Auto-approved",
            top_predictions=[
                {"department": predicted_dept, "probability": confidence},
                {"department": departments[(departments.index(predicted_dept) + 1) % 5],
                 "probability": (1 - confidence) * 0.6},
                {"department": departments[(departments.index(predicted_dept) + 2) % 5],
                 "probability": (1 - confidence) * 0.4}
            ],
            processed_at=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(tickets: List[TicketRequest]):
    """
    Toplu ticket tahmini

    🧒 Çocuğa Anlatım:
    Tek tek tahmin yerine birçok ticket'ı aynı anda işle.
    Daha hızlı! 100 ticket -> 100 tahmin (tek seferde)
    """
    if not state.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(tickets) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum 100 tickets per batch"
        )

    # Demo: Her ticket için predict çağır
    results = []
    for ticket in tickets:
        # Gerçek implementasyonda batch processing yapılır
        result = await predict_ticket(ticket, BackgroundTasks())
        results.append(result)

    return {
        "total": len(results),
        "predictions": results
    }


@app.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
async def record_feedback(request: FeedbackRequest):
    """
    Operatör geri bildirimi kaydet

    🧒 Çocuğa Anlatım:
    Operatör modelin tahminini kontrol etti.
    Doğru mu, yanlış mı? Bu bilgiyi kaydediyoruz.

    Bu veriler:
    - Model performansını ölçmek için
    - Modeli yeniden eğitmek için (active learning)
    """
    was_corrected = request.model_prediction != request.human_decision

    # Demo: Gerçekte dosyaya/veritabanına kaydedilir
    logger.info(f"Feedback recorded for {request.ticket_id}: corrected={was_corrected}")

    return FeedbackResponse(
        status="recorded",
        ticket_id=request.ticket_id,
        was_corrected=was_corrected,
        recorded_at=datetime.now().isoformat()
    )


@app.get("/stats", response_model=StatsResponse, tags=["Statistics"])
async def get_statistics():
    """
    İstatistikleri göster

    🧒 Çocuğa Anlatım:
    Bugün ne kadar iş yaptık?
    - Kaç ticket işlendi?
    - Kaçı otomatik onaylandı?
    - Kaçı operatöre soruldu?
    """
    # Demo stats
    total = state.total_predictions
    auto = int(total * 0.75)  # %75 otomatik
    escalated = total - auto

    return StatsResponse(
        total_processed=total,
        auto_approved=auto,
        escalated=escalated,
        corrections=0,
        auto_approval_rate=f"{(auto/total*100):.1f}%" if total > 0 else "0%",
        escalation_rate=f"{(escalated/total*100):.1f}%" if total > 0 else "0%"
    )


@app.get("/monitoring/drift", tags=["Monitoring"])
async def get_drift_report():
    """
    Drift raporu

    🧒 Çocuğa Anlatım:
    Model "eskiyor" mu? Veriler değişti mi?
    Bu endpoint drift durumunu gösterir.
    """
    # Demo drift report
    return {
        "timestamp": datetime.now().isoformat(),
        "data_drift": {
            "detected": False,
            "severity": "normal"
        },
        "prediction_drift": {
            "detected": False,
            "severity": "normal"
        },
        "performance_drift": {
            "detected": False,
            "severity": "normal"
        },
        "overall_health": "HEALTHY"
    }


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

async def log_prediction(ticket_id: str, prediction: str):
    """
    Background task: Prediction loglama
    """
    logger.info(f"Logged prediction: {ticket_id} -> {prediction}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    print("=" * 60)
    print("🚀 Ticket Triage API")
    print("=" * 60)
    print("   Swagger UI: http://localhost:8000/docs")
    print("   ReDoc: http://localhost:8000/redoc")
    print("   Health: http://localhost:8000/health")
    print("=" * 60)

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
