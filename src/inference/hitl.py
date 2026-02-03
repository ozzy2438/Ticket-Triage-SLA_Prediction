"""
=============================================================================
HUMAN-IN-THE-LOOP (HITL) SİSTEMİ
=============================================================================
🧒 Çocuğa Anlatım:
Model bazen emin olamaz. O zaman ne yapmalı?

Yanlış cevap vermektense "Emin değilim, bir yetişkine soralım!" demeli.

Bu sistemde:
1. Model tahmin yapar + "Ne kadar eminim?" der
2. Güven düşükse -> Operatöre yönlendir
3. Operatör karar verir
4. Geri bildirim toplanır -> Model gelişir

Akış:
┌─────────────────┐
│  Yeni Ticket    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Model Tahmini  │
│  + Güven Skoru  │
└────────┬────────┘
         │
    Güven < %70?
         │
    ┌────┴────┐
   Hayır     Evet
    │         │
    ▼         ▼
┌────────┐ ┌─────────────┐
│ Otomatik│ │ Operatöre   │
│  Onay   │ │ Yönlendir   │
└────────┘ └──────┬──────┘
                  │
                  ▼
           ┌─────────────┐
           │ Operatör    │
           │ Karar Verir │
           └──────┬──────┘
                  │
                  ▼
           ┌─────────────┐
           │  Geri       │
           │  Bildirim   │
           └─────────────┘
=============================================================================
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class HumanInTheLoopSystem:
    """
    Human-in-the-Loop Ticket Triage Sistemi

    🧒 Çocuğa Anlatım:
    Bu sınıf modelin "belirsiz" olduğu durumları tespit ediyor
    ve insan operatöre yönlendiriyor.

    3 Temel Bileşen:
    1. Confidence Estimator: "Ne kadar eminim?"
    2. Escalation Logic: "Operatöre sormalı mıyım?"
    3. Feedback Collector: "Operatör ne dedi?"
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        label_encoder,
        confidence_threshold: float = 0.7,
        top2_diff_threshold: float = 0.15,
        novelty_threshold: float = 3.0,
        feedback_log_path: str = "logs/feedback.jsonl"
    ):
        """
        Args:
            model: Eğitilmiş model
            device: Torch device
            label_encoder: Sınıf isimlerini decode etmek için
            confidence_threshold: Güven eşiği (bunun altı = eskalasyon)
            top2_diff_threshold: İlk 2 tahmin arası min fark
            novelty_threshold: Novelty skoru eşiği
            feedback_log_path: Geri bildirim log dosyası
        """
        self.model = model
        self.device = device
        self.label_encoder = label_encoder
        self.confidence_threshold = confidence_threshold
        self.top2_diff_threshold = top2_diff_threshold
        self.novelty_threshold = novelty_threshold

        # Geri bildirim log
        self.feedback_log_path = Path(feedback_log_path)
        self.feedback_log_path.parent.mkdir(parents=True, exist_ok=True)

        # İstatistikler
        self.stats = {
            'total_processed': 0,
            'auto_approved': 0,
            'escalated': 0,
            'corrections': 0
        }

        # Referans embedding'ler (novelty detection için)
        self.reference_embeddings = None

    def set_reference_embeddings(self, embeddings: np.ndarray):
        """
        Novelty detection için referans embedding'leri ayarla

        🧒 Çocuğa Anlatım:
        "Normal" ticket'ların nasıl göründüğünü kaydediyoruz.
        Yeni ticket bunlara benzemiyorsa "garip" diyoruz.
        """
        self.reference_embeddings = embeddings
        self.ref_mean = embeddings.mean(axis=0)
        self.ref_std = embeddings.std(axis=0)
        logger.info(f"📊 Referans embedding'leri ayarlandı: {len(embeddings)} örnek")

    def predict_with_confidence(
        self,
        text_embedding: np.ndarray,
        tabular_features: np.ndarray
    ) -> Dict[str, Any]:
        """
        Güven skoruyla birlikte tahmin yap

        🧒 Çocuğa Anlatım:
        Normal tahmin + "Ne kadar eminim?" bilgisi ekle.
        """
        self.model.eval()

        with torch.no_grad():
            # Tensor'a çevir
            text_t = torch.FloatTensor(text_embedding).unsqueeze(0).to(self.device)
            tabular_t = torch.FloatTensor(tabular_features).unsqueeze(0).to(self.device)

            # Forward pass
            routing_logits, sla_pred, uncertainty = self.model(text_t, tabular_t)

            # Softmax olasılıkları
            probs = F.softmax(routing_logits, dim=1)

            # Top-K tahminler
            top_k = min(5, probs.shape[1])
            top_probs, top_classes = probs.topk(top_k)

            # Confidence = en yüksek olasılık
            confidence = top_probs[0, 0].item()

            # Top-2 farkı
            top2_diff = (top_probs[0, 0] - top_probs[0, 1]).item() if top_k >= 2 else 1.0

        return {
            'predicted_class': top_classes[0, 0].item(),
            'confidence': confidence,
            'top2_diff': top2_diff,
            'sla_prediction': sla_pred[0, 0].item(),
            'uncertainty': uncertainty[0, 0].item(),
            'top_k_predictions': [
                {
                    'class': top_classes[0, i].item(),
                    'class_name': self._get_class_name(top_classes[0, i].item()),
                    'probability': top_probs[0, i].item()
                }
                for i in range(top_k)
            ],
            'embedding': text_embedding  # Novelty için
        }

    def _get_class_name(self, class_idx: int) -> str:
        """Sınıf indeksini isme çevir"""
        try:
            return self.label_encoder.classes_[class_idx]
        except (IndexError, AttributeError):
            return f"Class_{class_idx}"

    def detect_novelty(self, embedding: np.ndarray) -> Tuple[bool, float]:
        """
        Novelty detection - Yeni, görülmemiş konu mu?

        🧒 Çocuğa Anlatım:
        Bu ticket daha önce gördüklerimize benziyor mu?
        Çok farklıysa "yeni bir şey bu!" diyoruz.

        Z-score = (x - ortalama) / standart sapma
        Yüksek z-score = Normal değerlerden çok uzak
        """
        if self.reference_embeddings is None:
            return False, 0.0

        # Z-score hesapla
        z_scores = np.abs((embedding - self.ref_mean) / (self.ref_std + 1e-8))
        novelty_score = z_scores.mean()

        is_novel = novelty_score > self.novelty_threshold

        return is_novel, novelty_score

    def should_escalate(
        self,
        prediction_result: Dict[str, Any]
    ) -> Tuple[bool, str, str]:
        """
        Eskalasyon kararı

        🧒 Çocuğa Anlatım:
        3 durumda operatöre soruyoruz:
        1. Güven çok düşük (%70'in altı)
        2. İlk iki tahmin çok yakın (%15'ten az fark)
        3. Ticket çok garip (novelty yüksek)

        Returns:
            (escalate?, reason_code, reason_description)
        """
        reasons = []

        # Kriter 1: Düşük güven
        if prediction_result['confidence'] < self.confidence_threshold:
            reasons.append((
                "LOW_CONFIDENCE",
                f"Güven skoru düşük: {prediction_result['confidence']:.2%} < {self.confidence_threshold:.2%}"
            ))

        # Kriter 2: Top-2 çok yakın
        if prediction_result['top2_diff'] < self.top2_diff_threshold:
            reasons.append((
                "AMBIGUOUS_PREDICTION",
                f"İlk iki tahmin çok yakın: {prediction_result['top2_diff']:.2%} fark"
            ))

        # Kriter 3: Yüksek uncertainty (modelin kendi belirsizlik tahmini)
        if prediction_result['uncertainty'] > 0.5:
            reasons.append((
                "HIGH_UNCERTAINTY",
                f"Model belirsiz: {prediction_result['uncertainty']:.2%}"
            ))

        # Kriter 4: Novelty
        is_novel, novelty_score = self.detect_novelty(prediction_result.get('embedding', np.zeros(384)))
        if is_novel:
            reasons.append((
                "NOVEL_CONTENT",
                f"Olası yeni konu: novelty score {novelty_score:.2f}"
            ))

        # Karar
        if reasons:
            primary_reason = reasons[0]
            return True, primary_reason[0], primary_reason[1]
        else:
            return False, "AUTO_APPROVED", "Tüm kriterler sağlandı"

    def process_ticket(
        self,
        ticket_id: str,
        text_embedding: np.ndarray,
        tabular_features: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ana ticket işleme fonksiyonu

        🧒 Çocuğa Anlatım:
        1. Ticket geldi
        2. Model tahmin yaptı
        3. Güven kontrolü
        4. Sonuç döndür (otomatik onay veya eskalasyon)
        """
        self.stats['total_processed'] += 1

        # Tahmin yap
        prediction = self.predict_with_confidence(text_embedding, tabular_features)

        # Eskalasyon kararı
        escalate, reason_code, reason_desc = self.should_escalate(prediction)

        # Sonuç
        decision = {
            'ticket_id': ticket_id,
            'timestamp': datetime.now().isoformat(),
            'predicted_department': self._get_class_name(prediction['predicted_class']),
            'predicted_class_id': prediction['predicted_class'],
            'confidence': prediction['confidence'],
            'sla_prediction_hours': prediction['sla_prediction'],
            'top_predictions': prediction['top_k_predictions'][:3],
            'escalated': escalate,
            'reason_code': reason_code,
            'reason_description': reason_desc,
            'status': 'PENDING_REVIEW' if escalate else 'AUTO_APPROVED',
            'metadata': metadata or {}
        }

        # İstatistik güncelle
        if escalate:
            self.stats['escalated'] += 1
        else:
            self.stats['auto_approved'] += 1

        return decision

    def record_feedback(
        self,
        ticket_id: str,
        model_prediction: str,
        human_decision: str,
        actual_outcome: Optional[str] = None,
        feedback_notes: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Operatör geri bildirimini kaydet

        🧒 Çocuğa Anlatım:
        Operatör ne dedi? Model doğru mu tahmin etti?
        Bu bilgiyi saklıyoruz ki model gelişsin.

        Active Learning için çok önemli!
        """
        feedback = {
            'ticket_id': ticket_id,
            'timestamp': datetime.now().isoformat(),
            'model_prediction': model_prediction,
            'human_decision': human_decision,
            'was_corrected': model_prediction != human_decision,
            'actual_outcome': actual_outcome,
            'feedback_notes': feedback_notes
        }

        # Düzeltme varsa istatistik güncelle
        if feedback['was_corrected']:
            self.stats['corrections'] += 1

        # Dosyaya yaz (append mode)
        with open(self.feedback_log_path, 'a') as f:
            f.write(json.dumps(feedback) + '\n')

        logger.info(f"📝 Geri bildirim kaydedildi: {ticket_id} "
                   f"(düzeltme: {feedback['was_corrected']})")

        return feedback

    def get_statistics(self) -> Dict[str, Any]:
        """
        Sistem istatistiklerini döndür

        🧒 Çocuğa Anlatım:
        Bugün kaç ticket işledik?
        Kaçı otomatik onaylandı?
        Kaç tanesini operatöre sorduk?
        Model ne kadar doğru?
        """
        total = self.stats['total_processed']

        if total > 0:
            auto_rate = self.stats['auto_approved'] / total
            escalation_rate = self.stats['escalated'] / total
        else:
            auto_rate = 0
            escalation_rate = 0

        return {
            'total_processed': total,
            'auto_approved': self.stats['auto_approved'],
            'auto_approval_rate': f"{auto_rate:.2%}",
            'escalated': self.stats['escalated'],
            'escalation_rate': f"{escalation_rate:.2%}",
            'corrections': self.stats['corrections'],
            'thresholds': {
                'confidence': self.confidence_threshold,
                'top2_diff': self.top2_diff_threshold,
                'novelty': self.novelty_threshold
            }
        }

    def get_feedback_analysis(self) -> Dict[str, Any]:
        """
        Geri bildirim analizi

        🧒 Çocuğa Anlatım:
        Operatörlerin geri bildirimlerini analiz ediyoruz.
        Hangi departmanlarda çok hata yapıyoruz?
        Ne tür ticket'larda zorlanıyoruz?
        """
        if not self.feedback_log_path.exists():
            return {'error': 'Henüz geri bildirim yok'}

        # Feedback'leri oku
        feedbacks = []
        with open(self.feedback_log_path, 'r') as f:
            for line in f:
                if line.strip():
                    feedbacks.append(json.loads(line))

        if not feedbacks:
            return {'error': 'Henüz geri bildirim yok'}

        df = pd.DataFrame(feedbacks)

        analysis = {
            'total_feedback': len(df),
            'correction_rate': df['was_corrected'].mean(),
            'corrections_by_prediction': df[df['was_corrected']].groupby('model_prediction').size().to_dict() if 'was_corrected' in df.columns else {},
            'most_common_corrections': df[df['was_corrected']][['model_prediction', 'human_decision']].value_counts().head(5).to_dict() if df['was_corrected'].sum() > 0 else {},
            'recent_feedback': feedbacks[-5:]  # Son 5 geri bildirim
        }

        return analysis


class ConfidenceCalibrator:
    """
    Güven Kalibratörü

    🧒 Çocuğa Anlatım:
    Model %90 eminim diyorsa, gerçekten %90 doğru tahmin yapmalı.
    Bu sınıf modelin "güvenini" gerçek doğrulukla uyumlu hale getiriyor.

    Temperature Scaling:
    - T > 1: Model çok kendine güveniyorsa düşür (softmax daha düz)
    - T < 1: Model çok az güveniyorsa artır (softmax daha keskin)
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature
        self.calibration_data = []

    def calibrate_confidence(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Logitleri kalibre et

        logits / temperature -> daha kalibre olasılıklar
        """
        return F.softmax(logits / self.temperature, dim=-1)

    def collect_calibration_data(
        self,
        predictions: np.ndarray,
        confidences: np.ndarray,
        actuals: np.ndarray
    ):
        """
        Kalibrasyon verisi topla
        """
        self.calibration_data.append({
            'predictions': predictions,
            'confidences': confidences,
            'actuals': actuals
        })

    def compute_ece(
        self,
        confidences: np.ndarray,
        predictions: np.ndarray,
        actuals: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Expected Calibration Error (ECE) hesapla

        🧒 Çocuğa Anlatım:
        ECE = Güven ile gerçek doğruluk arasındaki ortalama fark

        Örnek:
        - Bin 1: %80-90 güvenli tahminler, %85 doğru -> Fark %2.5
        - Bin 2: %60-70 güvenli tahminler, %50 doğru -> Fark %15

        Düşük ECE = İyi kalibrasyon
        """
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            # Bu bin'deki örnekler
            mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])

            if mask.sum() > 0:
                # Bin içindeki ortalama güven
                avg_confidence = confidences[mask].mean()

                # Bin içindeki doğruluk oranı
                accuracy = (predictions[mask] == actuals[mask]).mean()

                # Ağırlıklı fark
                ece += (mask.sum() / len(confidences)) * abs(accuracy - avg_confidence)

        return ece

    def find_optimal_temperature(
        self,
        logits: np.ndarray,
        actuals: np.ndarray,
        lr: float = 0.01,
        max_iter: int = 100
    ) -> float:
        """
        Optimal temperature'ı bul

        🧒 Çocuğa Anlatım:
        En iyi kalibrasyon için temperature'ı ayarlıyoruz.
        Deneme yanılma ile en iyi değeri buluyoruz.
        """
        # Basit grid search
        best_temp = 1.0
        best_ece = float('inf')

        for temp in np.arange(0.5, 3.0, 0.1):
            scaled_probs = F.softmax(torch.FloatTensor(logits) / temp, dim=-1).numpy()
            confidences = scaled_probs.max(axis=1)
            predictions = scaled_probs.argmax(axis=1)

            ece = self.compute_ece(confidences, predictions, actuals)

            if ece < best_ece:
                best_ece = ece
                best_temp = temp

        self.temperature = best_temp
        logger.info(f"🎯 Optimal temperature: {best_temp:.2f} (ECE: {best_ece:.4f})")

        return best_temp


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Human-in-the-Loop System Test")
    print("=" * 60)

    # Mock model ve label encoder
    class MockModel(torch.nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.num_classes = num_classes
            self.linear = torch.nn.Linear(384 + 6, num_classes)
            self.sla = torch.nn.Linear(384 + 6, 1)
            self.uncertainty = torch.nn.Linear(384 + 6, 1)

        def forward(self, text, tabular):
            x = torch.cat([text, tabular], dim=1)
            return self.linear(x), torch.abs(self.sla(x)) * 50, torch.sigmoid(self.uncertainty(x))

    class MockLabelEncoder:
        classes_ = [f"Department_{i}" for i in range(10)]

    model = MockModel()
    label_encoder = MockLabelEncoder()
    device = torch.device('cpu')

    # HITL sistemi oluştur
    hitl = HumanInTheLoopSystem(
        model=model,
        device=device,
        label_encoder=label_encoder,
        confidence_threshold=0.7,
        feedback_log_path="logs/test_feedback.jsonl"
    )

    # Test ticket'ları işle
    print("\n📋 Test ticket'ları işleniyor...")
    for i in range(5):
        text_emb = np.random.randn(384).astype(np.float32)
        tabular = np.random.randn(6).astype(np.float32)

        result = hitl.process_ticket(
            ticket_id=f"TEST-{i:03d}",
            text_embedding=text_emb,
            tabular_features=tabular
        )

        print(f"\n   Ticket: {result['ticket_id']}")
        print(f"   Tahmin: {result['predicted_department']} ({result['confidence']:.2%})")
        print(f"   SLA: {result['sla_prediction_hours']:.1f} saat")
        print(f"   Escalated: {result['escalated']} ({result['reason_code']})")

    # İstatistikler
    print("\n📊 İstatistikler:")
    stats = hitl.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value}")

    print("\n✅ HITL testi tamamlandı!")
