"""
=============================================================================
DRİFT DETECTION VE MONİTORİNG SİSTEMİ
=============================================================================
🧒 Çocuğa Anlatım:
Model "öğrendiği" verilerle eğitildi. Ama dünya değişiyor!

Drift = Verinin zaman içinde değişmesi

Örnekler:
- Yeni ürün çıktı -> Yeni şikayet türleri
- Tatil sezonu -> Farklı şikayet yoğunluğu
- Pandemi -> Tamamen farklı konular

Bu sistem 3 tür drift izliyor:
1. Data Drift: Gelen veriler değişti mi?
2. Prediction Drift: Tahminler değişti mi?
3. Performance Drift: Model performansı düştü mü?

Alarm Seviyeli:
🟢 Normal: Her şey yolunda
🟡 Warning: Dikkat, bir şeyler değişiyor
🔴 Critical: ACİL! Model güvenilmez olabilir
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from collections import deque
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DataDriftDetector:
    """
    Veri Drift Dedektörü

    🧒 Çocuğa Anlatım:
    Gelen ticket'lar değişti mi?

    Düşün ki:
    - Normalde %60 IT, %20 HR, %20 Finance şikayeti geliyor
    - Bir gün %90 IT şikayeti geldi -> DRIFT!

    Tespit yöntemleri:
    1. Z-score: Ortalamadan sapma
    2. KL Divergence: Dağılım farkı
    3. PSI (Population Stability Index): Stabilite
    """

    def __init__(
        self,
        reference_embeddings: np.ndarray = None,
        window_size: int = 1000,
        z_threshold: float = 2.0,
        kl_threshold: float = 0.1
    ):
        """
        Args:
            reference_embeddings: Eğitim verisinden embedding'ler
            window_size: İzleme penceresi boyutu
            z_threshold: Z-score alarm eşiği
            kl_threshold: KL divergence alarm eşiği
        """
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.kl_threshold = kl_threshold

        # Referans istatistikler
        if reference_embeddings is not None:
            self.set_reference(reference_embeddings)
        else:
            self.ref_mean = None
            self.ref_std = None

        # Son gelen embedding'ler (sliding window)
        self.recent_embeddings = deque(maxlen=window_size)

        # Alarm geçmişi
        self.alerts = []

    def set_reference(self, embeddings: np.ndarray):
        """
        Referans dağılımı ayarla

        🧒 Çocuğa Anlatım:
        "Normal" nasıl görünür? Bunu kaydediyoruz.
        Sonra yeni veriler gelince karşılaştıracağız.
        """
        self.ref_mean = embeddings.mean(axis=0)
        self.ref_std = embeddings.std(axis=0) + 1e-8  # Sıfıra bölme önleme
        self.ref_distribution = embeddings

        logger.info(f"📊 Referans ayarlandı: {len(embeddings)} örnek, {embeddings.shape[1]} boyut")

    def add_sample(self, embedding: np.ndarray):
        """Yeni örnek ekle"""
        self.recent_embeddings.append(embedding)

    def detect_drift(self, new_embeddings: np.ndarray = None) -> Dict[str, Any]:
        """
        Drift tespit et

        🧒 Çocuğa Anlatım:
        1. Yeni verilerle eski veriler arasındaki farkı hesapla
        2. Fark çok büyükse -> DRIFT!

        Returns:
            {
                'drift_detected': True/False,
                'z_score': ortalama z-score,
                'dimensions_affected': hangi boyutlar etkilendi?,
                'severity': 'normal', 'warning', 'critical'
            }
        """
        if self.ref_mean is None:
            return {'error': 'Referans ayarlanmadı'}

        # Analiz edilecek veriler
        if new_embeddings is not None:
            data = new_embeddings
        elif len(self.recent_embeddings) > 0:
            data = np.array(list(self.recent_embeddings))
        else:
            return {'error': 'Analiz edilecek veri yok'}

        # Yeni verinin ortalaması
        new_mean = data.mean(axis=0)

        # Z-score hesapla (her boyut için)
        z_scores = np.abs((new_mean - self.ref_mean) / self.ref_std)

        # Metrikler
        mean_z = z_scores.mean()
        max_z = z_scores.max()
        affected_dims = np.sum(z_scores > self.z_threshold)

        # Severity belirleme
        if mean_z < self.z_threshold * 0.5:
            severity = 'normal'
            drift_detected = False
        elif mean_z < self.z_threshold:
            severity = 'warning'
            drift_detected = False
        else:
            severity = 'critical'
            drift_detected = True

        result = {
            'drift_detected': drift_detected,
            'mean_z_score': float(mean_z),
            'max_z_score': float(max_z),
            'affected_dimensions': int(affected_dims),
            'total_dimensions': len(z_scores),
            'severity': severity,
            'threshold': self.z_threshold,
            'timestamp': datetime.now().isoformat()
        }

        # Alarm kaydı
        if drift_detected:
            self.alerts.append(result)
            logger.warning(f"⚠️ DATA DRIFT DETECTED! Z-score: {mean_z:.2f}")

        return result


class PredictionDriftDetector:
    """
    Tahmin Drift Dedektörü

    🧒 Çocuğa Anlatım:
    Model tahminleri değişti mi?

    Örnek:
    - Normalde %30 ticket IT'ye gider
    - Bu hafta %60 IT'ye gitti -> Prediction Drift!

    Neden önemli?
    - Veri değişmemiş olabilir ama model farklı tahminler yapıyor olabilir
    - Ya da veri değişti ve model buna tepki veriyor
    """

    def __init__(
        self,
        num_classes: int,
        window_size: int = 1000,
        kl_threshold: float = 0.1,
        chi_square_alpha: float = 0.05
    ):
        """
        Args:
            num_classes: Sınıf sayısı
            window_size: İzleme penceresi
            kl_threshold: KL divergence eşiği
            chi_square_alpha: Chi-square test anlamlılık düzeyi
        """
        self.num_classes = num_classes
        self.window_size = window_size
        self.kl_threshold = kl_threshold
        self.chi_square_alpha = chi_square_alpha

        # Referans dağılım
        self.ref_distribution = None

        # Son tahminler
        self.recent_predictions = deque(maxlen=window_size)

        # Alarm geçmişi
        self.alerts = []

    def set_reference(self, predictions: np.ndarray):
        """
        Referans tahmin dağılımını ayarla
        """
        # Normalize edilmiş histogram
        counts = np.bincount(predictions, minlength=self.num_classes)
        self.ref_distribution = counts / counts.sum()

        logger.info(f"📊 Referans tahmin dağılımı ayarlandı: {len(predictions)} tahmin")

    def add_prediction(self, prediction: int):
        """Yeni tahmin ekle"""
        self.recent_predictions.append(prediction)

    def compute_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """
        KL Divergence hesapla

        🧒 Çocuğa Anlatım:
        İki dağılım ne kadar farklı?
        KL = 0 -> Aynı dağılım
        KL yüksek -> Çok farklı dağılımlar

        Formül: KL(P||Q) = Σ P(x) * log(P(x)/Q(x))
        """
        # Sıfır olasılıkları küçük bir değerle değiştir
        eps = 1e-10
        p = np.clip(p, eps, 1)
        q = np.clip(q, eps, 1)

        # Normalize et
        p = p / p.sum()
        q = q / q.sum()

        return float(np.sum(p * np.log(p / q)))

    def detect_drift(self, new_predictions: np.ndarray = None) -> Dict[str, Any]:
        """
        Prediction drift tespit et
        """
        if self.ref_distribution is None:
            return {'error': 'Referans ayarlanmadı'}

        # Analiz edilecek veriler
        if new_predictions is not None:
            data = new_predictions
        elif len(self.recent_predictions) > 0:
            data = np.array(list(self.recent_predictions))
        else:
            return {'error': 'Analiz edilecek veri yok'}

        # Yeni dağılım
        counts = np.bincount(data, minlength=self.num_classes)
        new_distribution = counts / counts.sum()

        # KL Divergence
        kl_div = self.compute_kl_divergence(new_distribution, self.ref_distribution)

        # En çok değişen sınıflar
        diff = new_distribution - self.ref_distribution
        top_increases = np.argsort(diff)[-3:][::-1]
        top_decreases = np.argsort(diff)[:3]

        # Severity
        if kl_div < self.kl_threshold * 0.5:
            severity = 'normal'
            drift_detected = False
        elif kl_div < self.kl_threshold:
            severity = 'warning'
            drift_detected = False
        else:
            severity = 'critical'
            drift_detected = True

        result = {
            'drift_detected': drift_detected,
            'kl_divergence': kl_div,
            'severity': severity,
            'threshold': self.kl_threshold,
            'top_increases': [
                {'class': int(c), 'change': float(diff[c])}
                for c in top_increases
            ],
            'top_decreases': [
                {'class': int(c), 'change': float(diff[c])}
                for c in top_decreases
            ],
            'timestamp': datetime.now().isoformat()
        }

        if drift_detected:
            self.alerts.append(result)
            logger.warning(f"⚠️ PREDICTION DRIFT DETECTED! KL: {kl_div:.4f}")

        return result


class PerformanceDriftDetector:
    """
    Performans Drift Dedektörü

    🧒 Çocuğa Anlatım:
    Model doğruluk oranı düştü mü?

    Bu en kritik drift türü! Çünkü:
    - Data drift olabilir ama model hala iyi çalışıyor olabilir
    - Veya veri aynı ama model bozulmuş olabilir

    Performance drift = "Model artık güvenilmez!"
    """

    def __init__(
        self,
        window_size: int = 500,
        min_accuracy: float = 0.70,
        min_f1: float = 0.60,
        max_mae: float = 24.0
    ):
        """
        Args:
            window_size: İzleme penceresi
            min_accuracy: Minimum kabul edilebilir accuracy
            min_f1: Minimum kabul edilebilir F1
            max_mae: Maximum kabul edilebilir MAE (SLA için)
        """
        self.window_size = window_size
        self.min_accuracy = min_accuracy
        self.min_f1 = min_f1
        self.max_mae = max_mae

        # Metrik geçmişi
        self.accuracy_history = deque(maxlen=window_size)
        self.mae_history = deque(maxlen=window_size)

        # Baseline metrikler
        self.baseline_accuracy = None
        self.baseline_mae = None

        # Alerts
        self.alerts = []

    def set_baseline(self, accuracy: float, mae: float):
        """
        Baseline performans ayarla
        """
        self.baseline_accuracy = accuracy
        self.baseline_mae = mae
        logger.info(f"📊 Baseline ayarlandı: Acc={accuracy:.4f}, MAE={mae:.2f}h")

    def add_result(self, correct: bool, sla_error: float):
        """
        Yeni sonuç ekle
        """
        self.accuracy_history.append(1 if correct else 0)
        self.mae_history.append(abs(sla_error))

    def detect_drift(self) -> Dict[str, Any]:
        """
        Performans drift tespit et
        """
        if len(self.accuracy_history) < 50:  # Minimum örnek
            return {'error': 'Yeterli veri yok', 'samples': len(self.accuracy_history)}

        # Mevcut metrikler
        current_accuracy = np.mean(list(self.accuracy_history))
        current_mae = np.mean(list(self.mae_history))

        # Drift kontrolleri
        acc_below_min = current_accuracy < self.min_accuracy
        mae_above_max = current_mae > self.max_mae

        # Baseline'dan düşüş
        acc_drop = 0
        mae_increase = 0
        if self.baseline_accuracy:
            acc_drop = (self.baseline_accuracy - current_accuracy) / self.baseline_accuracy
        if self.baseline_mae:
            mae_increase = (current_mae - self.baseline_mae) / self.baseline_mae

        # Severity belirleme
        critical_conditions = [
            acc_below_min,
            mae_above_max,
            acc_drop > 0.1,  # %10'dan fazla düşüş
            mae_increase > 0.5  # %50'den fazla artış
        ]

        warning_conditions = [
            current_accuracy < self.min_accuracy * 1.1,
            current_mae > self.max_mae * 0.8,
            acc_drop > 0.05,
            mae_increase > 0.2
        ]

        if any(critical_conditions):
            severity = 'critical'
            drift_detected = True
        elif any(warning_conditions):
            severity = 'warning'
            drift_detected = False
        else:
            severity = 'normal'
            drift_detected = False

        result = {
            'drift_detected': drift_detected,
            'severity': severity,
            'current_accuracy': float(current_accuracy),
            'current_mae': float(current_mae),
            'accuracy_drop_percent': float(acc_drop * 100),
            'mae_increase_percent': float(mae_increase * 100),
            'thresholds': {
                'min_accuracy': self.min_accuracy,
                'max_mae': self.max_mae
            },
            'samples_analyzed': len(self.accuracy_history),
            'timestamp': datetime.now().isoformat()
        }

        if drift_detected:
            self.alerts.append(result)
            logger.error(f"🔴 PERFORMANCE DRIFT DETECTED! Acc={current_accuracy:.4f}")

        return result


class ModelMonitor:
    """
    🎯 Ana Model İzleme Sistemi

    🧒 Çocuğa Anlatım:
    Bu sınıf tüm drift dedektörlerini bir araya getiriyor.
    Tek bir yerden her şeyi izleyebilirsin.

    Günlük rapor üretir, alarm verir, trendi takip eder.
    """

    def __init__(
        self,
        num_classes: int,
        reference_embeddings: np.ndarray = None,
        reference_predictions: np.ndarray = None,
        baseline_accuracy: float = None,
        baseline_mae: float = None,
        log_dir: str = "logs/monitoring"
    ):
        """
        Args:
            num_classes: Sınıf sayısı
            reference_embeddings: Referans embedding'ler
            reference_predictions: Referans tahminler
            baseline_accuracy: Baseline doğruluk
            baseline_mae: Baseline MAE
            log_dir: Log dizini
        """
        self.num_classes = num_classes
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Dedektörler
        self.data_drift_detector = DataDriftDetector(reference_embeddings)
        self.prediction_drift_detector = PredictionDriftDetector(num_classes)
        self.performance_drift_detector = PerformanceDriftDetector()

        # Referansları ayarla
        if reference_embeddings is not None:
            self.data_drift_detector.set_reference(reference_embeddings)
        if reference_predictions is not None:
            self.prediction_drift_detector.set_reference(reference_predictions)
        if baseline_accuracy and baseline_mae:
            self.performance_drift_detector.set_baseline(baseline_accuracy, baseline_mae)

        # Rapor geçmişi
        self.report_history = []

    def record_prediction(
        self,
        embedding: np.ndarray,
        prediction: int,
        actual: Optional[int] = None,
        sla_pred: Optional[float] = None,
        sla_actual: Optional[float] = None
    ):
        """
        Yeni tahmin kaydet

        🧒 Çocuğa Anlatım:
        Her tahmin olduğunda bunu kaydediyoruz.
        Böylece zaman içinde değişimleri görebiliyoruz.
        """
        # Data drift için
        self.data_drift_detector.add_sample(embedding)

        # Prediction drift için
        self.prediction_drift_detector.add_prediction(prediction)

        # Performance drift için (eğer ground truth varsa)
        if actual is not None:
            correct = prediction == actual
            sla_error = (sla_pred - sla_actual) if sla_pred and sla_actual else 0
            self.performance_drift_detector.add_result(correct, sla_error)

    def generate_report(self) -> Dict[str, Any]:
        """
        Kapsamlı izleme raporu oluştur

        🧒 Çocuğa Anlatım:
        Tüm sistemin sağlık raporu.
        Doktor kontrol raporuna benzer:
        - Kan basıncı (Data Drift)
        - Nabız (Prediction Drift)
        - Genel sağlık (Performance)
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'data_drift': self.data_drift_detector.detect_drift(),
            'prediction_drift': self.prediction_drift_detector.detect_drift(),
            'performance_drift': self.performance_drift_detector.detect_drift()
        }

        # Genel sağlık durumu
        severities = [
            report['data_drift'].get('severity', 'normal'),
            report['prediction_drift'].get('severity', 'normal'),
            report['performance_drift'].get('severity', 'normal')
        ]

        if 'critical' in severities:
            report['overall_health'] = 'CRITICAL'
            report['action_required'] = True
        elif 'warning' in severities:
            report['overall_health'] = 'WARNING'
            report['action_required'] = False
        else:
            report['overall_health'] = 'HEALTHY'
            report['action_required'] = False

        # Öneriler
        report['recommendations'] = self._generate_recommendations(report)

        # Kaydet
        self.report_history.append(report)
        self._save_report(report)

        return report

    def _generate_recommendations(self, report: Dict[str, Any]) -> List[str]:
        """
        Öneriler oluştur

        🧒 Çocuğa Anlatım:
        Problem varsa ne yapmalı? Sistem öneri veriyor.
        """
        recommendations = []

        # Data drift için
        if report['data_drift'].get('drift_detected'):
            recommendations.append(
                "📊 Data drift tespit edildi. "
                "Yeni veri örneklerini inceleyip modeli güncellemeyi düşünün."
            )

        # Prediction drift için
        if report['prediction_drift'].get('drift_detected'):
            recommendations.append(
                "🎯 Tahmin dağılımı değişti. "
                "Sınıf dengesizliği veya yeni kullanım paterni olabilir."
            )

        # Performance drift için
        if report['performance_drift'].get('drift_detected'):
            recommendations.append(
                "🔴 Performans düştü! "
                "Acil model yeniden eğitimi veya inceleme gerekli."
            )

        if not recommendations:
            recommendations.append("✅ Sistem sağlıklı. Düzenli izlemeye devam edin.")

        return recommendations

    def _save_report(self, report: Dict[str, Any]):
        """
        Raporu dosyaya kaydet
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.log_dir / f"report_{timestamp}.json"

        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)

    def get_alert_summary(self) -> Dict[str, Any]:
        """
        Tüm alarmların özeti
        """
        return {
            'data_drift_alerts': len(self.data_drift_detector.alerts),
            'prediction_drift_alerts': len(self.prediction_drift_detector.alerts),
            'performance_drift_alerts': len(self.performance_drift_detector.alerts),
            'recent_data_alerts': self.data_drift_detector.alerts[-5:],
            'recent_prediction_alerts': self.prediction_drift_detector.alerts[-5:],
            'recent_performance_alerts': self.performance_drift_detector.alerts[-5:]
        }


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Drift Detection Test")
    print("=" * 60)

    # Sentetik veri oluştur
    np.random.seed(42)
    n_samples = 1000
    embedding_dim = 50
    num_classes = 10

    # Referans veri (normal dağılım)
    ref_embeddings = np.random.randn(n_samples, embedding_dim).astype(np.float32)
    ref_predictions = np.random.randint(0, num_classes, n_samples)

    # Monitor oluştur
    monitor = ModelMonitor(
        num_classes=num_classes,
        reference_embeddings=ref_embeddings,
        reference_predictions=ref_predictions,
        baseline_accuracy=0.8,
        baseline_mae=12.0,
        log_dir="logs/test_monitoring"
    )

    print("\n📊 Normal veri ile test...")
    # Normal veri (drift yok)
    normal_embeddings = np.random.randn(200, embedding_dim).astype(np.float32)
    normal_predictions = np.random.randint(0, num_classes, 200)

    for i in range(200):
        monitor.record_prediction(
            embedding=normal_embeddings[i],
            prediction=normal_predictions[i],
            actual=normal_predictions[i] if np.random.random() > 0.2 else (normal_predictions[i] + 1) % num_classes,
            sla_pred=np.random.exponential(12),
            sla_actual=np.random.exponential(12)
        )

    report1 = monitor.generate_report()
    print(f"   Overall Health: {report1['overall_health']}")
    print(f"   Data Drift: {report1['data_drift'].get('severity', 'N/A')}")
    print(f"   Prediction Drift: {report1['prediction_drift'].get('severity', 'N/A')}")

    print("\n📊 Drift ile test...")
    # Drift simülasyonu
    drifted_embeddings = np.random.randn(200, embedding_dim).astype(np.float32) + 3.0  # Shifted!
    drifted_predictions = np.random.choice([0, 1, 2], 200, p=[0.7, 0.2, 0.1])  # Skewed!

    for i in range(200):
        monitor.record_prediction(
            embedding=drifted_embeddings[i],
            prediction=drifted_predictions[i],
            actual=np.random.randint(0, num_classes),  # Random = poor performance
            sla_pred=np.random.exponential(30),  # Higher predictions
            sla_actual=np.random.exponential(12)
        )

    report2 = monitor.generate_report()
    print(f"   Overall Health: {report2['overall_health']}")
    print(f"   Data Drift: {report2['data_drift'].get('severity', 'N/A')}")
    print(f"   Prediction Drift: {report2['prediction_drift'].get('severity', 'N/A')}")

    print("\n📋 Öneriler:")
    for rec in report2['recommendations']:
        print(f"   {rec}")

    print("\n✅ Drift detection testi tamamlandı!")
