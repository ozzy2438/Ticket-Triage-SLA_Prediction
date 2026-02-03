"""
=============================================================================
LOSS FONKSİYONLARI
=============================================================================
🧒 Çocuğa Anlatım:
Loss = Hata puanı. Model ne kadar yanlış tahmin yaparsa, loss o kadar yüksek.

Düşün ki bir oyun oynuyorsun:
- Doğru cevap = 0 puan (ceza yok)
- Yanlış cevap = Ceza puanı

Model eğitimi = Bu ceza puanını minimize etmek için öğrenmek

İki görevimiz var:
1. Classification (Sınıflandırma): CrossEntropy Loss
   - "IT" demesi gereken yerde "HR" derse ceza!

2. Regression (Regresyon): Huber/MSE Loss
   - 24 saat demesi gereken yerde 100 saat derse ceza!

3. Uncertainty (Belirsizlik): Calibration Loss
   - "Eminim" dediği yerde yanlış yaparsa ekstra ceza!
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss for Classification

    🧒 Çocuğa Anlatım:
    Normal CrossEntropy'de her hata eşit ceza alır.
    Focal Loss'ta:
    - Kolay örnekler (zaten doğru tahmin) = Az ceza
    - Zor örnekler (yanlış tahmin) = Çok ceza

    Bu sayede model zor örneklere odaklanır!

    Formül: FL(p) = -(1-p)^γ * log(p)
    γ = 0 ise normal CrossEntropy
    γ > 0 ise kolay örneklere daha az önem
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        """
        Args:
            gamma: Focusing parameter (0-5 arası, genellikle 2)
            alpha: Sınıf ağırlıkları (dengesiz veri için)
            reduction: 'mean', 'sum' veya 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            inputs: (batch_size, num_classes) - Logits
            targets: (batch_size,) - Hedef sınıflar
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # Doğru sınıf olasılığı

        # Focal weight
        focal_weight = (1 - pt) ** self.gamma

        # Alpha weighting (sınıf ağırlıkları)
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class HuberLoss(nn.Module):
    """
    Huber Loss for Regression

    🧒 Çocuğa Anlatım:
    Normal MSE (Mean Squared Error) büyük hatalara çok ceza verir.
    Huber Loss daha "anlayışlı":
    - Küçük hatalar: MSE gibi davran (kare al)
    - Büyük hatalar: MAE gibi davran (mutlak değer al)

    Neden?
    - Outlier'lar (aykırı değerler) modeli bozmasın
    - Çok uzun süren ticket'lar normal öğrenmeyi engellemesin

    Formül:
    L(δ) = 0.5 * δ²           eğer |δ| ≤ d
    L(δ) = d * (|δ| - 0.5*d)  eğer |δ| > d

    d = delta (eşik değer)
    """

    def __init__(self, delta: float = 10.0):
        """
        Args:
            delta: Eşik değer. Hata bundan küçükse MSE, büyükse MAE.
        """
        super().__init__()
        self.delta = delta
        self.huber = nn.HuberLoss(delta=delta, reduction='mean')

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        return self.huber(predictions.squeeze(), targets)


class SLABreachAwareLoss(nn.Module):
    """
    SLA İhlal Farkındalıklı Loss

    🧒 Çocuğa Anlatım:
    Normal regresyon loss'u her hataya eşit davranır.
    Ama SLA'da bazı hatalar daha kötü:

    Gerçek: 24 saat (ihlal yok)
    Tahmin: 60 saat (ihlal var gibi göstermiş) -> Yanlış alarm, kötü ama tolere edilebilir

    Gerçek: 60 saat (ihlal var!)
    Tahmin: 24 saat (ihlal yok gibi göstermiş) -> KRİTİK! İhlal kaçırıldı!

    Bu loss fonksiyonu ihlal kaçırma durumuna EKSTRA CEZA veriyor.
    """

    def __init__(
        self,
        sla_threshold: float = 48.0,
        breach_miss_weight: float = 2.0,
        delta: float = 10.0
    ):
        """
        Args:
            sla_threshold: SLA eşiği (saat)
            breach_miss_weight: İhlal kaçırma ceza çarpanı
            delta: Huber loss delta
        """
        super().__init__()
        self.sla_threshold = sla_threshold
        self.breach_miss_weight = breach_miss_weight
        self.huber = HuberLoss(delta=delta)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            predictions: (batch_size,) - SLA tahminleri
            targets: (batch_size,) - Gerçek SLA süreleri
        """
        predictions = predictions.squeeze()

        # Temel Huber loss
        base_loss = self.huber(predictions, targets)

        # İhlal kaçırma durumlarını bul
        # Gerçekte ihlal VAR ama model yok demiş
        actual_breach = targets > self.sla_threshold
        predicted_no_breach = predictions <= self.sla_threshold
        breach_missed = actual_breach & predicted_no_breach

        # Kaçırılan ihlaller için ekstra ceza
        if breach_missed.any():
            missed_errors = (targets[breach_missed] - predictions[breach_missed]).abs()
            breach_penalty = missed_errors.mean() * self.breach_miss_weight
            return base_loss + breach_penalty

        return base_loss


class CalibrationLoss(nn.Module):
    """
    Kalibrasyon Loss

    🧒 Çocuğa Anlatım:
    Model "Çok eminim!" diyorsa gerçekten doğru tahmin yapmalı.
    Model "Emin değilim" diyorsa yanlış yapabilir, sorun değil.

    Problem:
    - Model %90 eminim diyor ama %50 doğru -> KÖTÜ (overconfident)
    - Model %50 eminim diyor ve %50 doğru -> İYİ (calibrated)

    Bu loss, güven skorunun gerçek doğrulukla uyumlu olmasını sağlıyor.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        confidences: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            confidences: (batch_size,) - Model güven skorları
            predictions: (batch_size,) - Tahmin edilen sınıflar
            targets: (batch_size,) - Gerçek sınıflar
        """
        # Doğru/yanlış tahmin (binary)
        correct = (predictions == targets).float()

        # Güven ile doğruluk arasındaki fark
        # İdeal: confidence ≈ correct (ortalamada)
        calibration_error = F.binary_cross_entropy(
            confidences.squeeze(),
            correct,
            reduction='mean'
        )

        return calibration_error


class MultiTaskLoss(nn.Module):
    """
    🎯 Ana Multi-Task Loss Fonksiyonu

    🧒 Çocuğa Anlatım:
    İki görevimiz var, her birinin kendi loss'u var.
    Bunları nasıl birleştireceğiz?

    Total Loss = α * Classification Loss + β * Regression Loss + γ * Calibration Loss

    α, β, γ = Ağırlıklar (hangi görev daha önemli?)

    Örnek:
    - α = 1.0 (routing önemli)
    - β = 0.5 (SLA biraz daha az önemli)
    - γ = 0.1 (kalibrasyon regularization için)
    """

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.1,
        sla_threshold: float = 48.0,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0
    ):
        """
        Args:
            num_classes: Sınıf sayısı
            class_weights: Sınıf ağırlıkları (dengesiz veri için)
            alpha: Classification loss ağırlığı
            beta: Regression loss ağırlığı
            gamma: Calibration loss ağırlığı
            sla_threshold: SLA eşiği (saat)
            use_focal_loss: Focal loss kullan mı?
            focal_gamma: Focal loss gamma parametresi
        """
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # Classification Loss
        if use_focal_loss:
            self.classification_loss = FocalLoss(
                gamma=focal_gamma,
                alpha=class_weights
            )
        else:
            self.classification_loss = nn.CrossEntropyLoss(
                weight=class_weights
            )

        # Regression Loss (SLA-aware)
        self.regression_loss = SLABreachAwareLoss(
            sla_threshold=sla_threshold,
            breach_miss_weight=2.0
        )

        # Calibration Loss
        self.calibration_loss = CalibrationLoss()

    def forward(
        self,
        routing_logits: torch.Tensor,
        sla_predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        routing_targets: torch.Tensor,
        sla_targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass

        🧒 Çocuğa Anlatım:
        Her loss'u ayrı ayrı hesapla, sonra topla.
        Her birini ayrı döndür ki monitoring yapabilelim.

        Args:
            routing_logits: (batch, num_classes) - Sınıflandırma çıktısı
            sla_predictions: (batch, 1) - SLA tahmini
            uncertainty: (batch, 1) - Belirsizlik skoru
            routing_targets: (batch,) - Gerçek departman
            sla_targets: (batch,) - Gerçek SLA süresi

        Returns:
            Dict with 'total', 'classification', 'regression', 'calibration' losses
        """
        # 1. Classification Loss
        loss_cls = self.classification_loss(routing_logits, routing_targets)

        # 2. Regression Loss
        loss_reg = self.regression_loss(sla_predictions, sla_targets)

        # 3. Calibration Loss
        predicted_classes = routing_logits.argmax(dim=1)
        confidence = F.softmax(routing_logits, dim=1).max(dim=1).values
        loss_cal = self.calibration_loss(
            confidence,
            predicted_classes,
            routing_targets
        )

        # Total Loss
        total_loss = (
            self.alpha * loss_cls +
            self.beta * loss_reg +
            self.gamma * loss_cal
        )

        return {
            'total': total_loss,
            'classification': loss_cls,
            'regression': loss_reg,
            'calibration': loss_cal
        }


class UncertaintyWeightedLoss(nn.Module):
    """
    Belirsizlik Ağırlıklı Multi-Task Loss (İleri Düzey)

    🧒 Çocuğa Anlatım:
    Önceki loss'ta α, β'yı biz seçiyorduk.
    Bu loss, ağırlıkları OTOMATİK öğreniyor!

    Nasıl?
    - Her görev için bir "belirsizlik" parametresi var
    - Zor görev = Yüksek belirsizlik = Düşük ağırlık
    - Model kendisi dengeyi buluyor

    Formül: L = (1/2σ₁²) * L₁ + (1/2σ₂²) * L₂ + log(σ₁) + log(σ₂)

    σ = Öğrenilen belirsizlik parametresi
    """

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        sla_threshold: float = 48.0
    ):
        super().__init__()

        # Öğrenilebilir log-variance parametreleri
        # Log kullanıyoruz çünkü variance her zaman pozitif olmalı
        self.log_var_cls = nn.Parameter(torch.zeros(1))  # Classification
        self.log_var_reg = nn.Parameter(torch.zeros(1))  # Regression

        # Loss fonksiyonları
        self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.regression_loss = SLABreachAwareLoss(sla_threshold=sla_threshold)

    def forward(
        self,
        routing_logits: torch.Tensor,
        sla_predictions: torch.Tensor,
        uncertainty: torch.Tensor,
        routing_targets: torch.Tensor,
        sla_targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Uncertainty-weighted forward pass
        """
        # Base losses
        loss_cls = self.classification_loss(routing_logits, routing_targets)
        loss_reg = self.regression_loss(sla_predictions, sla_targets)

        # Precision (inverse variance)
        precision_cls = torch.exp(-self.log_var_cls)
        precision_reg = torch.exp(-self.log_var_reg)

        # Weighted losses with regularization
        weighted_cls = precision_cls * loss_cls + self.log_var_cls
        weighted_reg = precision_reg * loss_reg + self.log_var_reg

        total_loss = weighted_cls + weighted_reg

        return {
            'total': total_loss,
            'classification': loss_cls,
            'regression': loss_reg,
            'log_var_cls': self.log_var_cls.item(),
            'log_var_reg': self.log_var_reg.item(),
            'effective_weight_cls': precision_cls.item(),
            'effective_weight_reg': precision_reg.item()
        }


# =============================================================================
# YARDIMCI FONKSİYONLAR
# =============================================================================
def compute_class_weights(
    targets: np.ndarray,
    method: str = 'balanced'
) -> torch.Tensor:
    """
    Sınıf ağırlıklarını hesapla

    🧒 Çocuğa Anlatım:
    Bazı sınıflar çok az örneğe sahip.
    Eşit ağırlık versek model onları unutur.

    Çözüm: Az görülen sınıflara daha fazla ağırlık ver.
    1000 IT ticket = ağırlık 1
    10 Legal ticket = ağırlık 100

    Args:
        targets: Hedef sınıflar
        method: 'balanced', 'sqrt' veya 'log'
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(targets)

    if method == 'balanced':
        weights = compute_class_weight('balanced', classes=classes, y=targets)
    elif method == 'sqrt':
        counts = np.bincount(targets)
        weights = 1.0 / np.sqrt(counts + 1)
    elif method == 'log':
        counts = np.bincount(targets)
        weights = 1.0 / np.log1p(counts)
    else:
        weights = np.ones(len(classes))

    return torch.FloatTensor(weights)


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Loss Functions Test")
    print("=" * 60)

    batch_size = 16
    num_classes = 10

    # Dummy veriler
    routing_logits = torch.randn(batch_size, num_classes)
    sla_predictions = torch.abs(torch.randn(batch_size, 1)) * 50
    uncertainty = torch.sigmoid(torch.randn(batch_size, 1))
    routing_targets = torch.randint(0, num_classes, (batch_size,))
    sla_targets = torch.abs(torch.randn(batch_size)) * 50

    # MultiTaskLoss test
    print("\n📊 MultiTaskLoss testi...")
    criterion = MultiTaskLoss(
        num_classes=num_classes,
        alpha=1.0,
        beta=0.5,
        gamma=0.1
    )

    losses = criterion(
        routing_logits, sla_predictions, uncertainty,
        routing_targets, sla_targets
    )

    print(f"   Total Loss: {losses['total']:.4f}")
    print(f"   Classification: {losses['classification']:.4f}")
    print(f"   Regression: {losses['regression']:.4f}")
    print(f"   Calibration: {losses['calibration']:.4f}")

    # Focal Loss test
    print("\n📊 FocalLoss testi...")
    focal = FocalLoss(gamma=2.0)
    focal_loss = focal(routing_logits, routing_targets)
    print(f"   Focal Loss: {focal_loss:.4f}")

    # SLA Breach Aware Loss test
    print("\n📊 SLABreachAwareLoss testi...")
    sla_loss = SLABreachAwareLoss(sla_threshold=48.0)
    breach_loss = sla_loss(sla_predictions, sla_targets)
    print(f"   SLA Breach Aware Loss: {breach_loss:.4f}")

    # Uncertainty Weighted Loss test
    print("\n📊 UncertaintyWeightedLoss testi...")
    uw_loss = UncertaintyWeightedLoss(num_classes=num_classes)
    uw_result = uw_loss(
        routing_logits, sla_predictions, uncertainty,
        routing_targets, sla_targets
    )
    print(f"   Total Loss: {uw_result['total']:.4f}")
    print(f"   Effective Cls Weight: {uw_result['effective_weight_cls']:.4f}")
    print(f"   Effective Reg Weight: {uw_result['effective_weight_reg']:.4f}")

    print("\n✅ Loss fonksiyonları testi tamamlandı!")
