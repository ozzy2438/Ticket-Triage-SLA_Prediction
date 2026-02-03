"""
=============================================================================
MULTI-TASK TICKET TRIAGE MODELİ
=============================================================================
🧒 Çocuğa Anlatım:
Bu model iki işi aynı anda yapıyor:
1. Routing (Sınıflandırma): "Bu ticket hangi departmana gitmeli?"
2. SLA Tahmini (Regresyon): "Kaç saatte çözülür?"

Neden tek model iki iş yapsın?
- İki görev birbiriyle ilişkili (zor ticket = uzun çözüm süresi)
- Ortak özellikler paylaşılıyor (verimli öğrenme)
- Daha az parametre, daha hızlı çalışma

Model Mimarisi:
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
│  (MLP layers)     │                         │  (MLP layers)     │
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
        │                      │                      │
        ▼                      ▼                      ▼
   Department              SLA Hours              Confidence
   Prediction              Prediction                Score
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import math


class TextEncoder(nn.Module):
    """
    Metin Encoder

    🧒 Çocuğa Anlatım:
    Metin embedding'lerini (vektörleri) daha küçük, daha anlamlı
    vektörlere dönüştürüyor.

    384 boyutlu girdi -> 128 boyutlu çıktı
    (Sadece önemli bilgiyi tutuyor)
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dims: list = [256, 128],
        dropout_rate: float = 0.3
    ):
        """
        Args:
            input_dim: Girdi boyutu (embedding boyutu)
            hidden_dims: Gizli katman boyutları
            dropout_rate: Dropout oranı (overfitting önleme)
        """
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),  # Normalleştirme
                nn.ReLU(),                 # Aktivasyon
                nn.Dropout(dropout_rate)   # Regularization
            ])
            prev_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: (batch_size, input_dim)
        Returns:
            (batch_size, output_dim)
        """
        return self.encoder(x)


class TabularEncoder(nn.Module):
    """
    Tabular Encoder

    🧒 Çocuğa Anlatım:
    Sayısal özellikler (saat, gün, ay...) için encoder.
    Az boyutlu ama önemli bilgiler içeriyor.

    6 özellik -> 32 boyutlu vektör
    """

    def __init__(
        self,
        input_dim: int = 6,
        hidden_dims: list = [64, 32],
        dropout_rate: float = 0.2
    ):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class SharedBackbone(nn.Module):
    """
    Ortak Omurga (Shared Backbone)

    🧒 Çocuğa Anlatım:
    Text ve Tabular encoder'lardan gelen bilgileri birleştiriyor.
    Bu katman HER İKİ görev için de ortak kullanılıyor.

    Neden ortak?
    - İki görev birbiriyle ilişkili
    - Ortak özellikler öğreniyor
    - "Multi-task learning" sayesinde daha iyi genelleme
    """

    def __init__(
        self,
        text_output_dim: int = 128,
        tabular_output_dim: int = 32,
        hidden_dims: list = [256, 128],
        dropout_rate: float = 0.3
    ):
        super().__init__()

        # Fusion layer: Text + Tabular birleşiyor
        fusion_dim = text_output_dim + tabular_output_dim

        layers = []
        prev_dim = fusion_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, text_features: torch.Tensor,
                tabular_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            text_features: Text encoder çıktısı
            tabular_features: Tabular encoder çıktısı
        Returns:
            Birleştirilmiş özellikler
        """
        # Concatenate (birleştir)
        fused = torch.cat([text_features, tabular_features], dim=1)
        return self.backbone(fused)


class ClassificationHead(nn.Module):
    """
    Sınıflandırma Kafası (Classification Head)

    🧒 Çocuğa Anlatım:
    "Bu ticket hangi departmana gitmeli?" sorusunu cevaplıyor.

    Çıktı: Her departman için bir skor (logit)
    En yüksek skorlu departman = Tahmin

    Örnek çıktı: [0.1, 0.8, 0.05, 0.05] -> Departman 1 (%80)
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        num_classes: int = 50,
        dropout_rate: float = 0.3
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes)  # Logits (softmax öncesi)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            Logits (batch_size, num_classes)
        """
        return self.head(x)


class RegressionHead(nn.Module):
    """
    Regresyon Kafası (Regression Head)

    🧒 Çocuğa Anlatım:
    "Bu ticket kaç saatte çözülür?" sorusunu cevaplıyor.

    Çıktı: Tek bir sayı (SLA süresi, saat cinsinden)

    Örnek çıktı: 24.5 saat
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        dropout_rate: float = 0.3
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )

        # SLA için aktivasyon: Softplus (her zaman pozitif)
        self.activation = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            SLA prediction (batch_size, 1)
        """
        return self.activation(self.head(x))


class UncertaintyHead(nn.Module):
    """
    Belirsizlik Kafası (Uncertainty Head)

    🧒 Çocuğa Anlatım:
    "Ne kadar eminim?" sorusunu cevaplıyor.

    Çıktı: 0-1 arası güven skoru
    - 0.9 = "Çok eminim"
    - 0.3 = "Emin değilim, operatöre sor"

    Bu skor Human-in-the-Loop sisteminde kullanılıyor:
    Düşük güven = Eskalasyon (operatöre yönlendir)
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 32
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # 0-1 arası
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            Uncertainty score (batch_size, 1)
            Higher = daha belirsiz
        """
        return self.head(x)


class MultiTaskTicketModel(nn.Module):
    """
    🎯 Ana Multi-Task Ticket Triage Modeli

    🧒 Çocuğa Anlatım:
    Bu sınıf tüm parçaları bir araya getiriyor:

    1. Text Encoder: Metin özelliklerini çıkar
    2. Tabular Encoder: Sayısal özelliklerini çıkar
    3. Shared Backbone: İkisini birleştir, ortak özellikler öğren
    4. Classification Head: Departman tahmin et
    5. Regression Head: SLA süresi tahmin et
    6. Uncertainty Head: Güven skoru hesapla

    Neden bu kadar karmaşık?
    - Modüler tasarım: Her parça ayrı test edilebilir
    - Esneklik: Parçaları değiştirebiliriz
    - Multi-task: İki görevi aynı anda çözüyoruz
    """

    def __init__(
        self,
        text_input_dim: int = 384,
        tabular_input_dim: int = 6,
        num_classes: int = 50,
        text_hidden_dims: list = [256, 128],
        tabular_hidden_dims: list = [64, 32],
        shared_hidden_dims: list = [256, 128],
        head_hidden_dim: int = 64,
        dropout_rate: float = 0.3
    ):
        """
        Args:
            text_input_dim: Metin embedding boyutu
            tabular_input_dim: Tabular özellik sayısı
            num_classes: Departman sayısı
            text_hidden_dims: Text encoder gizli katmanları
            tabular_hidden_dims: Tabular encoder gizli katmanları
            shared_hidden_dims: Shared backbone gizli katmanları
            head_hidden_dim: Task head gizli katman boyutu
            dropout_rate: Dropout oranı
        """
        super().__init__()

        # Encoders
        self.text_encoder = TextEncoder(
            input_dim=text_input_dim,
            hidden_dims=text_hidden_dims,
            dropout_rate=dropout_rate
        )

        self.tabular_encoder = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dims=tabular_hidden_dims,
            dropout_rate=dropout_rate
        )

        # Shared Backbone
        self.shared_backbone = SharedBackbone(
            text_output_dim=self.text_encoder.output_dim,
            tabular_output_dim=self.tabular_encoder.output_dim,
            hidden_dims=shared_hidden_dims,
            dropout_rate=dropout_rate
        )

        # Task-specific Heads
        self.classification_head = ClassificationHead(
            input_dim=self.shared_backbone.output_dim,
            hidden_dim=head_hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate
        )

        self.regression_head = RegressionHead(
            input_dim=self.shared_backbone.output_dim,
            hidden_dim=head_hidden_dim,
            dropout_rate=dropout_rate
        )

        self.uncertainty_head = UncertaintyHead(
            input_dim=self.shared_backbone.output_dim,
            hidden_dim=32
        )

        # Model bilgileri
        self.num_classes = num_classes
        self.text_input_dim = text_input_dim
        self.tabular_input_dim = tabular_input_dim

        # Ağırlık başlatma
        self._init_weights()

    def _init_weights(self):
        """
        Ağırlık başlatma (Weight Initialization)

        🧒 Çocuğa Anlatım:
        Model başlangıçta rastgele ağırlıklarla başlar.
        Ama bazı başlangıç değerleri daha iyi öğrenme sağlar.
        Xavier/He initialization: Matematiksel olarak optimal başlangıç
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier initialization
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        text_features: torch.Tensor,
        tabular_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass

        🧒 Çocuğa Anlatım:
        Veri modelden geçiyor:
        1. Metin encode edilir
        2. Tabular encode edilir
        3. İkisi birleştirilir
        4. Her görev için ayrı tahmin yapılır

        Args:
            text_features: (batch_size, text_input_dim) - Metin embedding'leri
            tabular_features: (batch_size, tabular_input_dim) - Tabular özellikler

        Returns:
            routing_logits: (batch_size, num_classes) - Departman logitleri
            sla_prediction: (batch_size, 1) - SLA tahmini (saat)
            uncertainty: (batch_size, 1) - Belirsizlik skoru
        """
        # 1. Encode text
        text_encoded = self.text_encoder(text_features)

        # 2. Encode tabular
        tabular_encoded = self.tabular_encoder(tabular_features)

        # 3. Shared backbone (fusion)
        shared_features = self.shared_backbone(text_encoded, tabular_encoded)

        # 4. Task-specific predictions
        routing_logits = self.classification_head(shared_features)
        sla_prediction = self.regression_head(shared_features)
        uncertainty = self.uncertainty_head(shared_features)

        return routing_logits, sla_prediction, uncertainty

    def predict(
        self,
        text_features: torch.Tensor,
        tabular_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Inference için tahmin fonksiyonu

        🧒 Çocuğa Anlatım:
        Eğitim bittiğinde yeni ticket'lar için tahmin yapıyoruz.
        Bu fonksiyon daha kullanışlı çıktı veriyor.
        """
        self.eval()
        with torch.no_grad():
            routing_logits, sla_prediction, uncertainty = self.forward(
                text_features, tabular_features
            )

            # Softmax ile olasılıklara çevir
            routing_probs = F.softmax(routing_logits, dim=1)
            predicted_classes = routing_probs.argmax(dim=1)
            confidence = routing_probs.max(dim=1).values

            return {
                'predicted_class': predicted_classes,
                'class_probabilities': routing_probs,
                'confidence': confidence,
                'sla_prediction': sla_prediction.squeeze(),
                'uncertainty': uncertainty.squeeze()
            }

    def get_num_parameters(self) -> Dict[str, int]:
        """
        Parametre sayısını hesapla

        🧒 Çocuğa Anlatım:
        Model ne kadar büyük? Kaç tane ağırlık var?
        Daha fazla parametre = Daha güçlü ama daha yavaş
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total': total,
            'trainable': trainable,
            'non_trainable': total - trainable
        }


class MultiTaskModelWithAttention(MultiTaskTicketModel):
    """
    Attention Mekanizmalı Multi-Task Model (İleri Düzey)

    🧒 Çocuğa Anlatım:
    Normal model tüm bilgilere eşit önem verir.
    Attention mekanizması "önemli yerlere odaklan" diyor.

    Tıpkı bir kitap okurken:
    - Bazı cümleler çok önemli (kalın yazılmış gibi)
    - Bazıları sadece bağlam için var

    Attention = "Nereye bakmalıyım?"
    """

    def __init__(self, *args, num_attention_heads: int = 4, **kwargs):
        super().__init__(*args, **kwargs)

        # Cross-attention: Text ve Tabular arasında
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.shared_backbone.output_dim,
            num_heads=num_attention_heads,
            dropout=0.1,
            batch_first=True
        )

    def forward(
        self,
        text_features: torch.Tensor,
        tabular_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention
        """
        # Standard encoding
        text_encoded = self.text_encoder(text_features)
        tabular_encoded = self.tabular_encoder(tabular_features)

        # Shared backbone
        shared_features = self.shared_backbone(text_encoded, tabular_encoded)

        # Self-attention on shared features
        # Reshape for attention: (batch, 1, dim) -> tek "sequence"
        shared_seq = shared_features.unsqueeze(1)
        attended_features, _ = self.cross_attention(
            shared_seq, shared_seq, shared_seq
        )
        attended_features = attended_features.squeeze(1)

        # Residual connection
        enhanced_features = shared_features + attended_features

        # Task-specific predictions
        routing_logits = self.classification_head(enhanced_features)
        sla_prediction = self.regression_head(enhanced_features)
        uncertainty = self.uncertainty_head(enhanced_features)

        return routing_logits, sla_prediction, uncertainty


# =============================================================================
# MODEL FABRİKASI
# =============================================================================
def create_model(config: Dict[str, Any]) -> MultiTaskTicketModel:
    """
    Konfigürasyondan model oluştur

    🧒 Çocuğa Anlatım:
    Fabrika gibi: Sipariş ver, model üretilsin.
    config = Sipariş detayları (kaç nöron, kaç katman...)
    """
    model_type = config.get('model_type', 'standard')

    if model_type == 'attention':
        return MultiTaskModelWithAttention(
            text_input_dim=config.get('text_input_dim', 384),
            tabular_input_dim=config.get('tabular_input_dim', 6),
            num_classes=config.get('num_classes', 50),
            text_hidden_dims=config.get('text_hidden_dims', [256, 128]),
            tabular_hidden_dims=config.get('tabular_hidden_dims', [64, 32]),
            shared_hidden_dims=config.get('shared_hidden_dims', [256, 128]),
            head_hidden_dim=config.get('head_hidden_dim', 64),
            dropout_rate=config.get('dropout_rate', 0.3),
            num_attention_heads=config.get('num_attention_heads', 4)
        )
    else:
        return MultiTaskTicketModel(
            text_input_dim=config.get('text_input_dim', 384),
            tabular_input_dim=config.get('tabular_input_dim', 6),
            num_classes=config.get('num_classes', 50),
            text_hidden_dims=config.get('text_hidden_dims', [256, 128]),
            tabular_hidden_dims=config.get('tabular_hidden_dims', [64, 32]),
            shared_hidden_dims=config.get('shared_hidden_dims', [256, 128]),
            head_hidden_dim=config.get('head_hidden_dim', 64),
            dropout_rate=config.get('dropout_rate', 0.3)
        )


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Multi-Task Model Test")
    print("=" * 60)

    # Model oluştur
    model = MultiTaskTicketModel(
        text_input_dim=384,
        tabular_input_dim=6,
        num_classes=10
    )

    # Parametre sayısı
    params = model.get_num_parameters()
    print(f"\n📊 Model Parametreleri:")
    print(f"   Toplam: {params['total']:,}")
    print(f"   Eğitilebilir: {params['trainable']:,}")

    # Test verisi
    batch_size = 8
    text_features = torch.randn(batch_size, 384)
    tabular_features = torch.randn(batch_size, 6)

    # Forward pass
    print("\n🔄 Forward pass testi...")
    routing_logits, sla_pred, uncertainty = model(text_features, tabular_features)

    print(f"   Routing logits: {routing_logits.shape}")
    print(f"   SLA prediction: {sla_pred.shape}")
    print(f"   Uncertainty: {uncertainty.shape}")

    # Predict fonksiyonu
    print("\n🎯 Predict fonksiyonu testi...")
    predictions = model.predict(text_features, tabular_features)

    print(f"   Predicted classes: {predictions['predicted_class']}")
    print(f"   Confidences: {predictions['confidence']}")
    print(f"   SLA predictions: {predictions['sla_prediction']}")

    # Model yapısı
    print("\n📋 Model Yapısı:")
    print(model)

    print("\n✅ Model testi tamamlandı!")
