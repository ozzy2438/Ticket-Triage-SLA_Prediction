"""
=============================================================================
EĞİTİM PIPELINE'I (TRAINER)
=============================================================================
🧒 Çocuğa Anlatım:
Bu modül modeli eğitiyor. Düşün ki bir öğrenci var:

1. Ders çalışma (Training): Model örneklere bakıyor, hatalarından öğreniyor
2. Deneme sınavı (Validation): Model öğrendiklerini test ediyor
3. Mola (Early Stopping): Artık öğrenmiyorsa dur
4. Not alma (Checkpointing): En iyi sonucu kaydet

Eğitim Döngüsü:
┌──────────────────────────────────────────────────────────────┐
│                     EĞİTİM DÖNGÜSÜ                           │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  for epoch in epochs:                                        │
│      ┌──────────────┐                                        │
│      │   TRAIN      │  <- Model öğreniyor (gradient update)  │
│      └──────────────┘                                        │
│             │                                                │
│             ▼                                                │
│      ┌──────────────┐                                        │
│      │  VALIDATE    │  <- Model test ediliyor (no gradient)  │
│      └──────────────┘                                        │
│             │                                                │
│             ▼                                                │
│      ┌──────────────┐                                        │
│      │ CHECKPOINT?  │  <- En iyi model mi? Kaydet!           │
│      └──────────────┘                                        │
│             │                                                │
│             ▼                                                │
│      ┌──────────────┐                                        │
│      │ EARLY STOP?  │  <- 5 epoch'tur iyileşme yok? Dur!     │
│      └──────────────┘                                        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
=============================================================================
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW, Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from typing import Dict, Optional, Tuple, Callable, List, Any
import numpy as np
from pathlib import Path
import copy
import json
from datetime import datetime
from tqdm import tqdm
import logging

# Local imports
import sys
sys.path.append(str(Path(__file__).parent.parent))
from models.multi_task_model import MultiTaskTicketModel
from models.losses import MultiTaskLoss

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early Stopping Callback

    🧒 Çocuğa Anlatım:
    Öğrenci ders çalışıyor ama artık notu yükselmiyor.
    Daha fazla çalışmak yorgunluk yaratır (overfitting).
    "5 sınavdır notu düşüyor, mola ver!" diyor bu sınıf.

    Nasıl çalışır:
    - patience = 5: 5 kez üst üste iyileşme yoksa dur
    - min_delta = 0.001: En az %0.1 iyileşme lazım
    - best_score: En iyi skor kaydediliyor
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        mode: str = 'min',
        verbose: bool = True
    ):
        """
        Args:
            patience: Kaç epoch iyileşme bekleyecek?
            min_delta: Minimum iyileşme miktarı
            mode: 'min' (loss için) veya 'max' (accuracy için)
            verbose: Log yazdır mı?
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(
        self,
        score: float,
        model: nn.Module
    ) -> bool:
        """
        Her epoch sonunda çağrılır.

        Args:
            score: Validation skoru (loss veya metric)
            model: Model (state kaydetmek için)

        Returns:
            True = Dur, False = Devam et
        """
        if self.mode == 'min':
            current = -score
        else:
            current = score

        if self.best_score is None:
            # İlk epoch
            self.best_score = current
            self.best_model_state = copy.deepcopy(model.state_dict())
            if self.verbose:
                logger.info(f"📊 İlk checkpoint kaydedildi (score: {abs(self.best_score):.4f})")

        elif current < self.best_score + self.min_delta:
            # İyileşme yok
            self.counter += 1
            if self.verbose:
                logger.info(f"⚠️ EarlyStopping: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"🛑 Early stopping tetiklendi! {self.patience} epoch'tur iyileşme yok.")
                return True
        else:
            # İyileşme var!
            self.best_score = current
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0
            if self.verbose:
                logger.info(f"✅ Yeni en iyi model! (score: {abs(self.best_score):.4f})")

        return False


class MetricsTracker:
    """
    Metrik Takip Sınıfı

    🧒 Çocuğa Anlatım:
    Her sınavdan sonra notu kaydediyoruz.
    Bu sınıf tüm notları düzenli tutuyor.
    Sonra grafik çizebiliriz, karşılaştırma yapabiliriz.
    """

    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_cls_loss': [],
            'val_cls_loss': [],
            'train_reg_loss': [],
            'val_reg_loss': [],
            'val_accuracy': [],
            'val_macro_f1': [],
            'val_mae': [],
            'val_breach_recall': [],
            'learning_rate': []
        }

    def update(self, metrics: Dict[str, float]):
        """Metrikleri güncelle"""
        for key, value in metrics.items():
            if key in self.history:
                self.history[key].append(value)

    def get_history(self) -> Dict[str, List[float]]:
        """Tüm geçmişi döndür"""
        return self.history

    def get_best_metrics(self) -> Dict[str, float]:
        """En iyi metrikleri döndür"""
        best = {}
        for key, values in self.history.items():
            if values:
                if 'loss' in key:
                    best[f'best_{key}'] = min(values)
                else:
                    best[f'best_{key}'] = max(values)
        return best

    def save(self, filepath: str):
        """Metrikleri dosyaya kaydet"""
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)


class Trainer:
    """
    🎯 Ana Eğitim Sınıfı

    🧒 Çocuğa Anlatım:
    Bu sınıf tüm eğitim sürecini yönetiyor:

    1. Model hazırla (GPU'ya taşı)
    2. Optimizer ayarla (nasıl öğrenecek?)
    3. Scheduler ayarla (öğrenme hızı nasıl değişecek?)
    4. Her epoch için:
       - Train: Model öğreniyor
       - Validate: Model test ediliyor
       - Checkpoint: En iyisini kaydet
       - Early Stop: Gerekirse dur

    Kullanım:
    trainer = Trainer(model, criterion)
    trainer.train(train_loader, val_loader, epochs=50)
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        device: str = 'auto',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        scheduler_patience: int = 3,
        early_stopping_patience: int = 5,
        checkpoint_dir: str = 'checkpoints',
        experiment_name: str = 'experiment'
    ):
        """
        Args:
            model: Eğitilecek model
            criterion: Loss fonksiyonu
            device: 'cuda', 'cpu' veya 'auto'
            learning_rate: Başlangıç öğrenme hızı
            weight_decay: L2 regularization
            scheduler_patience: LR düşürmek için beklenecek epoch
            early_stopping_patience: Early stopping için beklenecek epoch
            checkpoint_dir: Checkpoint kayıt dizini
            experiment_name: Deney adı
        """
        # Device ayarla
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"🖥️ Device: {self.device}")

        # Model ve criterion
        self.model = model.to(self.device)
        self.criterion = criterion

        # Optimizer: AdamW (Adam with weight decay)
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning Rate Scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=scheduler_patience,
            verbose=True
        )

        # Early Stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='min'
        )

        # Metrics Tracker
        self.metrics_tracker = MetricsTracker()

        # Checkpoint dizini
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # Gradient clipping
        self.max_grad_norm = 1.0

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Bir epoch eğitim

        🧒 Çocuğa Anlatım:
        Tüm eğitim verisini bir kez geçiyoruz.
        Her batch'te:
        1. Forward pass: Tahmin yap
        2. Loss hesapla: Ne kadar yanlış?
        3. Backward pass: Hatanın kaynağını bul (gradient)
        4. Optimizer step: Ağırlıkları güncelle
        """
        self.model.train()

        total_loss = 0.0
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        n_batches = 0

        progress_bar = tqdm(train_loader, desc="Training", leave=False)

        for batch in progress_bar:
            # Veriyi GPU'ya taşı
            text_features, tabular_features, routing_targets, sla_targets = [
                b.to(self.device) for b in batch
            ]

            # Forward pass
            routing_logits, sla_pred, uncertainty = self.model(
                text_features, tabular_features
            )

            # Loss hesapla
            losses = self.criterion(
                routing_logits, sla_pred, uncertainty,
                routing_targets, sla_targets
            )

            # Backward pass
            self.optimizer.zero_grad()
            losses['total'].backward()

            # Gradient clipping (exploding gradients önleme)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.max_grad_norm
            )

            # Optimizer step
            self.optimizer.step()

            # Metrikleri topla
            total_loss += losses['total'].item()
            total_cls_loss += losses['classification'].item()
            total_reg_loss += losses['regression'].item()
            n_batches += 1

            # Progress bar güncelle
            progress_bar.set_postfix({
                'loss': f"{losses['total'].item():.4f}"
            })

        return {
            'train_loss': total_loss / n_batches,
            'train_cls_loss': total_cls_loss / n_batches,
            'train_reg_loss': total_reg_loss / n_batches
        }

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validation

        🧒 Çocuğa Anlatım:
        Deneme sınavı! Model öğrendiklerini test ediyor.
        Ama bu sefer öğrenme yok (no gradient).
        Sadece ne kadar iyi olduğunu ölçüyoruz.
        """
        self.model.eval()

        total_loss = 0.0
        total_cls_loss = 0.0
        total_reg_loss = 0.0

        all_preds = []
        all_targets = []
        all_sla_preds = []
        all_sla_targets = []

        for batch in tqdm(val_loader, desc="Validating", leave=False):
            text_features, tabular_features, routing_targets, sla_targets = [
                b.to(self.device) for b in batch
            ]

            # Forward pass
            routing_logits, sla_pred, uncertainty = self.model(
                text_features, tabular_features
            )

            # Loss
            losses = self.criterion(
                routing_logits, sla_pred, uncertainty,
                routing_targets, sla_targets
            )

            total_loss += losses['total'].item()
            total_cls_loss += losses['classification'].item()
            total_reg_loss += losses['regression'].item()

            # Tahminleri topla
            all_preds.extend(routing_logits.argmax(dim=1).cpu().numpy())
            all_targets.extend(routing_targets.cpu().numpy())
            all_sla_preds.extend(sla_pred.squeeze().cpu().numpy())
            all_sla_targets.extend(sla_targets.cpu().numpy())

        n_batches = len(val_loader)

        # Metrikleri hesapla
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        all_sla_preds = np.array(all_sla_preds)
        all_sla_targets = np.array(all_sla_targets)

        # Classification metrikleri
        accuracy = np.mean(all_preds == all_targets)

        # Macro F1 (sklearn olmadan basit hesaplama)
        from sklearn.metrics import f1_score
        macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

        # Regression metrikleri
        mae = np.mean(np.abs(all_sla_preds - all_sla_targets))

        # SLA breach recall
        sla_threshold = 48.0  # TODO: config'den al
        actual_breach = all_sla_targets > sla_threshold
        pred_breach = all_sla_preds > sla_threshold
        breach_recall = (
            np.sum((actual_breach) & (pred_breach)) /
            np.sum(actual_breach)
        ) if np.sum(actual_breach) > 0 else 0.0

        return {
            'val_loss': total_loss / n_batches,
            'val_cls_loss': total_cls_loss / n_batches,
            'val_reg_loss': total_reg_loss / n_batches,
            'val_accuracy': accuracy,
            'val_macro_f1': macro_f1,
            'val_mae': mae,
            'val_breach_recall': breach_recall
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Tam eğitim döngüsü

        🧒 Çocuğa Anlatım:
        Ana döngü:
        1. Her epoch için train ve validate çalıştır
        2. En iyi modeli kaydet
        3. Öğrenme hızını ayarla
        4. Gerekirse erken dur

        Args:
            train_loader: Eğitim DataLoader
            val_loader: Validation DataLoader
            epochs: Maksimum epoch sayısı
            verbose: Detaylı log yazdır mı?

        Returns:
            Eğitim geçmişi ve en iyi metrikler
        """
        logger.info("🚀 Eğitim başlıyor!")
        logger.info(f"   Epochs: {epochs}")
        logger.info(f"   Train batches: {len(train_loader)}")
        logger.info(f"   Val batches: {len(val_loader)}")
        logger.info("=" * 60)

        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.validate(val_loader)

            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Tüm metrikleri birleştir
            all_metrics = {**train_metrics, **val_metrics, 'learning_rate': current_lr}
            self.metrics_tracker.update(all_metrics)

            # Scheduler güncelle
            self.scheduler.step(val_metrics['val_loss'])

            # Log
            if verbose:
                logger.info(f"\n📊 Epoch {epoch + 1}/{epochs}")
                logger.info(f"   Train Loss: {train_metrics['train_loss']:.4f} "
                          f"(cls: {train_metrics['train_cls_loss']:.4f}, "
                          f"reg: {train_metrics['train_reg_loss']:.4f})")
                logger.info(f"   Val Loss:   {val_metrics['val_loss']:.4f} "
                          f"(cls: {val_metrics['val_cls_loss']:.4f}, "
                          f"reg: {val_metrics['val_reg_loss']:.4f})")
                logger.info(f"   Val Metrics: Acc={val_metrics['val_accuracy']:.4f}, "
                          f"F1={val_metrics['val_macro_f1']:.4f}, "
                          f"MAE={val_metrics['val_mae']:.2f}h, "
                          f"BreachRecall={val_metrics['val_breach_recall']:.4f}")
                logger.info(f"   Learning Rate: {current_lr:.6f}")

            # Early stopping check
            if self.early_stopping(val_metrics['val_loss'], self.model):
                break

        # En iyi modeli yükle
        if self.early_stopping.best_model_state is not None:
            self.model.load_state_dict(self.early_stopping.best_model_state)
            logger.info("✅ En iyi model yüklendi!")

        # Checkpoint kaydet
        self.save_checkpoint(epoch + 1, val_metrics)

        # Sonuçları döndür
        return {
            'history': self.metrics_tracker.get_history(),
            'best_metrics': self.metrics_tracker.get_best_metrics(),
            'final_epoch': epoch + 1
        }

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """
        Checkpoint kaydet

        🧒 Çocuğa Anlatım:
        Oyunu kaydetmek gibi! En iyi halini saklıyoruz.
        Yarın devam edebiliriz veya başka yerde kullanabiliriz.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = self.checkpoint_dir / f"{self.experiment_name}_{timestamp}.pt"

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.metrics_tracker.get_history()
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"💾 Checkpoint kaydedildi: {checkpoint_path}")

        # Metrikleri JSON olarak da kaydet
        metrics_path = self.checkpoint_dir / f"{self.experiment_name}_{timestamp}_metrics.json"
        self.metrics_tracker.save(str(metrics_path))

    def load_checkpoint(self, checkpoint_path: str):
        """
        Checkpoint yükle
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        logger.info(f"📂 Checkpoint yüklendi: {checkpoint_path}")
        logger.info(f"   Epoch: {checkpoint['epoch']}")

        return checkpoint


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict[str, Any]
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Yardımcı eğitim fonksiyonu

    🧒 Çocuğa Anlatım:
    Tek fonksiyonla tüm eğitimi başlat!
    Config'den tüm ayarları alıyor.

    Args:
        model: Eğitilecek model
        train_loader: Eğitim DataLoader
        val_loader: Validation DataLoader
        config: Konfigürasyon sözlüğü

    Returns:
        Eğitilmiş model ve sonuçlar
    """
    # Loss fonksiyonu oluştur
    criterion = MultiTaskLoss(
        num_classes=config.get('num_classes', 50),
        alpha=config.get('alpha', 1.0),
        beta=config.get('beta', 0.5),
        gamma=config.get('gamma', 0.1)
    )

    # Trainer oluştur
    trainer = Trainer(
        model=model,
        criterion=criterion,
        device=config.get('device', 'auto'),
        learning_rate=config.get('learning_rate', 1e-3),
        weight_decay=config.get('weight_decay', 1e-5),
        scheduler_patience=config.get('scheduler_patience', 3),
        early_stopping_patience=config.get('early_stopping_patience', 5),
        checkpoint_dir=config.get('checkpoint_dir', 'checkpoints'),
        experiment_name=config.get('experiment_name', 'ticket_triage')
    )

    # Eğit
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config.get('epochs', 50)
    )

    return model, results


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Trainer Test")
    print("=" * 60)

    # Dummy veri oluştur
    from torch.utils.data import TensorDataset, DataLoader

    n_train = 200
    n_val = 50
    embedding_dim = 384
    tabular_dim = 6
    num_classes = 10

    # Train verisi
    train_text = torch.randn(n_train, embedding_dim)
    train_tabular = torch.randn(n_train, tabular_dim)
    train_routing = torch.randint(0, num_classes, (n_train,))
    train_sla = torch.abs(torch.randn(n_train)) * 50

    train_dataset = TensorDataset(train_text, train_tabular, train_routing, train_sla)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Val verisi
    val_text = torch.randn(n_val, embedding_dim)
    val_tabular = torch.randn(n_val, tabular_dim)
    val_routing = torch.randint(0, num_classes, (n_val,))
    val_sla = torch.abs(torch.randn(n_val)) * 50

    val_dataset = TensorDataset(val_text, val_tabular, val_routing, val_sla)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Model oluştur
    model = MultiTaskTicketModel(
        text_input_dim=embedding_dim,
        tabular_input_dim=tabular_dim,
        num_classes=num_classes
    )

    # Kısa eğitim testi
    config = {
        'num_classes': num_classes,
        'epochs': 3,  # Sadece test için
        'learning_rate': 1e-3,
        'checkpoint_dir': 'checkpoints_test'
    }

    print("\n🚀 Kısa eğitim testi başlıyor...")
    model, results = train_model(model, train_loader, val_loader, config)

    print(f"\n📊 Sonuçlar:")
    print(f"   Final epoch: {results['final_epoch']}")
    print(f"   Best metrics: {results['best_metrics']}")

    print("\n✅ Trainer testi tamamlandı!")
