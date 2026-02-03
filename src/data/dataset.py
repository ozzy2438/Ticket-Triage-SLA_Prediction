"""
=============================================================================
PYTORCH DATASET MODÜLÜ
=============================================================================
🧒 Çocuğa Anlatım:
PyTorch ile model eğitirken, veriyi özel bir formatta vermemiz lazım.
Dataset sınıfı verimizi "paketliyor":
- Her paket (batch) 64 örnek içeriyor
- Her örnek: metin + tabular özellikler + hedefler

DataLoader ise bu paketleri sırayla (veya karışık) modele veriyor.
Tıpkı bir garsonun müşterilere tabak tabak yemek servisi yapması gibi!
=============================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from transformers import AutoTokenizer


class TicketTriageDataset(Dataset):
    """
    Ticket Triage için PyTorch Dataset

    🧒 Çocuğa Anlatım:
    Bu sınıf verimizi PyTorch'un anlayacağı şekle sokuyor.
    __getitem__: Tek bir örnek getir (index'e göre)
    __len__: Toplam kaç örnek var?
    """

    def __init__(
        self,
        text_data: Union[np.ndarray, List[str]],
        tabular_data: np.ndarray,
        routing_targets: np.ndarray,
        sla_targets: np.ndarray,
        use_embeddings: bool = True
    ):
        """
        Args:
            text_data: Metin verileri (ham metin veya embedding)
            tabular_data: Tabular özellikler (sayısal)
            routing_targets: Routing hedefleri (sınıf indeksleri)
            sla_targets: SLA hedefleri (saat)
            use_embeddings: text_data embedding mi yoksa ham metin mi?
        """
        self.text_data = text_data
        self.tabular_data = tabular_data
        self.routing_targets = routing_targets
        self.sla_targets = sla_targets
        self.use_embeddings = use_embeddings

        # Veri boyutlarını kontrol et
        assert len(text_data) == len(tabular_data) == len(routing_targets) == len(sla_targets), \
            "Tüm veri dizileri aynı uzunlukta olmalı!"

    def __len__(self) -> int:
        """Toplam örnek sayısı"""
        return len(self.routing_targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        """
        Tek bir örnek getir

        🧒 Çocuğa Anlatım:
        idx = 5 dersek, 5. ticket'ın tüm bilgilerini getiriyoruz:
        - Metin embedding'i
        - Tabular özellikler
        - Doğru departman
        - Gerçek SLA süresi
        """
        # Metin (embedding veya ham)
        if self.use_embeddings:
            text = torch.FloatTensor(self.text_data[idx])
        else:
            text = self.text_data[idx]  # Ham metin, tokenize edilecek

        # Tabular özellikler
        tabular = torch.FloatTensor(self.tabular_data[idx])

        # Hedefler
        routing = torch.LongTensor([self.routing_targets[idx]])[0]
        sla = torch.FloatTensor([self.sla_targets[idx]])[0]

        return text, tabular, routing, sla


class TicketTriageDatasetWithTokenizer(Dataset):
    """
    Tokenizer ile Ticket Triage Dataset

    🧒 Çocuğa Anlatım:
    Bu versiyon ham metinleri alıp, model için tokenize ediyor.
    Tokenization = Metni küçük parçalara (token) ayırmak

    "Merhaba dünya" -> [101, 7592, 3628, 102]
    (101 = başlangıç, 102 = bitiş işareti)
    """

    def __init__(
        self,
        texts: List[str],
        tabular_data: np.ndarray,
        routing_targets: np.ndarray,
        sla_targets: np.ndarray,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int = 128
    ):
        """
        Args:
            texts: Ham metin listesi
            tabular_data: Tabular özellikler
            routing_targets: Routing hedefleri
            sla_targets: SLA hedefleri
            tokenizer_name: Hangi tokenizer kullanılacak?
            max_length: Maksimum token sayısı
        """
        self.texts = texts
        self.tabular_data = tabular_data
        self.routing_targets = routing_targets
        self.sla_targets = sla_targets
        self.max_length = max_length

        # Tokenizer yükle
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Tokenize edilmiş örnek getir

        🧒 Çocuğa Anlatım:
        Metin -> Token ID'leri -> Attention mask
        + Tabular özellikler + Hedefler
        """
        text = self.texts[idx]

        # Tokenize et
        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'tabular': torch.FloatTensor(self.tabular_data[idx]),
            'routing_target': torch.LongTensor([self.routing_targets[idx]])[0],
            'sla_target': torch.FloatTensor([self.sla_targets[idx]])[0]
        }


def create_dataloaders(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    test_data: Optional[Dict[str, np.ndarray]] = None,
    batch_size: int = 64,
    num_workers: int = 0,
    use_embeddings: bool = True
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    DataLoader'ları oluştur

    🧒 Çocuğa Anlatım:
    DataLoader = Garson
    - Mutfaktan (Dataset) yemekleri (veri) alır
    - Müşterilere (Model) batch batch servis yapar
    - shuffle=True: Her seferinde farklı sıra (overfitting'i önler)
    - num_workers: Kaç garson çalışsın? (paralel yükleme)

    Args:
        train_data: Eğitim verisi
        val_data: Doğrulama verisi
        test_data: Test verisi (opsiyonel)
        batch_size: Batch boyutu
        num_workers: Paralel worker sayısı
        use_embeddings: Embedding mi kullanılıyor?
    """
    # Train DataLoader
    train_dataset = TicketTriageDataset(
        text_data=train_data['text'],
        tabular_data=train_data['tabular'],
        routing_targets=train_data['routing'],
        sla_targets=train_data['sla'],
        use_embeddings=use_embeddings
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Eğitimde karıştır
        num_workers=num_workers,
        pin_memory=True,  # GPU için hızlandırma
        drop_last=True  # Son eksik batch'i at (batch norm için)
    )

    # Validation DataLoader
    val_dataset = TicketTriageDataset(
        text_data=val_data['text'],
        tabular_data=val_data['tabular'],
        routing_targets=val_data['routing'],
        sla_targets=val_data['sla'],
        use_embeddings=use_embeddings
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Validationda karıştırma
        num_workers=num_workers,
        pin_memory=True
    )

    # Test DataLoader (opsiyonel)
    test_loader = None
    if test_data is not None:
        test_dataset = TicketTriageDataset(
            text_data=test_data['text'],
            tabular_data=test_data['tabular'],
            routing_targets=test_data['routing'],
            sla_targets=test_data['sla'],
            use_embeddings=use_embeddings
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    return train_loader, val_loader, test_loader


class InferenceDataset(Dataset):
    """
    Inference (Tahmin) için Dataset

    🧒 Çocuğa Anlatım:
    Eğitim bittiğinde yeni ticket'lar için tahmin yapmamız lazım.
    Bu dataset sadece girdileri içeriyor, hedefleri yok.
    Çünkü henüz cevabı bilmiyoruz!
    """

    def __init__(
        self,
        text_embeddings: np.ndarray,
        tabular_features: np.ndarray
    ):
        self.text_embeddings = text_embeddings
        self.tabular_features = tabular_features

    def __len__(self) -> int:
        return len(self.text_embeddings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text = torch.FloatTensor(self.text_embeddings[idx])
        tabular = torch.FloatTensor(self.tabular_features[idx])
        return text, tabular


def collate_fn_with_tokenizer(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for tokenized data

    🧒 Çocuğa Anlatım:
    collate = Birleştir
    Her bir örneği alıp, batch haline getiriyoruz.
    [örnek1, örnek2, ...] -> {input_ids: [batch], attention_mask: [batch], ...}
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    tabular = torch.stack([item['tabular'] for item in batch])
    routing_targets = torch.stack([item['routing_target'] for item in batch])
    sla_targets = torch.stack([item['sla_target'] for item in batch])

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'tabular': tabular,
        'routing_targets': routing_targets,
        'sla_targets': sla_targets
    }


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Dataset Test")
    print("=" * 60)

    # Dummy veri oluştur
    n_samples = 100
    embedding_dim = 384
    tabular_dim = 6
    num_classes = 10

    print(f"\n📊 Test verisi oluşturuluyor...")
    text_embeddings = np.random.randn(n_samples, embedding_dim).astype(np.float32)
    tabular_features = np.random.randn(n_samples, tabular_dim).astype(np.float32)
    routing_targets = np.random.randint(0, num_classes, n_samples)
    sla_targets = np.random.exponential(24, n_samples).astype(np.float32)

    # Dataset oluştur
    print("📦 Dataset oluşturuluyor...")
    dataset = TicketTriageDataset(
        text_data=text_embeddings,
        tabular_data=tabular_features,
        routing_targets=routing_targets,
        sla_targets=sla_targets
    )

    print(f"   Toplam örnek: {len(dataset)}")

    # Tek örnek test
    text, tabular, routing, sla = dataset[0]
    print(f"\n📋 Örnek veri şekilleri:")
    print(f"   Text: {text.shape}")
    print(f"   Tabular: {tabular.shape}")
    print(f"   Routing: {routing}")
    print(f"   SLA: {sla:.2f} saat")

    # DataLoader test
    print("\n🔄 DataLoader testi...")
    train_data = {
        'text': text_embeddings[:80],
        'tabular': tabular_features[:80],
        'routing': routing_targets[:80],
        'sla': sla_targets[:80]
    }
    val_data = {
        'text': text_embeddings[80:],
        'tabular': tabular_features[80:],
        'routing': routing_targets[80:],
        'sla': sla_targets[80:]
    }

    train_loader, val_loader, _ = create_dataloaders(
        train_data, val_data, batch_size=16
    )

    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    # Batch test
    for batch in train_loader:
        text_batch, tabular_batch, routing_batch, sla_batch = batch
        print(f"\n📦 Batch şekilleri:")
        print(f"   Text: {text_batch.shape}")
        print(f"   Tabular: {tabular_batch.shape}")
        print(f"   Routing: {routing_batch.shape}")
        print(f"   SLA: {sla_batch.shape}")
        break

    print("\n✅ Dataset testi tamamlandı!")
