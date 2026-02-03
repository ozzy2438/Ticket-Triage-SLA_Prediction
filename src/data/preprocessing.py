"""
=============================================================================
VERİ ÖN İŞLEME MODÜLÜ
=============================================================================
🧒 Çocuğa Anlatım:
Bu modül ham veriyi model için hazırlıyor. Düşün ki:
- Metin = Çocuğun yazdığı mektup -> Düzeltilmiş, temizlenmiş mektup
- Tarih = "15 Ocak 2024 saat 14:30" -> [14, 1, 1, 0, 1] (saat, gün, ay, hafta sonu mu?, iş saati mi?)
- Kategori = "IT Department" -> 3 (sayı ile temsil)

Her fonksiyon bir "temizlik işi" yapıyor.
=============================================================================
"""

import re
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# NLTK KAYNAKLARINI İNDİR
# =============================================================================
def download_nltk_resources():
    """
    NLTK kaynaklarını indir

    🧒 Çocuğa Anlatım:
    Bazı araçları ilk kullanmadan önce indirmemiz lazım.
    Tıpkı bir oyunu oynamadan önce yüklemek gibi.
    """
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"⚠️ {resource} indirilemedi: {e}")


# =============================================================================
# METİN TEMİZLEME
# =============================================================================
class TextPreprocessor:
    """
    Metin Ön İşleyici

    🧒 Çocuğa Anlatım:
    Metin temizleme işlemleri:
    1. Büyük harfleri küçült ("YARDIM" -> "yardım")
    2. Özel karakterleri kaldır ("Hello!!!" -> "Hello")
    3. Gereksiz kelimeleri çıkar ("the", "is", "a" -> kaldır)
    4. Köke indir ("running", "ran", "runs" -> "run")
    """

    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        """
        Args:
            remove_stopwords: Gereksiz kelimeleri kaldır mı?
            lemmatize: Kelimeleri köklerine indir mi?
        """
        download_nltk_resources()

        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize

        # Stop words (gereksiz kelimeler) - İngilizce
        self.stop_words = set(stopwords.words('english'))

        # Lemmatizer (kök bulma aracı)
        self.lemmatizer = WordNetLemmatizer()

        # Domain-specific stop words (ticket'lara özel)
        self.domain_stop_words = {
            'please', 'thank', 'thanks', 'hi', 'hello', 'dear',
            'regards', 'sincerely', 'best', 'help', 'need', 'want'
        }
        self.stop_words.update(self.domain_stop_words)

    def clean_text(self, text: str) -> str:
        """
        Temel metin temizleme

        🧒 Çocuğa Anlatım:
        1. None veya boş değerleri kontrol et
        2. Küçük harfe çevir
        3. E-posta adreslerini kaldır
        4. URL'leri kaldır
        5. Sayıları kaldır (veya normalize et)
        6. Özel karakterleri kaldır
        7. Fazla boşlukları temizle
        """
        if pd.isna(text) or text is None or str(text).strip() == "":
            return ""

        text = str(text)

        # Küçük harfe çevir
        text = text.lower()

        # E-posta adreslerini kaldır
        text = re.sub(r'\S+@\S+', '', text)

        # URL'leri kaldır
        text = re.sub(r'http\S+|www\.\S+', '', text)

        # Telefon numaralarını kaldır
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)

        # Sadece harf ve boşluk bırak
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)

        # Fazla boşlukları temizle
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Metni kelimelere ayır

        🧒 Çocuğa Anlatım:
        "Ben okula gidiyorum" -> ["Ben", "okula", "gidiyorum"]
        """
        if not text:
            return []

        try:
            tokens = word_tokenize(text)
        except Exception:
            # Fallback: basit split
            tokens = text.split()

        return tokens

    def remove_stopwords_func(self, tokens: List[str]) -> List[str]:
        """
        Gereksiz kelimeleri kaldır

        🧒 Çocuğa Anlatım:
        "the", "is", "a" gibi kelimeler anlam taşımaz, kaldırıyoruz.
        ["the", "cat", "is", "big"] -> ["cat", "big"]
        """
        return [token for token in tokens
                if token not in self.stop_words and len(token) > 2]

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Kelimeleri köklerine indir

        🧒 Çocuğa Anlatım:
        "running", "ran", "runs" hepsi aynı anlama geliyor -> "run"
        Böylece model bunların aynı şey olduğunu anlar.
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def preprocess(self, text: str) -> str:
        """
        Tam ön işleme pipeline'ı

        🧒 Çocuğa Anlatım:
        Tüm temizlik adımlarını sırayla uyguluyoruz.
        Kirli metin girdi -> Temiz metin çıktı
        """
        # 1. Temel temizlik
        text = self.clean_text(text)

        if not text:
            return ""

        # 2. Tokenize et
        tokens = self.tokenize(text)

        # 3. Stop words kaldır
        if self.remove_stopwords:
            tokens = self.remove_stopwords_func(tokens)

        # 4. Lemmatize et
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)

        # 5. Birleştir
        return ' '.join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Toplu metin işleme

        🧒 Çocuğa Anlatım:
        Tek tek yapmak yerine hepsini bir seferde işliyoruz - daha hızlı!
        """
        return [self.preprocess(text) for text in texts]


# =============================================================================
# ÖZELLİK MÜHENDİSLİĞİ (Feature Engineering)
# =============================================================================
class FeatureEngineer:
    """
    Özellik Mühendisi

    🧒 Çocuğa Anlatım:
    Ham veriden yeni özellikler türetiyoruz.
    Örneğin: "15 Ocak 2024 14:30" tarihinden:
    - Saat: 14 (öğleden sonra mı?)
    - Gün: 1 (Pazartesi)
    - Ay: 1 (Ocak - kış)
    - Hafta sonu mu?: Hayır (0)
    - İş saati mi?: Evet (1)

    Bu bilgiler modelin daha iyi tahmin yapmasına yardımcı olur!
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self._fitted = False

    def extract_datetime_features(self, df: pd.DataFrame,
                                   datetime_col: str = 'created_date') -> pd.DataFrame:
        """
        Tarih özelliklerini çıkar

        🧒 Çocuğa Anlatım:
        Tarih bilgisinden faydalı özellikler çıkarıyoruz:
        - Pazartesi sabahı açılan ticket'lar daha yoğun olabilir
        - Gece açılan ticket'lar daha acil olabilir
        - Kış aylarında ısıtma şikayetleri artar
        """
        df = df.copy()

        # Datetime'a çevir
        if datetime_col in df.columns:
            df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')

            # Saat (0-23)
            df['hour_of_day'] = df[datetime_col].dt.hour

            # Gün (0=Pazartesi, 6=Pazar)
            df['day_of_week'] = df[datetime_col].dt.dayofweek

            # Ay (1-12)
            df['month'] = df[datetime_col].dt.month

            # Yılın günü (1-365)
            df['day_of_year'] = df[datetime_col].dt.dayofyear

            # Hafta sonu mu? (0 veya 1)
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

            # İş saati mi? (09:00-17:00, Pazartesi-Cuma)
            df['is_business_hours'] = (
                (df['hour_of_day'] >= 9) &
                (df['hour_of_day'] <= 17) &
                (df['day_of_week'] < 5)
            ).astype(int)

            # Gece yarısı ticket'ı mı? (00:00-06:00) - acil olabilir
            df['is_night_ticket'] = (
                (df['hour_of_day'] >= 0) &
                (df['hour_of_day'] <= 6)
            ).astype(int)

            # Mevsim (basitleştirilmiş)
            # 12,1,2 = Kış, 3,4,5 = İlkbahar, 6,7,8 = Yaz, 9,10,11 = Sonbahar
            df['season'] = df['month'].apply(lambda m:
                0 if m in [12, 1, 2] else  # Kış
                1 if m in [3, 4, 5] else   # İlkbahar
                2 if m in [6, 7, 8] else   # Yaz
                3                           # Sonbahar
            )

        return df

    def calculate_sla_target(self, df: pd.DataFrame,
                             created_col: str = 'created_date',
                             closed_col: str = 'closed_date') -> pd.DataFrame:
        """
        SLA hedef değişkenini hesapla

        🧒 Çocuğa Anlatım:
        Ticket ne zaman açıldı, ne zaman kapandı?
        Aradaki fark = Çözüm süresi (saat)

        Örnek: Pazartesi 10:00'da açıldı, Salı 14:00'da kapandı
        Fark = 28 saat
        """
        df = df.copy()

        if created_col in df.columns and closed_col in df.columns:
            df[created_col] = pd.to_datetime(df[created_col], errors='coerce')
            df[closed_col] = pd.to_datetime(df[closed_col], errors='coerce')

            # Çözüm süresi (saat)
            df['resolution_hours'] = (
                (df[closed_col] - df[created_col]).dt.total_seconds() / 3600
            )

            # Negatif veya çok büyük değerleri temizle
            df['resolution_hours'] = df['resolution_hours'].clip(lower=0, upper=720)  # Max 30 gün

            # SLA breach flag (varsayılan 48 saat)
            df['sla_breach'] = (df['resolution_hours'] > 48).astype(int)

        return df

    def encode_categorical(self, df: pd.DataFrame,
                          columns: List[str],
                          fit: bool = True) -> pd.DataFrame:
        """
        Kategorik değişkenleri kodla

        🧒 Çocuğa Anlatım:
        Bilgisayar "IT Department" yazısını anlamaz, ama 3 sayısını anlar.
        Her kategoriyi bir sayıyla eşleştiriyoruz.
        "IT" -> 0, "HR" -> 1, "Finance" -> 2
        """
        df = df.copy()

        for col in columns:
            if col in df.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()

                    # NaN değerleri 'unknown' ile doldur
                    df[col] = df[col].fillna('unknown')
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col])
                else:
                    df[col] = df[col].fillna('unknown')
                    # Yeni kategoriler için 'unknown' kullan
                    known_labels = set(self.label_encoders[col].classes_)
                    df[col] = df[col].apply(
                        lambda x: x if x in known_labels else 'unknown'
                    )
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])

        return df

    def scale_numerical(self, df: pd.DataFrame,
                        columns: List[str],
                        fit: bool = True) -> pd.DataFrame:
        """
        Sayısal değişkenleri ölçeklendir

        🧒 Çocuğa Anlatım:
        Saat 0-23 arası, zip code 10000-99999 arası olabilir.
        Model için hepsini benzer aralığa getiriyoruz (genellikle -1 ile 1 arası).
        Bu, modelin tüm özelliklere eşit önem vermesini sağlar.
        """
        df = df.copy()

        valid_columns = [col for col in columns if col in df.columns]

        if valid_columns:
            # NaN değerleri medyan ile doldur
            for col in valid_columns:
                df[col] = df[col].fillna(df[col].median())

            if fit:
                df[valid_columns] = self.scaler.fit_transform(df[valid_columns])
                self._fitted = True
            else:
                if self._fitted:
                    df[valid_columns] = self.scaler.transform(df[valid_columns])

        return df

    def get_feature_columns(self) -> Dict[str, List[str]]:
        """
        Özellik sütunlarını döndür

        🧒 Çocuğa Anlatım:
        Hangi özellikler var, ne tür veriler içeriyorlar?
        """
        return {
            'datetime_features': [
                'hour_of_day', 'day_of_week', 'month', 'day_of_year',
                'is_weekend', 'is_business_hours', 'is_night_ticket', 'season'
            ],
            'numerical_features': [
                'hour_of_day', 'day_of_week', 'month', 'day_of_year'
            ],
            'binary_features': [
                'is_weekend', 'is_business_hours', 'is_night_ticket'
            ],
            'categorical_features': ['season']
        }


# =============================================================================
# VERİ BÖLME (Train/Val/Test Split)
# =============================================================================
def split_data(
    X_text: np.ndarray,
    X_tabular: np.ndarray,
    y_routing: np.ndarray,
    y_sla: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    stratify: bool = True,
    random_state: int = 42
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Veriyi eğitim, doğrulama ve test setlerine böl

    🧒 Çocuğa Anlatım:
    Bir sınav hazırlıyoruz:
    - %60 = Ders çalışma notları (model bunlarla öğrenecek)
    - %20 = Deneme sınavı (model kendini test edecek, hata yaparsa düzeltecek)
    - %20 = Gerçek sınav (model hiç görmediği sorularla test edilecek)

    stratify = True: Her sette tüm sınıfların oranı aynı olmalı
    Örneğin IT %30, HR %20 ise bu oran her sette korunmalı
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Oranlar toplamı 1 olmalı!"

    # Stratification için hedef değişken
    stratify_target = y_routing if stratify else None

    # İlk bölme: Train+Val vs Test
    test_size = test_ratio
    X_text_trainval, X_text_test, \
    X_tab_trainval, X_tab_test, \
    y_route_trainval, y_route_test, \
    y_sla_trainval, y_sla_test = train_test_split(
        X_text, X_tabular, y_routing, y_sla,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target
    )

    # İkinci bölme: Train vs Val
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    stratify_target_2 = y_route_trainval if stratify else None

    X_text_train, X_text_val, \
    X_tab_train, X_tab_val, \
    y_route_train, y_route_val, \
    y_sla_train, y_sla_val = train_test_split(
        X_text_trainval, X_tab_trainval, y_route_trainval, y_sla_trainval,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_target_2
    )

    # Sonuçları sözlük olarak döndür
    train_data = {
        'text': X_text_train,
        'tabular': X_tab_train,
        'routing': y_route_train,
        'sla': y_sla_train
    }

    val_data = {
        'text': X_text_val,
        'tabular': X_tab_val,
        'routing': y_route_val,
        'sla': y_sla_val
    }

    test_data = {
        'text': X_text_test,
        'tabular': X_tab_test,
        'routing': y_route_test,
        'sla': y_sla_test
    }

    return train_data, val_data, test_data


# =============================================================================
# SINIF AĞIRLIKLARI HESAPLAMA
# =============================================================================
def compute_class_weights(y: np.ndarray) -> np.ndarray:
    """
    Dengesiz sınıflar için ağırlıkları hesapla

    🧒 Çocuğa Anlatım:
    Bazı departmanlar çok fazla ticket alır (IT), bazıları çok az (Legal).
    Model çok gördüğü sınıfı iyi öğrenir, az gördüğünü unutabilir.

    Çözüm: Az görülen sınıflara daha fazla "puan" veriyoruz.
    100 IT ticket = 1 puan, 10 Legal ticket = 10 puan
    Böylece Legal de önemli oluyor!
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y
    )

    return weights


# =============================================================================
# VERİ YÜKLEME FONKSİYONLARI
# =============================================================================
def load_nyc_311_data(filepath: Optional[str] = None,
                      max_samples: Optional[int] = None) -> pd.DataFrame:
    """
    NYC 311 verisini yükle

    🧒 Çocuğa Anlatım:
    New York şehrinin halktan gelen şikayet verileri.
    - Bozuk sokak lambası
    - Gürültü şikayeti
    - Çöp toplama sorunu
    Bunları otomatik olarak doğru departmana yönlendirmek istiyoruz.
    """
    if filepath and filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        # API'den çek (demo için)
        url = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
        params = {'$limit': max_samples or 10000}
        df = pd.read_json(f"{url}?$limit={params['$limit']}")

    # Gerekli sütunları seç
    required_cols = [
        'unique_key', 'created_date', 'closed_date', 'agency',
        'complaint_type', 'descriptor', 'location_type',
        'incident_zip', 'city', 'status'
    ]

    available_cols = [col for col in required_cols if col in df.columns]
    df = df[available_cols]

    # Max samples
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    return df


def create_synthetic_data(n_samples: int = 10000,
                          n_departments: int = 10,
                          random_state: int = 42) -> pd.DataFrame:
    """
    Sentetik ticket verisi oluştur (demo/test için)

    🧒 Çocuğa Anlatım:
    Gerçek veri yoksa, yapay veri oluşturuyoruz.
    Bu, modeli test etmek ve geliştirmek için kullanılır.
    Tıpkı pilotların simülatörde uçuş pratiği yapması gibi!
    """
    np.random.seed(random_state)

    departments = [f'Department_{i}' for i in range(n_departments)]
    complaint_types = [
        'Technical Issue', 'Billing Problem', 'Account Access',
        'Product Defect', 'Delivery Issue', 'Refund Request',
        'General Inquiry', 'Complaint', 'Feature Request', 'Bug Report'
    ]

    # Random descriptions
    templates = [
        "I am having {problem} with my {product}. Please help.",
        "Urgent: {product} is not working properly. {problem} occurred.",
        "Need assistance with {problem}. Affecting my {product}.",
        "Customer reporting {problem}. Related to {product} service.",
        "{product} issue: {problem}. Requires immediate attention."
    ]

    problems = ['login error', 'slow performance', 'data loss',
                'payment failure', 'connection issue', 'sync problem']
    products = ['account', 'subscription', 'mobile app',
                'desktop software', 'API service', 'dashboard']

    data = []
    for i in range(n_samples):
        # Random datetime in last 6 months
        created = pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(1, 180))

        # Resolution time (biased by department and time)
        base_hours = np.random.exponential(24)
        if created.dayofweek >= 5:  # Weekend
            base_hours *= 1.5
        if created.hour < 9 or created.hour > 17:  # After hours
            base_hours *= 1.3

        closed = created + pd.Timedelta(hours=base_hours)

        # Generate description
        template = np.random.choice(templates)
        description = template.format(
            problem=np.random.choice(problems),
            product=np.random.choice(products)
        )

        data.append({
            'unique_key': f'TICKET-{i:06d}',
            'created_date': created,
            'closed_date': closed,
            'agency': np.random.choice(departments),
            'complaint_type': np.random.choice(complaint_types),
            'descriptor': description,
            'location_type': np.random.choice(['Online', 'Phone', 'Email', 'Chat']),
            'incident_zip': f'{np.random.randint(10000, 99999)}',
            'status': 'Closed'
        })

    return pd.DataFrame(data)


# =============================================================================
# ANA PIPELINE
# =============================================================================
class DataPipeline:
    """
    Tam Veri İşleme Pipeline'ı

    🧒 Çocuğa Anlatım:
    Tüm temizlik ve hazırlık işlemlerini bir arada yapıyoruz.
    Fabrika gibi: Ham madde girer -> İşlenmiş ürün çıkar

    Adımlar:
    1. Veri yükle
    2. Metin temizle
    3. Tarih özelliklerini çıkar
    4. SLA hedefini hesapla
    5. Kategorik değişkenleri kodla
    6. Sayısal değişkenleri ölçekle
    7. Train/Val/Test'e böl
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.text_preprocessor = TextPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.label_encoder = LabelEncoder()
        self._fitted = False

    def fit_transform(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Veriyi işle ve döndür (eğitim seti için)
        """
        print("🔄 Veri işleme başlıyor...")

        # 1. Metin temizle
        print("   📝 Metin temizleniyor...")
        text_col = self.config.get('text_column', 'descriptor')
        df['processed_text'] = self.text_preprocessor.preprocess_batch(
            df[text_col].fillna('').tolist()
        )

        # 2. Tarih özellikleri
        print("   📅 Tarih özellikleri çıkarılıyor...")
        df = self.feature_engineer.extract_datetime_features(df)

        # 3. SLA hesapla
        print("   ⏱️ SLA hesaplanıyor...")
        df = self.feature_engineer.calculate_sla_target(df)

        # 4. Hedef değişken kodla
        print("   🏢 Hedef değişken kodlanıyor...")
        target_col = self.config.get('target_column', 'agency')
        df[target_col] = df[target_col].fillna('Unknown')
        df['target_encoded'] = self.label_encoder.fit_transform(df[target_col])

        self._fitted = True

        # 5. Özellikleri topla
        print("   ✅ Veri işleme tamamlandı!")

        return {
            'dataframe': df,
            'text_column': 'processed_text',
            'target_column': 'target_encoded',
            'sla_column': 'resolution_hours',
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist()
        }

    def transform(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Veriyi işle (test/inference için)
        """
        if not self._fitted:
            raise ValueError("Pipeline henüz fit edilmedi! Önce fit_transform kullanın.")

        # Aynı işlemler ama fit olmadan
        text_col = self.config.get('text_column', 'descriptor')
        df['processed_text'] = self.text_preprocessor.preprocess_batch(
            df[text_col].fillna('').tolist()
        )

        df = self.feature_engineer.extract_datetime_features(df)
        df = self.feature_engineer.calculate_sla_target(df)

        target_col = self.config.get('target_column', 'agency')
        df[target_col] = df[target_col].fillna('Unknown')

        # Yeni kategorileri 'Unknown' olarak işle
        known_labels = set(self.label_encoder.classes_)
        df[target_col] = df[target_col].apply(
            lambda x: x if x in known_labels else 'Unknown'
        )
        df['target_encoded'] = self.label_encoder.transform(df[target_col])

        return {
            'dataframe': df,
            'text_column': 'processed_text',
            'target_column': 'target_encoded',
            'sla_column': 'resolution_hours'
        }

    def get_label_encoder(self) -> LabelEncoder:
        """Label encoder'ı döndür"""
        return self.label_encoder


# =============================================================================
# TEST
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Data Preprocessing Test")
    print("=" * 60)

    # Sentetik veri oluştur
    print("\n📊 Sentetik veri oluşturuluyor...")
    df = create_synthetic_data(n_samples=1000)
    print(f"   Toplam örnek: {len(df)}")

    # Pipeline test
    print("\n🔧 Pipeline test ediliyor...")
    pipeline = DataPipeline()
    result = pipeline.fit_transform(df)

    print(f"\n📋 Sonuçlar:")
    print(f"   - Sınıf sayısı: {result['num_classes']}")
    print(f"   - Örnek sınıflar: {result['class_names'][:5]}")
    print(f"   - İşlenmiş veri boyutu: {result['dataframe'].shape}")

    # Metin işleme test
    print("\n📝 Metin işleme örneği:")
    sample_text = "URGENT!!! My account is NOT WORKING!!! Please help ASAP!!!"
    preprocessor = TextPreprocessor()
    clean_text = preprocessor.preprocess(sample_text)
    print(f"   Önce: {sample_text}")
    print(f"   Sonra: {clean_text}")

    print("\n✅ Test tamamlandı!")
