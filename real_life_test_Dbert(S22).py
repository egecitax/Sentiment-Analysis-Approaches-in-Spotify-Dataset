# 📦 Gerekli kütüphaneler
import numpy as np
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import joblib
import random

# 🖥️ Kullanılacak cihaz: GPU varsa kullan, yoksa CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)


# 🧠 Eğitimdeki ile aynı model sınıfı tanımlanıyor
class MultiModalClassifier(nn.Module):
    def __init__(self, audio_dim, num_classes):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.audio_dense = nn.Sequential(
            nn.Linear(audio_dim, 64),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(768 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask, audio_features):
        # BERT'ten metin temsili (CLS token) alınır
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = bert_output.last_hidden_state[:, 0]

        # Audio vektörü bir dense katmandan geçirilir
        audio_out = self.audio_dense(audio_features)

        # Text ve audio temsilcileri birleştirilip sınıflandırıcıya verilir
        combined = torch.cat((pooled_output, audio_out), dim=1)
        return self.classifier(combined)


# 🧪 Sentetik örnek üretici
def generate_synthetic_sample():
    # Örnek cümlelerden rastgele biri seçilir
    sample_lyrics = [
        "I feel the rhythm in my soul, dancing through the night",
        "Everything feels broken, nothing makes me smile anymore",
        "Sun is shining and I can't stop smiling today",
        "My mind is calm like a silent lake",
        "The anger boils inside, I can't keep it in"
    ]
    lyrics = random.choice(sample_lyrics)

    # Audio özellikleri gerçekçi aralıklarda rastgele üretilir
    audio_features = np.array([
        round(random.uniform(0.3, 0.9), 3),  # danceability
        round(random.uniform(0.3, 0.9), 3),  # energy
        round(random.uniform(0.1, 0.9), 3),  # valence
        round(random.uniform(60, 160), 2),  # tempo
        round(random.uniform(-20, 0), 2),  # loudness
        round(random.uniform(0.02, 0.5), 3),  # speechiness
        round(random.uniform(0.01, 0.9), 3),  # acousticness
        round(random.uniform(0.0, 1.0), 3),  # instrumentalness
        round(random.uniform(0.0, 1.0), 3)  # liveness
    ]).astype(np.float32)

    return lyrics, audio_features


# 🔄 Model bileşenlerinin yüklenmesi
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
le: LabelEncoder = joblib.load("label_encoder.pkl")
num_classes = len(le.classes_)
audio_dim = 9

# Eğitilmiş model dosyasını yükle
model = MultiModalClassifier(audio_dim=audio_dim, num_classes=num_classes)
model.load_state_dict(torch.load("distilbert_audio_fusion_model.pt"))
model.to(device)
model.eval()  # Model değerlendirme moduna alınır

# 🔍 150 sentetik örnek üzerinden test yapılır
predictions = []

for _ in range(150):
    # Her örnek için lyrics ve audio üretilir
    lyrics, audio = generate_synthetic_sample()

    # Metin tokenizer ile dönüştürülür
    encoded = tokenizer(
        lyrics,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )

    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    audio_tensor = torch.tensor(audio).unsqueeze(0).to(device)

    # Model ile tahmin yapılır
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask, audio_features=audio_tensor)
        pred = torch.argmax(output, dim=1).item()
        predictions.append(pred)

# 📊 Sınıf bazlı tahmin sayısı
class_counts = Counter(predictions)
print("🎯 Tahmin edilen sınıf dağılımı:")
for class_idx, count in sorted(class_counts.items()):
    print(f"{le.classes_[class_idx]}: {count}")
