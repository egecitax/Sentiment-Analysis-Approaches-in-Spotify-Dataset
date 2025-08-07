# Gerekli kütüphanelerin yüklenmesi
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from transformers import DistilBertTokenizer, DistilBertModel
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib
import matplotlib.pyplot as plt
import torch.nn.functional as F

# GPU varsa onu, yoksa CPU'yu seç
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# Temizlenmiş veri setini oku ve işlenmeye hazır hale getir
df = pd.read_csv("cleaned2.csv")
df.dropna(inplace=True)
df.reset_index(inplace=True)

# Sayısal audio özelliklerini tensöre çevir ve cihaza al
audio_features = ['danceability', 'energy', 'valence', 'tempo', 'loudness',
                  'speechiness', 'acousticness', 'instrumentalness', 'liveness']
X_audio = torch.tensor(df[audio_features].values, dtype=torch.float32).to(device)

# Etiketleri sayısallaştır ve tensöre çevir
le = LabelEncoder()
y = torch.tensor(le.fit_transform(df['mood']), dtype=torch.long).to(device)

# DistilBERT tokenizer'ı yükle
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
lyrics_list = df['lyrics'].astype(str).tolist()

# Şarkı sözlerini tokenize et (input_id + attention_mask)
input_ids_list = []
attention_mask_list = []
print(">>> Tokenizasyon başlıyor...")
for text in tqdm(lyrics_list):
    encoded = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=64,
        return_tensors='pt'
    )
    input_ids_list.append(encoded['input_ids'])
    attention_mask_list.append(encoded['attention_mask'])

# Tokenleri birleştir ve cihaza gönder
input_ids = torch.cat(input_ids_list, dim=0).to(device)
attention_mask = torch.cat(attention_mask_list, dim=0).to(device)
print("✅ Tokenizasyon tamamlandı.")

# Eğitim ve doğrulama verisine böl
X_audio_train, X_audio_val, y_train, y_val, input_ids_train, input_ids_val, attention_mask_train, attention_mask_val = train_test_split(
    X_audio, y, input_ids, attention_mask, test_size=0.2, random_state=42
)

# Dataset sınıfı (modelin inputunu oluşturmak için)
class LyricsAudioDataset(Dataset):
    def __init__(self, input_ids, attention_mask, audio_features, labels):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.audio_feature = audio_features
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'audio': self.audio_feature[idx],
            'label': self.labels[idx]
        }

# Multimodal sınıflandırma modeli (DistilBERT + audio dense layer)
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
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = bert_output.last_hidden_state[:, 0]  # CLS token
        audio_out = self.audio_dense(audio_features)
        combined = torch.cat((pooled_output, audio_out), dim=1)
        return self.classifier(combined)

# Dataset ve Dataloader’lar
train_dataset = LyricsAudioDataset(input_ids_train, attention_mask_train, X_audio_train, y_train)
val_dataset = LyricsAudioDataset(input_ids_val, attention_mask_val, X_audio_val, y_val)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Model nesnesi
audio_dim = X_audio.shape[1]
num_classes = len(le.classes_)
model = MultiModalClassifier(audio_dim=audio_dim, num_classes=num_classes).to(device)

# Eğitim fonksiyonu
def train(model, train_loader, val_loader, epochs=5, lr=2e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_train, total_train = 0, 0
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            audio = batch['audio'].to(device)
            labels = batch['label'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, audio_features=audio)
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)
            if batch_idx % 200 == 0:
                print(f"[Epoch {epoch+1}] Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
        avg_loss = total_loss / len(train_loader)
        train_acc = correct_train / total_train
        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)
        print(f">>> Epoch {epoch+1} | Avg Train Loss: {avg_loss:.4f} | ✅ Train Accuracy: {train_acc:.4f}")
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                audio = batch['audio'].to(device)
                labels = batch['label'].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, audio_features=audio)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total
        val_accuracies.append(val_acc)
        print(f"✅ Validation Accuracy: {val_acc:.4f}")
    return train_losses, train_accuracies, val_accuracies

# Modeli eğit
train_losses, train_accuracies, val_accuracies = train(model, train_loader, val_loader, epochs=5, lr=2e-5)

# Eğitilen model ve encoder kaydedilir
torch.save(model.state_dict(), "distilbert_audio_fusion_model.pt")
joblib.dump(le, "label_encoder.pkl")

# Eğitim sürecini görselleştir
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, marker='o', label='Train Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss per Epoch")
plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, marker='^', label='Train Accuracy')
plt.plot(val_accuracies, marker='s', label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy per Epoch")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_metrics.png")
plt.show()
