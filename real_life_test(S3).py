import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from scipy.sparse import hstack
import matplotlib.pyplot as plt
from collections import Counter
import random

# 🎯 1. Mood etiketleme kuralları (sentetik veri için)
def label_mood(row):
    v, e = row['valence'], row['energy']
    if v >= 0.7 and e >= 0.7:
        return 'happy'
    elif v <= 0.3 and e <= 0.3:
        return 'sad'
    elif v < 0.35 and e >= 0.75:
        return 'angry'
    elif v >= 0.7 and e < 0.3:
        return 'calm'
    elif 0.45 <= v <= 0.55 and 0.45 <= e <= 0.55:
        return 'neutral'
    else:
        return np.nan

# 🎯 2. Sentetik audio feature üretimi
def generate_realistic_audio_sample(n):
    df = pd.DataFrame({
        "danceability": np.round(np.random.uniform(0.3, 0.95, n), 3),
        "energy": np.round(np.random.uniform(0.2, 0.95, n), 3),
        "valence": np.round(np.random.uniform(0.1, 0.95, n), 3),
        "tempo": np.round(np.random.uniform(60, 180, n), 2),
        "loudness": np.round(np.random.uniform(-60, -3, n), 2),
        "speechiness": np.round(np.random.uniform(0.02, 0.5, n), 3),
        "acousticness": np.round(np.random.uniform(0.0, 1.0, n), 3),
        "instrumentalness": np.round(np.random.uniform(0.0, 1.0, n), 3),
        "liveness": np.round(np.random.uniform(0.1, 0.9, n), 3)
    })
    df['mood'] = df.apply(label_mood, axis=1)
    return df.dropna().reset_index(drop=True)

# 🎯 3. Lyrics üretimi
def generate_realistic_lyrics_samples(n, vocab, sentence_len=30):
    return [" ".join(np.random.choice(vocab, size=sentence_len)) for _ in range(n)]

# 🔄 4. Model bileşenlerini yükle
vectorizer = joblib.load("tfidf_vectorizer.joblib")
scaler = joblib.load("spoti_scaler.joblib")
clf = joblib.load("spoti_lr.joblib")
le = joblib.load("label_encoder.joblib")

# 📦 5. Vocab
vocab = vectorizer.get_feature_names_out()

# 📈 6. Sentetik veri üret
num_samples = 3000
audio_df = generate_realistic_audio_sample(num_samples)
audio_df['lyrics'] = generate_realistic_lyrics_samples(len(audio_df), vocab)

# ✏️ 7. Label encoding
audio_df = shuffle(audio_df, random_state=42)
y_true = le.transform(audio_df['mood'])

# 🛠️ 8. Özellikleri dönüştür
X_audio = scaler.transform(audio_df[['danceability', 'energy', 'valence', 'tempo', 'loudness',
                                     'speechiness', 'acousticness', 'instrumentalness', 'liveness']])
X_lyrics = vectorizer.transform(audio_df['lyrics'])
X = hstack([X_lyrics, X_audio])

# 🔮 9. Tahmin ve değerlendirme
y_pred = clf.predict(X)
print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(le.inverse_transform(y_true), le.inverse_transform(y_pred)))

classes = list(le.classes_)

# 🎯 10. Confusion Matrix
cm = confusion_matrix(le.inverse_transform(y_true), le.inverse_transform(y_pred), labels=le.classes_)
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix (Sentetik Veri)")
plt.xticks(ticks=list(range(len(le.classes_))), labels=list(le.classes_), rotation=45)
plt.yticks(ticks=list(range(len(le.classes_))), labels=list(le.classes_), rotation=45)
plt.colorbar()
plt.tight_layout()
plt.show()
