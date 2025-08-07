# 🎧 Mood Classification with Lyrics and Audio Features

This is an experimental project exploring **multimodal emotion classification** using **Spotify song lyrics** and **audio features**. Various machine learning and deep learning models were tested, with a focus on fusing textual and numerical data sources.

---

## 📁 Project Structure

Spotify/
├── cleaned2.csv
├── DistilBERT_train_(S21).py
├── label_encoder.joblib
├── label_encoder.pkl
├── Lojistik_Regresyon(S2).py
├── real_life_test(S3).py
├── real_life_test_Dbert(S22).py
├── spoti_lr.joblib
├── spoti_scaler.joblib
├── test_file.py
├── tf-idf.py
├── tfidf_vectorizer.joblib
└── Veri_Temizlik(S1).py

## 📊 Datasets

- `cleaned2.csv`: Preprocessed datasets with lyrics and audio features.
---

## 🔍 Models

### 1. **TF-IDF + Logistic Regression**
- Extracts textual features from lyrics using TF-IDF.
- Trains a logistic regression classifier.
- Code: `tf-idf.py`, `Lojistik_Regresyon(S2).py`

### 2. **Bi-LSTM + Audio Features** (❌ Discarded)
- Lyrics embedded & passed through Bi-LSTM.
- Audio features passed through Dense layers.
- Performance was unsatisfactory and model discarded.
- Code: `real_life_R2.py`, `real_life_test(S3).py`

### 3. **DistilBERT + Audio Fusion** ✅
- Lyrics processed with pretrained DistilBERT.
- Audio features fed into auxiliary network.
- Fusion layer combines text/audio before classification.
- Best performing model.
- Code: `DistilBERT_train_(S21).py`, `real_life_test_Dbert(S22).py`
- Model saved as: `distilbert_audio_fusion_model.pt`

---

## 📈 Performance

### DistilBERT + Audio Fusion:
- ✅ Validation Accuracy: ~70.6%
- 📉 Training Loss and Accuracy:
  
  ![Training Metrics](training_metrics.png)

---

## 🧪 Real-life Testing

Tested with realistic and augmented datasets using:
- `real_life_test_Dbert(S22).py`

---
