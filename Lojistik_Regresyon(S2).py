# Gerekli kütüphanelerin yüklenmesi
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, label_binarize, StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.sparse import hstack, csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np

# Sayısal özelliklerin normalize edilmesi için scaler
scaler = StandardScaler()

# Duygu etiketlerini sayıya çevirmek için label encoder
le = LabelEncoder()

# Lojistik regresyon modeli, solver olarak 'saga' çok büyük sparse matrisler için uygundur
clf = LogisticRegression(max_iter=1000, solver='saga')

# Temizlenmiş ve etiketlenmiş verinin yüklenmesi
df = pd.read_csv("cleaned2.csv")

# Etiketi olmayan satırların çıkarılması (önlem amaçlı)
df.dropna(subset=['mood'], inplace=True)

# mood sütunu sayısal etiketlere çevrilir
y = le.fit_transform(df['mood'])

# Şarkı sözlerinin TF-IDF ile vektörleştirilmesi
vectorizer = TfidfVectorizer(max_features=20000, stop_words='english', lowercase=True)
lyrics_vector = vectorizer.fit_transform(df['lyrics'])

# Sınıf bilgileri
n_classes = len(le.classes_)
classes = list(range(n_classes))
class_names = le.classes_

# Sayısal audio özelliklerinin alınması ve ölçeklenmesi
audio = df[['danceability', 'energy', 'valence', 'tempo', 'loudness',
            'speechiness', 'acousticness', 'instrumentalness', 'liveness']]
X_audio = scaler.fit_transform(audio)

# Metin ve sayısal verilerin birleştirilmesi (sparse matris olarak)
X_combined = csr_matrix(hstack([lyrics_vector, X_audio]))

# Stratified K-Fold ile 5 katlı çapraz doğrulama yapılır
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accuracies = []  # Her fold'un accuracy değerini saklamak için
fold = 1         # Fold numarası

for train_index, test_index in skf.split(X_combined, y):
    print(f"\nFold {fold}")

    # Eğitim ve test setlerinin oluşturulması
    X_train, X_test = X_combined[train_index], X_combined[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Model eğitimi
    clf.fit(X_train, y_train)

    # Tahmin yapılması
    y_pred = clf.predict(X_test)

    # ROC curve için: etiketleri one-hot'a çevirme ve karar skorlarını alma
    y_test_bin = label_binarize(y_test, classes=classes)
    y_score = clf.decision_function(X_test)

    # Her sınıf için ROC Curve hesaplama
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # ROC Eğrisi çizimi
    plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f"{le.classes_[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f'Multi-Class ROC Curve (Fold {fold})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Accuracy ve sınıflandırma raporu
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    # Confusion Matrix çizimi
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f'Confusion Matrix (Fold {fold})')
    plt.tight_layout()
    plt.show()

    # Fold accuracy'sini listeye ekle
    accuracies.append(acc)
    fold += 1

# Tüm fold'ların ortalama doğruluk değeri
print(f"\nOrtalama Accuracy (5-Fold): {np.mean(accuracies):.4f}")

# Son modeli, TF-IDF vektörleyiciyi ve scaler'ı kaydet
joblib.dump(clf, 'spoti_lr.joblib')
joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
joblib.dump(scaler, 'spoti_scaler.joblib')
