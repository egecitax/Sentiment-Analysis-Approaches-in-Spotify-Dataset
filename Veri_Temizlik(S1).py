import pandas as pd           # Veri işleme
import langid                 # Dil tespiti
import numpy as np            # Sayısal işlemler
import re                     # Regex ile metin temizleme
import matplotlib.pyplot as plt  # (İsteğe bağlı) Görselleştirme için

# Fonksiyon: İlk 20 kelimeye göre hızlı dil tespiti yapar
def detect_fast(text):
    short = ' '.join(str(text).split()[:20])
    return langid.classify(short)[0]

# Veri kümesinin yüklenmesi
soal = pd.read_csv("")

# Eksik verilerin ve tekrar eden şarkı sözlerinin kaldırılması
soal = soal.dropna(subset=[
    'lyrics', 'danceability', 'energy', 'loudness', 'mode',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
])
soal = soal.drop_duplicates(subset=['lyrics'])

# Şarkı sözlerinde temel temizlik işlemleri
soal['lyrics'] = soal['lyrics'].replace(r"[\n\t\r]", " ", regex=True)
soal['lyrics'] = soal['lyrics'].replace(r"\[Verse\]|\[Chorus\]|\[Bridge\]", " ", regex=True)
soal['lyrics'] = soal['lyrics'].astype(str).str.lower()

# Mood sütunu oluşturuluyor
soal['mood'] = ''

# Audio özelliklerine göre mood (duygu) etiketleme
soal.loc[(soal['valence'] >= 0.6) & (soal['energy'] >= 0.6), 'mood'] = 'happy'
soal.loc[(soal['valence'] <= 0.4) & (soal['energy'] <= 0.4), 'mood'] = 'sad'
soal.loc[(soal['valence'] < 0.5) & (soal['energy'] >= 0.7), 'mood'] = 'angry'
soal.loc[(soal['valence'] >= 0.6) & (soal['energy'] < 0.4), 'mood'] = 'calm'
soal.loc[
    (soal['valence'] >= 0.45) & (soal['valence'] <= 0.55) &
    (soal['energy'] >= 0.45) & (soal['energy'] <= 0.55),
    'mood'
] = 'neutral'

# Neutral mood'lu şarkıların bir kısmını örnekleme (isteğe bağlı görselleştirme)
neutral = soal[soal['mood'] == 'neutral']

# (İsteğe bağlı görselleştirme kodu)
# plt.scatter(neutral['valence'], neutral['energy'])
# plt.show()

# Şarkı sözleri çok kısa olanlar elenir (20 kelimeden azsa çıkar)
soal['word_count'] = soal['lyrics'].astype(str).str.count(r'\b\w+\b')
soal = soal[soal['word_count'] >= 20]

# Dil tespiti yapılır (sadece İngilizce şarkılar tutulur)
soal['language'] = soal['lyrics'].astype(str).apply(detect_fast)
soal = soal[soal['language'] == 'en']

# İndeks sıfırlanır
soal = soal.reset_index(drop=True)

# Temizlenmiş veri dışa aktarılır
soal.to_csv("cleaned2.csv", index=False)
