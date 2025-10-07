# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_excel('Veri Seti.xlsx')

turkish_stop_words = [
    "ve", "bir", "bu", "de", "da", "ile", "için", "ise", "ama", "fakat", 
    "çok", "şu", "ki", "ne", "ya", "daha", "mi", "mu", "mü", "o", "onu", 
    "ona", "ben", "sen", "biz", "siz", "onlar", "hep", "her", "hiç", "kim", 
    "neden", "nasıl", "şöyle", "böyle", "yani", "vardır", "yoktur", "bunu", 
    "şimdi", "bazı", "birçok"
]

# Eksik veri kontrolü
print(df.isnull().sum())


df['Ürün Yorumu'] = df['Ürün Yorumu'].str.strip()

# Eksik verileri 'Bilgi Yok' ile doldurma
df = df.fillna('Bilgi Yok')


print(df.head())


user_avg_rating = df.groupby('Kullanıcı Adı')['Puan'].mean().reset_index()
user_avg_rating['Puan'] = user_avg_rating['Puan'].apply(lambda x: round(x * 2) / 2)  # 0.5'li yuvarlama
user_avg_rating.columns = ['Kullanıcı Adı', 'Ortalama Puan']


product_avg_rating = df.groupby('Ürün Adı')['Puan'].mean().reset_index()
product_avg_rating['Puan'] = product_avg_rating['Puan'].apply(lambda x: round(x * 2) / 2)  # 0.5'li yuvarlama
product_avg_rating.columns = ['Ürün Adı', 'Ortalama Puan']


user_product_count = df.groupby('Kullanıcı Adı')['Ürün Adı'].nunique().reset_index()
user_product_count.columns = ['Kullanıcı Adı', 'Satın Alınan Ürün Sayısı']


user_feedback_count = df.groupby('Kullanıcı Adı')['Ürün Yorumu'].count().reset_index()
user_feedback_count.columns = ['Kullanıcı Adı', 'Yorum Sayısı']


product_feedback_count = df.groupby('Ürün Adı')['Ürün Yorumu'].count().reset_index()
product_feedback_count.columns = ['Ürün Adı', 'Yorum Sayısı']

# Bu öznitelikleri ana veri setine birleştirme
df = df.merge(user_avg_rating, on='Kullanıcı Adı', how='left')
df = df.merge(user_product_count, on='Kullanıcı Adı', how='left')
df = df.merge(user_feedback_count, on='Kullanıcı Adı', how='left')
df = df.merge(product_avg_rating, on='Ürün Adı', how='left')
df = df.merge(product_feedback_count, on='Ürün Adı', how='left')


print(df.head())

# Kullanıcı-Ürün Matrisinin oluşturulması
user_item_matrix = df.pivot_table(
    index='Kullanıcı Adı',
    columns='Ürün Adı',
    values='Puan',
    aggfunc='mean'
)


user_item_matrix = user_item_matrix.fillna(0)


print(user_item_matrix.head())



yorumlar = df['Ürün Yorumu']

# TF-IDF vektörleştirme
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,  # En fazla 500 öznitelik al (isteğe bağlı)
    stop_words=turkish_stop_words,  # Türkçe durdurma kelimeleri
    ngram_range=(1, 2)  # Uni-gram ve Bi-gram
)

# TF-IDF matrisini oluşturma
tfidf_matrix = tfidf_vectorizer.fit_transform(yorumlar)

# TF-IDF matrisini DataFrame'e çevirme
tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)


print(tfidf_df.head())



# Örnek kullanıcı-ürün etkileşim verisi (Kullanıcılar, Ürünler ve Puanlar)
data = {
    'Kullanıcı Adı': ['Kullanıcı1', 'Kullanıcı2', 'Kullanıcı3', 'Kullanıcı4', 'Kullanıcı5'],
    'Ürün1': [5, 4, 0, 2, 1],
    'Ürün2': [3, 0, 4, 1, 5],
    'Ürün3': [4, 5, 3, 4, 0],
    'Ürün4': [0, 3, 4, 2, 5],
    'Ürün5': [2, 4, 5, 0, 4]
}  
    
df = pd.DataFrame(data)


df_user_item = df.drop(columns='Kullanıcı Adı')

# Cosine Benzerliğini hesaplıyoruz
cosine_sim = cosine_similarity(df_user_item)

# Benzerlik matrisini DataFrame'e dönüştürüyoruz
cosine_sim_df = pd.DataFrame(cosine_sim, index=df['Kullanıcı Adı'], columns=df['Kullanıcı Adı'])


print("Kullanıcı Benzerlik Matrisi:")
print(cosine_sim_df)


data = {
    'Kullanıcı Adı': ['Eda Kaya', 'Cengiz Yıldız', 'Esra Güven', 'Gökhan Çetin', 'Elif Demir', 'Barış Kılıç'],
    'Ürün Adı': ['Çamaşır Makinesi', 'Elektrikli Süpürge', 'Seramik Vazo', 'Akıllı Saat', 'Kitap Seti', 'Duvar Boyası'],
    'Puan': [2.5, 4, 4.5, 3, 5, 3.5]
}

df = pd.DataFrame(data)


user_product_matrix = df.pivot_table(index='Kullanıcı Adı', columns='Ürün Adı', values='Puan')


similarity_matrix = cosine_similarity(user_product_matrix.fillna(0))

# Benzerlik matrisi
similarity_df = pd.DataFrame(similarity_matrix, index=user_product_matrix.index, columns=user_product_matrix.index)

# Kullanıcıya öneri yapmak için fonksiyon
def recommend_products(user, user_product_matrix, similarity_df, top_n=2):
    # Kullanıcının puanlamadığı ürünleri bul
    user_ratings = user_product_matrix.loc[user]
    unrated_products = user_ratings[user_ratings.isna()].index.tolist()

    # Kullanıcının benzerliğini hesapla
    similar_users = similarity_df[user].sort_values(ascending=False).index[1:]

    # Ürün önerilerini hesaplamak için benzer kullanıcıların puanlarını kullan
    recommendations = {}
    for product in unrated_products:
        weighted_sum = 0
        similarity_sum = 0
        for similar_user in similar_users:
            if not np.isnan(user_product_matrix.loc[similar_user, product]):
                weighted_sum += similarity_df[user][similar_user] * user_product_matrix.loc[similar_user, product]
                similarity_sum += similarity_df[user][similar_user]
        if similarity_sum != 0:
            recommendations[product] = weighted_sum / similarity_sum

    # Önerileri sıralayıp geri döndür
    recommended_products = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return recommended_products[:top_n]


recommended = recommend_products('Eda Kaya', user_product_matrix, similarity_df)
print("Eda Kaya için önerilen ürünler:")
for product, score in recommended:
    print(f"{product}: {score:.2f}")
    
  
data = {
    'Kullanıcı Adı': ['Eda Kaya', 'Cengiz Yıldız', 'Esra Güven', 'Gökhan Çetin', 'Elif Demir', 'Barış Kılıç'],
    'Ürün Adı': ['Çamaşır Makinesi', 'Elektrikli Süpürge', 'Seramik Vazo', 'Akıllı Saat', 'Kitap Seti', 'Duvar Boyası'],
    'Puan': [2.5, 4, 4.5, 3, 5, 3.5]
}


df = pd.DataFrame(data)



# Label encoding (Kategorik verileri sayısal verilere dönüştürme)
le_user = LabelEncoder()
df['Kullanıcı Adı Encoded'] = le_user.fit_transform(df['Kullanıcı Adı'])

le_product = LabelEncoder()
df['Ürün Adı Encoded'] = le_product.fit_transform(df['Ürün Adı'])

# Alışverişi yapıp yapmama durumunu 0 (yapmadı) ve 1 (yaptı) olarak işaretlenecek
# Puanı 4 ve üstü olanlar alışverişi yapmış kabul edilecektir
df['Alışveriş'] = (df['Puan'] >= 4).astype(int)


X = df[['Kullanıcı Adı Encoded', 'Ürün Adı Encoded', 'Puan']]
y = df['Alışveriş']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Logistic Regression modeli
logreg = LogisticRegression()
logreg.fit(X_train, y_train)

# Random Forest modeli
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Modellerin doğruluk oranlarını değerlendirelim
logreg_pred = logreg.predict(X_test)
rf_pred = rf.predict(X_test)

logreg_accuracy = accuracy_score(y_test, logreg_pred)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"Logistic Regression Doğruluk: {logreg_accuracy:.2f}")
print(f"Random Forest Doğruluk: {rf_accuracy:.2f}")

# Yeni ürün önerisi (örnek olarak, Eda Kaya için)
new_user = le_user.transform(['Eda Kaya'])[0]
new_product = le_product.transform(['Akıllı Saat'])[0]
new_score = 3

# Logistic Regression ile tahmin
logreg_prob = logreg.predict_proba([[new_user, new_product, new_score]])[0][1]
print(f"Logistic Regression - Akıllı Saat'i satın alma olasılığı: {logreg_prob:.2f}")

# Random Forest ile tahmin
rf_prob = rf.predict_proba([[new_user, new_product, new_score]])[0][1]
print(f"Random Forest - Akıllı Saat'i satın alma olasılığı: {rf_prob:.2f}")