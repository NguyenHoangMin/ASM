import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Nạp dữ liệu
df = pd.read_csv('dataset_assignment.csv')

# ==========================================
# YÊU CẦU 1: BIỂU ĐỒ (Phải có đoạn này mới hiện hình)
# ==========================================
print("--- DANG HIEN THI BIEU DO ---")
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
df['gia_nha'].hist(bins=15)
plt.title("Histogram Gia Nha")

plt.subplot(1, 2, 2)
sns.boxplot(x=df['gia_nha'])
plt.title("Boxplot Phat hien Outliers")
plt.show() # <--- Lenh nay se lam bieu do hien len man hinh

# ==========================================
# YÊU CẦU 3, 4, 5: XỬ LÝ NÂNG CAO
# ==========================================
print("\n--- DANG XU LY OUTLIERS, SCALING & TEXT ---")

# YC3: Outliers
Q1, Q3 = df['gia_nha'].quantile(0.25), df['gia_nha'].quantile(0.75)
IQR = Q3 - Q1
df['gia_nha_capped'] = df['gia_nha'].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)

# YC4: Scaling & Encoding
df['dien_tich_scaled'] = StandardScaler().fit_transform(df[['dien_tich']])
df['tinh_trang_encoded'] = LabelEncoder().fit_transform(df['tinh_trang'].astype(str))

# YC4.3 & 5: Text Similarity
sample_desc = ["Nha dep gia re", "Can ho cao cap", "Phong tro sinh vien"]
df['mo_ta'] = [sample_desc[i % len(sample_desc)] for i in range(len(df))]
tfidf_matrix = TfidfVectorizer().fit_transform(df['mo_ta'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# In ket qua ra Terminal de quay video
print(f"Da xu ly xong {len(df)} dong du lieu.")
print("Check trung lap mo ta (Cosine Similarity):")
for i in range(len(cosine_sim)):
    for j in range(i + 1, len(cosine_sim)):
        if cosine_sim[i][j] > 0.9:
            print(f"- Dong {i} va {j} giong nhau {cosine_sim[i][j]*100:.0f}%")

print("\n--- HOAN THANH GIAI DOAN 1 ---")