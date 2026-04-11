import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Đọc file dữ liệu từ bước trước
df = pd.read_csv('dataset_assignment.csv')

# ==========================================
# 3. XỬ LÝ OUTLIERS & SKEW (Yêu cầu 3)
# ==========================================
print("--- YÊU CẦU 3: XỬ LÝ OUTLIERS ---")

# Tính toán IQR cho cột gia_nha [cite: 131]
Q1 = df['gia_nha'].quantile(0.25)
Q3 = df['gia_nha'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Chiến lược Capping: Giới hạn giá trị trong khoảng an toàn [cite: 132]
df['gia_nha_capped'] = df['gia_nha'].clip(lower=lower_bound, upper=upper_bound)
print(f"Đã xử lý Outlier bằng phương pháp Capping (IQR).")

# ==========================================
# 4. CHUẨN HÓA & BIẾN ĐỔI CATEGORICAL (Yêu cầu 4)
# ==========================================
print("\n--- YÊU CẦU 4: CHUẨN HÓA & ENCODING ---")

# 4.1 Scaling numerical (Z-score) [cite: 134]
scaler_std = StandardScaler()
df['dien_tich_scaled'] = scaler_std.fit_transform(df[['dien_tich']])

# 4.2 Label Encoding cho categorical [cite: 135]
le = LabelEncoder()
df['tinh_trang_encoded'] = le.fit_transform(df['tinh_trang'].astype(str))

# 4.3 Xử lý Text: TF-IDF [cite: 136]
# Tự động tạo danh sách mô tả khớp với số lượng dòng của df (khắc phục lỗi Length mismatch)
sample_descriptions = [
    "Nha dep quan 1 gia re", "Can ho cao cap view song", 
    "Phong tro sinh vien", "Biet thu sang trong", 
    "Nha mat pho kinh doanh"
]
# Hàm này sẽ lặp lại danh sách trên cho đến khi đủ số dòng của df
df['mo_ta'] = [sample_descriptions[i % len(sample_descriptions)] for i in range(len(df))]

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['mo_ta'])
print("Đã thực hiện Scaling và TF-IDF cho văn bản.")

# ==========================================
# 5. PHÁT HIỆN TRÙNG LẶP DỰA TRÊN TEXT (Yêu cầu 5)
# ==========================================
print("\n--- YÊU CẦU 5: PHÁT HIỆN TRÙNG LẶP QUA MÔ TẢ ---")

# Tính độ tương đồng Cosine [cite: 137]
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print("Kết quả kiểm tra độ tương đồng (Text Similarity):")
found_duplicate = False
for i in range(len(cosine_sim)):
    for j in range(i + 1, len(cosine_sim)):
        if cosine_sim[i][j] > 0.9:
            print(f"- Dong {i} va Dong {j} co mo ta giong nhau {cosine_sim[i][j]*100:.1f}%")
            found_duplicate = True

if not found_duplicate:
    print("- Khong phat hien trung lap mo ta.")

# Lưu kết quả
df.to_csv('assignment_stage1_final.csv', index=False)
print("\n--- HOAN THANH GIAI DOAN 1 (YEU CAU 3, 4, 5) ---")