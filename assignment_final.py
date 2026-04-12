import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ==========================================
# GIAI ĐOẠN 1: KHÁM PHÁ & LÀM SẠCH DỮ LIỆU
# ==========================================
def giai_doan_1(df):
    print("--- Giai đoạn 1: Cleaning & Exploration ---")
    
    # 1. Xử lý lỗi logic (Giá âm, số phòng = 0)
    df = df[(df['price'] > 0) & (df['rooms'] > 0)]
    
    # 2. Điền giá trị thiếu
    df['area'] = df['area'].fillna(df['area'].median())
    df['condition'] = df['condition'].fillna(df['condition'].mode()[0])
    
    # 3. Xử lý Outliers bằng Capping (IQR)
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df['price'] = df['price'].clip(lower=lower_bound, upper=upper_bound)
    
    # Trực quan hóa cơ bản
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.histplot(df['price'], kde=True)
    plt.title("Phân phối giá nhà (Capped)")
    
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['price'])
    plt.title("Boxplot phát hiện Outlier")
    plt.show()
    
    return df

# ==========================================
# GIAI ĐOẠN 2: FEATURE ENGINEERING & PIPELINE
# ==========================================
def giai_doan_2(df):
    print("\n--- Giai đoạn 2: Feature Engineering ---")
    
    # 1. Biến đổi Skewness (Yeo-Johnson)
    pt = PowerTransformer(method='yeo-johnson')
    df['area_transformed'] = pt.fit_transform(df[['area']])
    
    # 2. Tạo feature từ Text (TF-IDF)
    tfidf = TfidfVectorizer(max_features=10)
    text_features = tfidf.fit_transform(df['description'].fillna('')).toarray()
    
    # 3. Tạo Feature mới: Price per m2
    df['price_per_m2'] = df['price'] / df['area']
    
    # 4. Encoding Categorical
    le = LabelEncoder()
    df['location_encoded'] = le.fit_transform(df['location'])
    
    return df, text_features

# ==========================================
# GIAI ĐOẠN 3: MÔ HÌNH DỰ BÁO
# ==========================================
def giai_doan_3(df, text_features):
    print("\n--- Giai đoạn 3: Training Model ---")
    
    # Kết hợp các cột số và các cột text đã biến đổi
    X_numeric = df[['area_transformed', 'rooms', 'location_encoded']].values
    X = np.hstack([X_numeric, text_features])
    y = df['price']
    
    # Train/Test split 70/30
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Huấn luyện Random Forest
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Đánh giá
    y_pred = model.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")
    
    return model

# ==========================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    # 1. Tạo dữ liệu giả lập để chạy (Vì chưa có file thực tế)
    data = {
        'price': [2000, 2500, 1800, 5000, 15000, 2200, 3100, 4500, 2700, 3300],
        'area': [50, 65, 40, 100, 250, 55, 70, 95, 60, 80],
        'rooms': [2, 3, 1, 4, 6, 2, 3, 4, 2, 3],
        'location': ['Q1', 'Q3', 'Q7', 'Q1', 'Q2', 'Q7', 'Q3', 'Q1', 'Q2', 'Q3'],
        'description': ['Nhà đẹp gần chợ', 'Chính chủ giá rẻ', 'Khu an ninh', 'Biệt thự sang trọng', 
                        'Lâu đài phố', 'Căn hộ mini', 'Gần trường học', 'Mặt tiền rộng', 'Hẻm xe hơi', 'View công viên'],
        'condition': ['Mới', 'Cũ', 'Mới', 'Mới', 'Cũ', 'Cũ', 'Mới', 'Mới', 'Mới', 'Cũ']
    }
    df_raw = pd.DataFrame(data)
    
    # Thực hiện các giai đoạn
    df_step1 = giai_doan_1(df_raw)
    df_step2, text_feats = giai_doan_2(df_step1)
    final_model = giai_doan_3(df_step2, text_feats)
    
    print("\n[SUCCESS] Đã hoàn thành Pipeline Assignment!")