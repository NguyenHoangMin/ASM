import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 0. TỰ ĐỘNG TẠO DỮ LIỆU GIẢ LẬP (ĐÃ XONG - KHÔNG CẦN CHẠY LẠI)
# ==========================================
# Nếu bạn muốn tạo lại file mới thì hãy bỏ dấu # ở các dòng dưới
"""
data = {
    'gia_nha': [2500, 3800, 1200, -100, 4500, np.nan, 2800, 3200, 2500, 9000, 15000, 2100],
    'dien_tich': [50, 75, 40, 60, 110, 85, np.nan, 90, 50, 300, 450, 55],
    'so_phong': [2, 3, 1, 2, 4, 3, 2, 0, 2, 6, 8, 2],
    'vi_tri': ['Quan 1', 'Quan 3', 'Quan 1', 'Quan 7', 'Quan 1', 'Quan 10', 'Quan 3', np.nan, 'Quan 1', 'Quan 2', 'Quan 1', 'Quan 3'],
    'tinh_trang': ['Moi', 'Cu', 'Moi', 'Moi', 'Cu', 'Moi', np.nan, 'Cu', 'Moi', 'Moi', 'Moi', 'Cu']
}
df_raw = pd.DataFrame(data)
df_raw.to_csv('dataset_assignment.csv', index=False)
print("--- ĐÃ CÓ FILE DỮ LIỆU dataset_assignment.csv ---\n")
"""

# ==========================================
# 1. KHÁM PHÁ DỮ LIỆU ĐA DẠNG (Yêu cầu 1)
# ==========================================
# Bước này luôn phải chạy để nạp dữ liệu vào Python
df = pd.read_csv('dataset_assignment.csv')

print("--- YÊU CẦU 1: KHÁM PHÁ DỮ LIỆU ---")
print("\nThống kê tổng quan:\n", df.describe())
print("\nGiá trị thiếu mỗi cột:\n", df.isnull().sum())

# Vẽ biểu đồ phân phối
df.hist(bins=15, figsize=(10, 6))
plt.suptitle("Phân phối các cột số (Trước khi làm sạch)")
plt.show()

# Boxplot để thấy Outliers
plt.figure(figsize=(8, 4))
sns.boxplot(x=df['gia_nha'])
plt.title("Phát hiện Outliers trong Giá nhà")
plt.show()

input("\nNhấn Enter để thực hiện Yêu cầu 2: Làm sạch dữ liệu...")

# ==========================================
# 2. XỬ LÝ DỮ LIỆU BẨN (Yêu cầu 2)
# ==========================================
print("\n--- YÊU CẦU 2: XỬ LÝ DỮ LIỆU BẨN ---")

# 2.1 Điền giá trị thiếu (Missing values)
df['gia_nha'] = df['gia_nha'].fillna(df['gia_nha'].median())
df['dien_tich'] = df['dien_tich'].fillna(df['dien_tich'].median())
df['vi_tri'] = df['vi_tri'].fillna(df['vi_tri'].mode()[0])
df['tinh_trang'] = df['tinh_trang'].fillna(df['tinh_trang'].mode()[0])

# 2.2 Xử lý dữ liệu không hợp lệ (Giá <= 0 hoặc Số phòng <= 0)
df = df[(df['gia_nha'] > 0) & (df['so_phong'] > 0)]

# 2.3 Loại bỏ trùng lặp
df = df.drop_duplicates()

print("\nKết quả sau khi làm sạch:")
print(f"- Số dòng còn lại: {len(df)}")
print("- Kiểm tra lại giá trị thiếu:\n", df.isnull().sum())

print("\n--- ĐÃ HOÀN THÀNH GIAI ĐOẠN 1 (PHẦN 1, 2) ---")