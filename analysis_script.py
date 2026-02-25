import pandas as pd
from datetime import timedelta
from mlxtend.frequent_patterns import apriori, association_rules
import re
import numpy as np

# --- CẤU HÌNH ---
INPUT_FILE_NAME = 'data_cleaned.csv'
TOP_N_PRODUCTS = 200  # Giới hạn MBA chỉ trên 200 sản phẩm phổ biến nhất

def clean_description(desc):
    """
    Chuẩn hóa Description (Mô tả sản phẩm) để phân tích tốt hơn.
    """
    if isinstance(desc, str):
        desc = desc.upper()
        desc = desc.strip()
        # Loại bỏ các ký tự đặc biệt, chỉ giữ chữ cái, số, và dấu cách
        desc = re.sub(r'[^\w\s\-\/]', '', desc)
        desc = re.sub(r'\s+', ' ', desc)
    return desc

def get_month(x):
    return x.to_period('M')

def run_all_analysis(input_file):
    """
    Thực hiện 3 phân tích chính: RFM, MBA, và Cohort Analysis.
    """
    print(f"Bắt đầu phân tích trên tệp: {input_file}")
    
    try:
        df = pd.read_csv(input_file)
        # Tính Revenue và chuyển đổi ngày tháng
        df['Revenue'] = df['Quantity'] * df['UnitPrice']
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df['Description'] = df['Description'].apply(clean_description)
        print("Đã tải và tiền xử lý dữ liệu sạch thành công.")
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy tệp '{input_file}'. Vui lòng chạy lại script preprocessing.py trước.")
        return
    
    # Lọc dữ liệu cần thiết cho RFM (cần CustomerID, InvoiceDate, InvoiceNo, Revenue)
    rfm_df = df.dropna(subset=['CustomerID']).copy()

    # ----------------- 1. PHÂN TÍCH RFM -----------------
    
    print("\n--- 1. BẮT ĐẦU PHÂN TÍCH RFM ---")
    
    # 1.1 Tính toán R, F, M
    SNAPSHOT_DATE = rfm_df['InvoiceDate'].max() + timedelta(days=1)

    rfm_table = rfm_df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (SNAPSHOT_DATE - x.max()).days,  # Recency (Ngày)
        'InvoiceNo': 'nunique',  # Frequency (Số lần mua)
        'Revenue': 'sum'  # Monetary (Tổng tiền)
    }).reset_index().rename(columns={'InvoiceDate': 'Recency', 'InvoiceNo': 'Frequency', 'Revenue': 'Monetary'})

    # 1.2 Gán điểm R, F, M (Sử dụng Quartiles)
    # R: Càng thấp càng tốt -> Đảo ngược điểm (4 là tốt nhất)
    r_labels = range(4, 0, -1)
    r_quartiles = rfm_table['Recency'].quantile(q=[0.25, 0.5, 0.75])
    rfm_table['R_Score'] = pd.cut(rfm_table['Recency'], bins=[0] + r_quartiles.tolist() + [rfm_table['Recency'].max() + 1], labels=r_labels, include_lowest=True).astype(int)

    # F, M: Càng cao càng tốt -> Thứ tự nhãn bình thường (4 là tốt nhất)
    f_labels = range(1, 5)
    f_quartiles = rfm_table['Frequency'].quantile(q=[0.25, 0.5, 0.75])
    rfm_table['F_Score'] = pd.cut(rfm_table['Frequency'], bins=[0] + f_quartiles.tolist() + [rfm_table['Frequency'].max() + 1], labels=f_labels, include_lowest=True).astype(int)

    m_labels = range(1, 5)
    m_quartiles = rfm_table['Monetary'].quantile(q=[0.25, 0.5, 0.75])
    rfm_table['M_Score'] = pd.cut(rfm_table['Monetary'], bins=[0] + m_quartiles.tolist() + [rfm_table['Monetary'].max() + 1], labels=m_labels, include_lowest=True).astype(int)
    
    # 1.3 Tạo RFM Segment
    rfm_table['RFM_Segment'] = rfm_table['R_Score'].astype(str) + rfm_table['F_Score'].astype(str) + rfm_table['M_Score'].astype(str)

    segment_map = {
        r'[4-5][4-5][4-5]': 'Champions',      # Gần đây, thường xuyên, chi tiêu cao
        r'[4-5][2-3][4-5]': 'Loyal Customers',  # Gần đây, tần suất trung bình, chi tiêu cao
        r'[2-3][3-5][3-5]': 'Potential Loyalists',# Recency trung bình, F/M tốt
        r'[4-5][1-2][1-2]': 'New Customers',    # Gần đây, tần suất/chi tiêu thấp
        r'[1-2][3-5][3-5]': 'Customers At Risk', # Lâu không mua, nhưng từng F/M cao
        r'[1-2][1-2][1-2]': 'Hibernating / Lost', # Lâu không mua, tần suất/chi tiêu thấp
        r'[1-5][1-5][1-5]': 'Others'
    }

    rfm_table['Segment'] = rfm_table['RFM_Segment'].replace(segment_map, regex=True)

    # Kết quả RFM
    print("Phân bố Khách hàng theo RFM Segment:")
    print(rfm_table['Segment'].value_counts(normalize=True).mul(100).round(1).astype(str) + '%')
    
    rfm_table.to_csv('rfm_analysis_results.csv', index=False)
    print("✅ Kết quả RFM đã lưu vào 'rfm_analysis_results.csv'")


    # ----------------- 2. PHÂN TÍCH GIỎ HÀNG (MBA) - KHẮC PHỤC LỖI BỘ NHỚ -----------------
    
    print(f"\n--- 2. BẮT ĐẦU PHÂN TÍCH GIỎ HÀNG (MBA) trên Top {TOP_N_PRODUCTS} sản phẩm ---")

    # Lọc dữ liệu: Chỉ UK, Quantity > 0
    mba_df = df[(df['Country'] == 'United Kingdom') & (df['Description'] != '') & (df['Quantity'] > 0)].copy()

    # Lọc Top N Sản phẩm (Chiến lược chống lỗi bộ nhớ)
    top_products = mba_df.groupby('Description')['Quantity'].sum().nlargest(TOP_N_PRODUCTS).index
    mba_df = mba_df[mba_df['Description'].isin(top_products)]

    # Chuyển đổi dữ liệu sang định dạng giao dịch (One-Hot Encoding)
    basket = mba_df.groupby(['InvoiceNo', 'Description'])['Quantity'].sum().unstack().fillna(0)
    
    def encode_units(x):
        return 1 if x >= 1 else 0

    # Chuyển đổi sang ma trận nhị phân (0/1)
    # Thay thế .applymap bằng .map cho pandas >= 2.1
    basket_set = basket.map(encode_units) 
    
    # Lọc bỏ các hóa đơn chỉ có 1 sản phẩm
    basket_set = basket_set[basket_set.sum(axis=1) > 1]

    print(f"-> Số hóa đơn hợp lệ (chứa ít nhất 2 trong Top {TOP_N_PRODUCTS} sản phẩm): {basket_set.shape[0]}")
    
    if basket_set.empty:
        print("LỖI PHÂN TÍCH MBA: Không có đủ hóa đơn hợp lệ sau khi lọc Top sản phẩm.")
        return

    # Áp dụng Thuật toán Apriori
    MIN_SUPPORT = 0.005 # Đặt support thấp hơn do tập hợp sản phẩm đã bị giới hạn
    try:
        frequent_itemsets = apriori(basket_set, min_support=MIN_SUPPORT, use_colnames=True)
    except Exception as e:
        print(f"LỖI KHI CHẠY APRIORI: {e}. Vui lòng thử giảm MIN_SUPPORT hoặc TOP_N_PRODUCTS.")
        return

    if frequent_itemsets.empty:
        print(f"LỖI PHÂN TÍCH MBA: Không tìm thấy tập hợp sản phẩm thường xuyên nào với min_support={MIN_SUPPORT}.")
        # Tạo file mba_rules.csv rỗng để tránh lỗi Power BI
        pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift']).to_csv('mba_rules.csv', index=False)
        return

    print(f"-> Đã tìm thấy {len(frequent_itemsets)} tập hợp sản phẩm thường xuyên.")

    # Tạo Luật Kết hợp (Association Rules)
    MIN_LIFT = 1.1
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=MIN_LIFT)
    
    # Sắp xếp và làm sạch
    rules = rules.sort_values(['confidence', 'lift'], ascending=False)
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

    final_rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    
    print("-" * 50)
    print(f"Top 10 Luật Kết hợp (trong Top {TOP_N_PRODUCTS} sản phẩm):")
    print(final_rules.head(10))
    
    final_rules.to_csv('mba_rules.csv', index=False)
    print("✅ Luật kết hợp MBA đã được lưu vào tệp: 'mba_rules.csv'")
    
    
    # ----------------- 3. PHÂN TÍCH COHORT -----------------

    print("\n--- 3. BẮT ĐẦU PHÂN TÍCH COHORT ---")

    # Gán tháng mua hàng đầu tiên (Cohort Month)
    # Chỉ làm việc với dữ liệu có CustomerID
    cohort_df = df.dropna(subset=['CustomerID']).copy()

    cohort_df['CohortMonth'] = cohort_df.groupby('CustomerID')['InvoiceDate'].transform('min').apply(get_month)
    cohort_df['InvoiceMonth'] = cohort_df['InvoiceDate'].apply(get_month)

    # Nhóm theo CohortMonth và InvoiceMonth
    cohort_data = cohort_df.groupby(['CohortMonth', 'InvoiceMonth'])['CustomerID'].nunique().reset_index()

    # Tính toán Khoảng thời gian (Cohort Index)
    cohort_data['CohortIndex'] = (cohort_data['InvoiceMonth'] - cohort_data['CohortMonth']).apply(lambda x: x.n)

    # Tính Tỷ lệ Duy trì (Retention Rate)
    cohort_size = cohort_data[cohort_data['CohortIndex'] == 0][['CohortMonth', 'CustomerID']].rename(columns={'CustomerID': 'CohortSize'})
    cohort_data = pd.merge(cohort_data, cohort_size, on='CohortMonth')
    cohort_data['Retention'] = cohort_data['CustomerID'] / cohort_data['CohortSize']

    # Tái định hình bảng để dễ trực quan hóa (Retention Pivot)
    retention_pivot = cohort_data.pivot_table(index='CohortMonth', columns='CohortIndex', values='Retention')
    
    # Chuyển Period sang String để Power BI dễ nhận diện
    retention_pivot.index = retention_pivot.index.astype(str)
    
    print("Bảng Retention Pivot đã sẵn sàng.")
    retention_pivot.to_csv('cohort_retention_pivot.csv')
    print("✅ Kết quả Cohort đã lưu vào 'cohort_retention_pivot.csv'")
    
    print("\n---------------------------------------------------------")
    print("✅ HOÀN TẤT CẢ 3 PHÂN TÍCH. SẴN SÀNG CHUYỂN SANG POWER BI.")
    print("---------------------------------------------------------")


if __name__ == '__main__':
    run_all_analysis(INPUT_FILE_NAME)