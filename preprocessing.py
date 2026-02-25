import pandas as pd
import os

# ----------------- 1. KHAI BÁO & CẤU HÌNH -----------------
# Danh sách các file đã upload (Chú ý: Giữ nguyên tên file của bạn,
# nhưng code sẽ tự động loại bỏ khoảng trắng dư thừa và chọn hàm đọc phù hợp)
file_names = [
    "Online Retail.xlsx ",
    "online_retail_II.xlsx ",
    "OnlineRetail.csv"
]

# Tên cột chuẩn hóa (tên chung cho tất cả các file)
standard_cols = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']

# Tên file đầu ra đã làm sạch
output_file_name = 'data_cleaned.csv'

def load_and_preprocess_data(file_names, standard_cols):
    """Gộp, chuẩn hóa và làm sạch dữ liệu từ nhiều file CSV/Excel."""
    
    all_data = []

    print(f"Bắt đầu tải và chuẩn hóa {len(file_names)} tệp dữ liệu...")

    for file_name_with_space in file_names:
        # Loại bỏ khoảng trắng dư thừa trong tên file
        file_name = file_name_with_space.strip()
        file_path = os.path.join('data', file_name)
        
        print(f"Đang xử lý tệp: {file_name}")
        
        df = None
        
        try:
            # Xác định loại file và sử dụng hàm đọc phù hợp
            if file_name.endswith(('.xlsx', '.xls')):
                # Dùng read_excel cho các file Excel
                print(" -> Phát hiện tệp Excel (.xlsx). Đang sử dụng pd.read_excel().")
                # Nếu file Excel có nhiều sheet, bạn cần chỉ định sheet_name=None để đọc tất cả hoặc chỉ định tên sheet.
                # Ở đây ta giả định chỉ có 1 sheet hoặc dùng sheet mặc định.
                df = pd.read_excel(file_path)
            elif file_name.endswith('.csv'):
                # Dùng read_csv cho các file CSV
                print(" -> Phát hiện tệp CSV. Đang sử dụng pd.read_csv().")
                # Thử tải tệp, có thể có nhiều encoding khác nhau
                try:
                    df = pd.read_csv(file_path, encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, encoding='ISO-8859-1')
            else:
                print(f"Lỗi: Định dạng tệp {file_name} không được hỗ trợ (.csv, .xlsx, .xls).")
                continue
                
        except FileNotFoundError:
            print(f"Lỗi: Không tìm thấy tệp {file_name}. Hãy đảm bảo tệp nằm trong thư mục /data.")
            continue
        except Exception as e:
            print(f"Lỗi khi đọc tệp {file_name}: {e}")
            continue

        if df is None:
            continue
            
        # Chuẩn hóa tên cột
        # Đảm bảo các file khác nhau (Invoice/InvoiceNo, Price/UnitPrice, Customer ID/CustomerID) được thống nhất
        current_cols = df.columns.tolist()
        
        # Ánh xạ tên cột không đồng nhất về tên chuẩn hóa
        col_mapping = {}
        if 'Invoice' in current_cols and 'InvoiceNo' not in current_cols:
            col_mapping['Invoice'] = 'InvoiceNo'
        if 'Price' in current_cols and 'UnitPrice' not in current_cols:
            col_mapping['Price'] = 'UnitPrice'
        if 'Customer ID' in current_cols and 'CustomerID' not in current_cols:
            col_mapping['Customer ID'] = 'CustomerID'

        df.rename(columns=col_mapping, inplace=True)
        
        # Chỉ giữ lại các cột chuẩn hóa
        # Sử dụng reindex với fill_value=None để giữ lại các cột có sẵn và loại bỏ các cột không cần thiết
        df = df.reindex(columns=standard_cols)
        all_data.append(df)
        print(f"  -> Tải xong. Số dòng: {len(df)}")
    
    # Gộp tất cả các DataFrame lại
    if not all_data:
        print("Không có dữ liệu nào được tải thành công. Dừng tiền xử lý.")
        return
        
    df_combined = pd.concat(all_data, ignore_index=True)
    print("-" * 50)
    print(f"Tất cả tệp đã gộp. Tổng số dòng thô: {len(df_combined)}")

    # ----------------- 2. LÀM SẠCH DỮ LIỆU (Data Cleaning) -----------------
    
    df_cleaned = df_combined.copy() # Bắt đầu quá trình làm sạch trên bản sao

    # 2.1 Loại bỏ giao dịch bị hủy (Hàng có InvoiceNo bắt đầu bằng 'C')
    initial_rows = len(df_cleaned)
    df_cleaned = df_cleaned[~df_cleaned['InvoiceNo'].astype(str).str.startswith('C', na=False)]
    print(f"Đã loại bỏ {initial_rows - len(df_cleaned)} giao dịch bị hủy.")
    
    # 2.2 Loại bỏ/Xử lý giá trị âm và 0 không hợp lệ (Quantity và UnitPrice)
    initial_rows = len(df_cleaned)
    df_cleaned = df_cleaned[(df_cleaned['Quantity'].fillna(0) > 0) & (df_cleaned['UnitPrice'].fillna(0) > 0)]
    print(f"Đã loại bỏ {initial_rows - len(df_cleaned)} dòng có Quantity/UnitPrice <= 0.")

    # 2.3 Xử lý giá trị thiếu (Missing Values)
    # Loại bỏ các dòng thiếu CustomerID (Không thể làm RFM/Cohort nếu thiếu ID)
    initial_rows = len(df_cleaned)
    df_cleaned.dropna(subset=['CustomerID'], inplace=True)
    df_cleaned['CustomerID'] = df_cleaned['CustomerID'].astype(int) # Chuyển ID khách hàng thành số nguyên
    print(f"Đã loại bỏ {initial_rows - len(df_cleaned)} dòng thiếu CustomerID.")
    
    # 2.4 Chuẩn hóa trường mô tả (Description)
    df_cleaned['Description'] = df_cleaned['Description'].astype(str).str.strip().str.lower()
    
    # ----------------- 3. KỸ THUẬT TÍNH TOÁN (Feature Engineering) -----------------
    
    # 3.1 Chuyển đổi InvoiceDate sang định dạng datetime (Rất quan trọng)
    # Lưu ý: Các file có thể có định dạng ngày khác nhau. errors='coerce' sẽ biến các giá trị lỗi thành NaT (Not a Time)
    df_cleaned['InvoiceDate'] = pd.to_datetime(df_cleaned['InvoiceDate'], errors='coerce', dayfirst=True)
    
    initial_rows = len(df_cleaned)
    df_cleaned.dropna(subset=['InvoiceDate'], inplace=True) # Loại bỏ dòng không convert được
    print(f"Trường InvoiceDate đã được chuyển đổi sang datetime. Đã loại bỏ {initial_rows - len(df_cleaned)} dòng ngày tháng không hợp lệ.")

    # 3.2 Tính toán cột Doanh thu (Revenue)
    df_cleaned['Revenue'] = df_cleaned['Quantity'] * df_cleaned['UnitPrice']
    print("Đã tạo cột Revenue = Quantity * UnitPrice.")

    # 3.3 Thêm các cột thời gian hữu ích cho phân tích Cohort và Time Series
    df_cleaned['InvoiceYearMonth'] = df_cleaned['InvoiceDate'].dt.to_period('M')
    df_cleaned['InvoiceDay'] = df_cleaned['InvoiceDate'].dt.date
    print("Đã tạo cột InvoiceYearMonth và InvoiceDay.")
    
    # 3.4 Loại bỏ các dòng có mô tả không liên quan (ví dụ: phí vận chuyển, chi phí)
    # Giữ lại chỉ các mặt hàng có StockCode là sản phẩm
    
    # Các StockCode không phải sản phẩm thường chứa chữ cái (non-numeric)
    # Loại bỏ các StockCode chỉ có chữ cái hoặc bắt đầu bằng các ký hiệu đặc biệt
    
    # Lọc các StockCode có chứa quá nhiều chữ cái (thường là mã dịch vụ như POST, D, M,...)
    df_cleaned['StockCode'] = df_cleaned['StockCode'].astype(str).str.strip()
    df_cleaned = df_cleaned[~df_cleaned['StockCode'].str.contains(r'^[A-Z]{1,2}$|^[a-z]{1,2}$|^[A-Z]{3,}$', na=False)]
    
    print("-" * 50)
    print(f"Số dòng cuối cùng sau tiền xử lý: {len(df_cleaned)}")
    
    # Lưu tệp đã làm sạch
    df_cleaned.to_csv(output_file_name, index=False)
    print(f"✅ Dữ liệu đã làm sạch và lưu vào tệp: {output_file_name}")
    print(f"Phạm vi thời gian: {df_cleaned['InvoiceDate'].min().date()} đến {df_cleaned['InvoiceDate'].max().date()}")

if __name__ == '__main__':
    if not os.path.exists('data'):
        # Bạn cần đảm bảo đã tạo thư mục 'data' và đặt các file Excel/CSV vào đó
        os.makedirs('data')
    load_and_preprocess_data(file_names, standard_cols)