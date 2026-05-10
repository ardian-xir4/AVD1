import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import datetime as dt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, 'data_praktikum_analisis_data.csv'))
df['Order_Date'] = pd.to_datetime(df['Order_Date'])
df = df.dropna(subset=['Total_Sales'])


product_summary = df.groupby('Product_Category').agg(
    Total_Quantity=('Quantity', 'sum'),
    Avg_Price=('Price_Per_Unit', 'mean')
).reset_index()

avg_price = df['Price_Per_Unit'].mean()

avg_qty = product_summary['Total_Quantity'].mean()

product_summary['Status'] = product_summary.apply(
    lambda row: 'Underperformer' if row['Avg_Price'] > avg_price and row['Total_Quantity'] < avg_qty
    else ('Overperformer' if row['Avg_Price'] <= avg_price and row['Total_Quantity'] >= avg_qty
    else 'Normal'),
    axis=1
)

print(product_summary)
print(f"\nRata-rata Price_Per_Unit: {avg_price:,.0f}")
print(f"Rata-rata Total Quantity: {avg_qty:.1f}")

colors = {'Underperformer': 'red', 'Normal': 'gray', 'Overperformer': 'green'}
plt.figure(figsize=(9, 6))
for status, group in product_summary.groupby('Status'):
    plt.scatter(group['Avg_Price'], group['Total_Quantity'],
                label=status, color=colors[status], s=150, edgecolors='black')
    for _, row in group.iterrows():
        plt.annotate(row['Product_Category'],
                     (row['Avg_Price'], row['Total_Quantity']),
                     textcoords="offset points", xytext=(8, 5), fontsize=9)

plt.axvline(avg_price, color='orange', linestyle='--', label=f'Avg Price ({avg_price:,.0f})')
plt.axhline(avg_qty, color='blue', linestyle='--', label=f'Avg Qty ({avg_qty:.1f})')
plt.xlabel('Average Price Per Unit (IDR)')
plt.ylabel('Total Quantity')
plt.title('Scatter Plot: Price vs Quantity — Identifikasi Underperformer')
plt.legend()
plt.tight_layout()
plt.show()


# === TUGAS 2: RFM Analysis ===

# Tanggal referensi = hari setelah transaksi terakhir di dataset
reference_date = df['Order_Date'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg(
    Recency=('Order_Date', lambda x: (reference_date - x.max()).days),
    Frequency=('Order_ID', 'count'),
    Monetary=('Total_Sales', 'sum')
).reset_index()

# Scoring 1-4 (4 = terbaik)
# Recency: makin kecil harinya makin bagus → rank ascending=False
rfm['R_Score'] = pd.qcut(rfm['Recency'], q=4, labels=[4,3,2,1]).astype(int)
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=4, labels=[1,2,3,4]).astype(int)
rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), q=4, labels=[1,2,3,4]).astype(int)

rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']

# Segmentasi berdasarkan total RFM Score
def segmentasi(score):
    if score >= 10:
        return 'Champions'
    elif score >= 7:
        return 'Loyal'
    elif score >= 5:
        return 'At Risk'
    else:
        return 'Lost'

rfm['Segment'] = rfm['RFM_Score'].apply(segmentasi)

print(rfm.sort_values('RFM_Score', ascending=False).head(10))
print("\nDistribusi Segmen:")
print(rfm['Segment'].value_counts())

# Siapa yang dapat voucher loyalitas?
voucher = rfm[rfm['Segment'].isin(['Champions', 'Loyal'])]
print(f"\nPelanggan berhak dapat voucher: {len(voucher)} orang")
print(voucher[['CustomerID','Recency','Frequency','Monetary','RFM_Score','Segment']])


# === TUGAS 3: Efisiensi Kategori ===

# Abaikan baris Total_Sales kosong untuk monetary, tapi Ad_Budget tetap dihitung semua
cat = df.groupby('Product_Category').agg(
    Total_Sales=('Total_Sales', 'sum'),
    Total_AdBudget=('Ad_Budget', 'sum')
).reset_index()

# Efisiensi = Total_Sales / Total_AdBudget (ROI iklan)
cat['Efficiency'] = cat['Total_Sales'] / cat['Total_AdBudget']

# Urutkan dari paling tidak efisien ke paling efisien
cat = cat.sort_values('Efficiency', ascending=True)

print(cat[['Product_Category','Total_Sales','Total_AdBudget','Efficiency']].to_string(index=False))

# Bar Chart Horizontal
colors = ['#E24B4A' if e < cat['Efficiency'].median() else '#639922' for e in cat['Efficiency']]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(cat['Product_Category'], cat['Efficiency'], color=colors)
ax.axvline(cat['Efficiency'].median(), color='orange', linestyle='--', label='Median efisiensi')
ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=10)
ax.set_xlabel('Efisiensi (Total Sales / Ad Budget)')
ax.set_title('Efisiensi Kategori Produk (terendah → tertinggi)')
ax.legend()
plt.tight_layout()
plt.show()

# === TUGAS 4: Uji Hipotesis ===

median_ad = df['Ad_Budget'].median()

# Bagi jadi dua kelompok
tinggi = df[df['Ad_Budget'] >  median_ad]['Total_Sales']
rendah = df[df['Ad_Budget'] <= median_ad]['Total_Sales']

print(f"Median Ad_Budget     : Rp {median_ad:,.0f}")
print(f"Jumlah sampel Tinggi : {len(tinggi)}")
print(f"Jumlah sampel Rendah : {len(rendah)}")
print(f"Rata-rata Sales Tinggi: Rp {tinggi.mean():,.0f}")
print(f"Rata-rata Sales Rendah: Rp {rendah.mean():,.0f}")

# Uji-t independen (dua sisi)
t_stat, p_value = stats.ttest_ind(tinggi, rendah)

print(f"\nT-statistic : {t_stat:.4f}")
print(f"P-value     : {p_value:.4f}")

alpha = 0.05
if p_value < alpha:
    print(f"\nKesimpulan: TOLAK H0 — Ada perbedaan signifikan (p < {alpha})")
    print("Iklan tinggi TERBUKTI menghasilkan penjualan lebih besar.")
else:
    print(f"\nKesimpulan: GAGAL TOLAK H0 — Tidak ada perbedaan signifikan (p >= {alpha})")
    print("Iklan tinggi TIDAK TERBUKTI secara statistik meningkatkan penjualan.")
    
    # === TUGAS 5: RFM Analysis (Skor 1-5) ===

snapshot_date = df['Order_Date'].max() + dt.timedelta(days=1)

rfm = df.groupby('CustomerID').agg(
    Recency=('Order_Date', lambda x: (snapshot_date - x.max()).days),
    Frequency=('Order_ID', 'count'),
    Monetary=('Total_Sales', 'sum')
)

# Skor 1-5
# Recency: makin kecil harinya makin bagus → label terbalik [5,4,3,2,1]
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1]).astype(int)

# Frequency: pakai rank untuk hindari error nilai duplikat
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)

# Monetary: makin besar makin bagus
# Pakai rank juga untuk jaga-jaga jika ada nilai duplikat
rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)

# Gabungkan jadi RFM_Group string, misal "554", "312"
rfm['RFM_Group'] = (rfm['R_Score'].astype(str) +
                    rfm['F_Score'].astype(str) +
                    rfm['M_Score'].astype(str))

# Hitung total skor untuk segmentasi
rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']

# Segmentasi berdasarkan total skor (max = 15)
def segmentasi(score):
    if score >= 13:
        return 'Champions'
    elif score >= 10:
        return 'Loyal'
    elif score >= 7:
        return 'At Risk'
    else:
        return 'Lost'

rfm['Segment'] = rfm['RFM_Score'].apply(segmentasi)

print(rfm.sort_values('RFM_Score', ascending=False))
print("\nDistribusi Segmen:")
print(rfm['Segment'].value_counts())
print("\nContoh RFM_Group unik:")
print(rfm['RFM_Group'].value_counts().head(10))

# === TUGAS 6: Regresi Linear Sederhana ===

X = df[['Ad_Budget']]
y = df['Total_Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Evaluasi
print("=== Hasil Regresi Linear ===")
print(f"Koefisien (slope) : {model.coef_[0]:,.2f}")
print(f"Intercept         : {model.intercept_:,.2f}")
print(f"R² Score          : {r2_score(y_test, y_pred):.4f}")
print(f"MAE               : Rp {mean_absolute_error(y_test, y_pred):,.0f}")
print(f"RMSE              : Rp {np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")

print(f"\nInterpretasi:")
print(f"Setiap kenaikan Rp 1 Ad_Budget → Total_Sales naik Rp {model.coef_[0]:,.2f}")

# Visualisasi: scatter + garis regresi
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.scatter(X_test, y_test, color='steelblue', alpha=0.6, label='Data aktual')
plt.plot(X_test.sort_values('Ad_Budget'),
         model.predict(X_test.sort_values('Ad_Budget')),
         color='red', linewidth=2, label='Garis regresi')
plt.xlabel('Ad Budget (Rp)')
plt.ylabel('Total Sales (Rp)')
plt.title('Regresi Linear: Ad Budget vs Total Sales')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, color='darkorange', alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'k--', linewidth=1.5, label='Prediksi sempurna')
plt.xlabel('Nilai Aktual (Rp)')
plt.ylabel('Nilai Prediksi (Rp)')
plt.title('Aktual vs Prediksi')
plt.legend()

plt.tight_layout()
plt.show()
