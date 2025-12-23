import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime

# Fungsi untuk memuat dan mempersiapkan data
def load_data(ticker):
    # Ganti dengan path dataset Anda
    file_path = 'World-Stock-Prices-Dataset.csv'  # Pastikan path dataset benar
    df = pd.read_csv(file_path)

    # Mengubah kolom 'Date' menjadi datetime dan memastikan bahwa 'Date' tidak memiliki zona waktu
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', utc=True)

    # Memeriksa apakah ada nilai yang tidak terkonversi menjadi datetime (NaT)
    if df['Date'].isnull().any():
        st.error("Ada nilai yang tidak dapat dikonversi menjadi datetime di kolom 'Date'.")
        st.write(df[df['Date'].isnull()])  # Menampilkan baris yang gagal konversi
        return None

    # Memfilter data untuk hanya sesuai dengan ticker yang dipilih
    df_ticker = df[df['Ticker'] == ticker]

    # Menampilkan jumlah data yang tersedia untuk ticker yang dipilih
    st.write(f"Jumlah data yang tersedia untuk {ticker}: {len(df_ticker)}")

    # Memeriksa apakah data cukup untuk dekomposisi
    if len(df_ticker) < 2:
        st.error(f"Data yang tersedia untuk ticker {ticker} tidak cukup untuk analisis dekomposisi.")
        return None

    # Mengatur kolom 'Date' sebagai indeks dan memastikan indeksnya menjadi DatetimeIndex
    df_ticker.set_index('Date', inplace=True)

    # Memastikan bahwa indeks sudah dalam format DatetimeIndex
    if not isinstance(df_ticker.index, pd.DatetimeIndex):
        st.error("Indeks 'Date' tidak terkonversi menjadi DatetimeIndex dengan benar.")
        return None

    # Mengisi missing values dengan interpolasi linear
    df_ticker['Close'] = df_ticker['Close'].interpolate(method='linear')

    # Resampling data untuk rata-rata bulanan
    df_monthly = df_ticker['Close'].resample('M').mean()

    # Menetapkan frekuensi pada indeks setelah resampling
    df_monthly = df_monthly.asfreq('M')  # Menambahkan frekuensi bulanan

    # Memeriksa apakah data cukup untuk dekomposisi
    if len(df_monthly) < 2:
        st.error(f"Data yang tersedia untuk ticker {ticker} tidak cukup untuk analisis dekomposisi.")
        return None

    return df_monthly


# Fungsi untuk dekomposisi deret waktu
def decompose_data(df_monthly):
    try:
        decomposition = seasonal_decompose(df_monthly, model='additive')
        return decomposition
    except Exception as e:
        st.error(f"Terjadi kesalahan saat dekomposisi: {e}")
        return None

# Judul aplikasi
st.title("Analisis Deret Waktu Saham")

# Input untuk memilih ticker saham (Tanpa GOOG)
ticker = st.selectbox('Pilih Ticker Saham', ['AAPL', 'AMZN', 'TSLA'])

# Memasukkan input untuk memilih rentang tanggal
start_date = st.date_input("Pilih Tanggal Mulai", pd.to_datetime('2018-01-01'))
end_date = st.date_input("Pilih Tanggal Akhir", pd.to_datetime('2022-12-31'))

# Mengonversi start_date dan end_date menjadi objek datetime dengan waktu default
start_date = datetime.combine(start_date, datetime.min.time())
end_date = datetime.combine(end_date, datetime.min.time())

# Menambahkan zona waktu UTC pada start_date dan end_date
start_date = pd.Timestamp(start_date).tz_localize('UTC')
end_date = pd.Timestamp(end_date).tz_localize('UTC')

# Memuat data dan menampilkan
st.header(f"Data Harga Penutupan Saham {ticker}")
df_monthly = load_data(ticker)

# Jika data berhasil dimuat
if df_monthly is not None:
    # Menyaring data sesuai dengan rentang tanggal yang dipilih
    df_filtered = df_monthly.loc[start_date:end_date]
    
    # Menampilkan grafik harga saham
    st.line_chart(df_filtered)

    # Dekomposisi dan menampilkan hasilnya
    st.header(f"Dekomposisi Data Saham {ticker}")
    decomposition = decompose_data(df_filtered)

    # Jika dekomposisi berhasil
    if decomposition:
        fig, axs = plt.subplots(4, 1, figsize=(10, 12))
        axs[0].plot(decomposition.observed)
        axs[0].set_title('Observed (Data Asli)')
        axs[1].plot(decomposition.trend)
        axs[1].set_title('Trend')
        axs[2].plot(decomposition.seasonal)
        axs[2].set_title('Seasonality')
        axs[3].plot(decomposition.resid)
        axs[3].set_title('Residual')

        for ax in axs:
            ax.grid(True)

        st.pyplot(fig)

        # Menampilkan Rolling Mean dan Rolling Std
        st.header(f"Rolling Mean dan Rolling Std {ticker}")
        rolling_mean = df_filtered.rolling(window=12).mean()
        rolling_std = df_filtered.rolling(window=12).std()

        # Menampilkan grafik Rolling Mean dan Rolling Std
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(df_filtered, label='Harga Penutupan AAPL')
        ax2.plot(rolling_mean, label='Rolling Mean', color='red')
        ax2.plot(rolling_std, label='Rolling Std', color='green')
        ax2.set_title(f'Rolling Mean dan Rolling Std Harga Penutupan {ticker}')
        ax2.set_xlabel('Tanggal')
        ax2.set_ylabel('Harga Penutupan (USD)')
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
