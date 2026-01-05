import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --------------------------
# 1. 網頁基本設定
# --------------------------
st.set_page_config(page_title="股票預測訓練系統", layout="centered")
st.title("📈 AI股票價格預測 ")
st.write("此系統將使用 2020 年至今的歷史數據，現場訓練模型並預測股價。")

# --------------------------
# 2. 使用者輸入區
# --------------------------
col_input, col_btn = st.columns([3, 1])

with col_input:
    #建立熱門股票列
    stock_map = {
        "✍️ 自行輸入代號 (Custom)": "CUSTOM",
        "台積電 (2330.TW)": "2330.TW",
        "鴻海 (2317.TW)": "2317.TW",
        "聯發科 (2454.TW)": "2454.TW",
        "長榮 (2603.TW)": "2603.TW",
        "元大台灣50 (0050.TW)": "0050.TW",
        "NVIDIA (NVDA)": "NVDA",
        "Tesla (TSLA)": "TSLA",
        "Apple (AAPL)": "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "AMD (AMD)": "AMD"
    }
    # 建立下拉式選單
    selected_stock = st.selectbox("👇 請選擇熱門股或自行輸入：", list(stock_map.keys()))
    # 根據選擇決定 ticker 的來源
    if stock_map[selected_stock] == "CUSTOM":
        # 如果選自行輸入，顯示文字框
        ticker = st.text_input("請輸入股票代號 (例如: 2330.TW, NVDA)", value="2330.TW")
    else:
        # 如果選熱門股，直接設定代號並提示
        ticker = stock_map[selected_stock]
        st.info(f"已選擇：{selected_stock}")

# --------------------------
# 3. 核心邏輯：按下按鈕後執行
# --------------------------
if st.button("🚀 開始訓練模型並預測", type="primary"):
    with st.spinner(f'正在下載 {ticker} 資料並訓練模型中...'):
        try:
            # --- A. 資料取得 ---
            # 設定訓練資料區間：2020-01-01 到 目前最新
            start_date = "2020-01-01"
            end_date = datetime.now().strftime("%Y-%m-%d")
            
            # 下載資料
            df = yf.download(ticker, start=start_date, end=end_date)
            
            # 檢查資料是否為空
            if df.empty:
                st.error("❌ 找不到資料，請檢查股票代號是否正確。")
                st.stop()
            
            # 處理 yfinance 可能的多層索引問題 (MultiIndex)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # --- B. 特徵工程 (Feature Engineering) ---
            # 為了讓模型學會預測，我們加入一些技術指標作為特徵
            df['MA5'] = df['Close'].rolling(window=5).mean()   # 5日均線
            df['MA20'] = df['Close'].rolling(window=20).mean() # 20日均線
            df['Prev_Close'] = df['Close'].shift(1)            # 昨日收盤
            df['Return'] = df['Close'].pct_change()            # 漲跌幅
            
            # 移除因為計算 MA 而產生的 NaN 空值
            data = df.dropna().copy()

            # --- C. 建立訓練集 ---
            # 目標 (Target): 預測 "下一個交易日" 的收盤價
            # 我們將 Close 往上移一格作為 Label (y)
            data['Target'] = data['Close'].shift(-1)

            # 訓練用的特徵 (X)
            features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA20']
            
            # 排除最後一行 (因為最後一行沒有明天的 Target，不能拿來訓練，但要拿來預測)
            train_data = data.dropna()
            
            X = train_data[features]
            y = train_data['Target']

            # --- D. 訓練模型 (Random Forest) ---
            # 這裡每次按按鈕都會重新訓練
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)

            # --- E. 進行預測 ---
            # 取得資料集中「最後一天」的特徵，用來預測「明天」
            last_day_features = data.iloc[[-1]][features]
            predicted_price = model.predict(last_day_features)[0]

            # 取得今日(最近一筆)實際數據
            today_data = data.iloc[-1]
            today_date = data.index[-1].strftime('%Y-%m-%d')
            today_open = today_data['Open']
            today_close = today_data['Close']

            # --------------------------
            # 4. 顯示結果
            # --------------------------
            st.success("✅ 模型訓練完成！預測結果如下：")
            
            # 顯示數據卡片
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📅 最近交易日", today_date)
            with col2:
                st.metric("今日開盤價", f"{today_open:.2f}")
            with col3:
                st.metric("今日收盤價", f"{today_close:.2f}")

            st.divider()

            # 特別突顯預測結果
            st.subheader(f"🔮 AI 預測下一個交易日價格: :red[{predicted_price:.2f}]")
            
            # 計算漲跌趨勢 (預測價 vs 今日收盤)
            diff = predicted_price - today_close
            diff_percent = (diff / today_close) * 100
            if diff > 0:
                st.write(f"趨勢預測：📈 看漲 (+{diff:.2f} / +{diff_percent:.2f}%)")
            else:
                st.write(f"趨勢預測：📉 看跌 ({diff:.2f} / {diff_percent:.2f}%)")

            # --------------------------
            # 5. 繪製互動圖表 (只顯示最近 90 天 + 預測點)
            # --------------------------
            st.subheader("📊 價格趨勢圖 (近 90 天 + 預測)")
            
            # 取最近 90 天資料畫圖，避免圖表太擠
            chart_data = df.tail(90)
            
            fig = go.Figure()

            # 1. 歷史收盤價線圖
            fig.add_trace(
                go.Scatter(x=chart_data.index, y=chart_data['Close'], 
                           mode='lines', name='歷史收盤價', line=dict(color='blue'))
            )

            # 2. 預測點 (時間設為最後一天 + 1天)
            next_date = chart_data.index[-1] + timedelta(days=1)
            # 如果是週五，簡單加一天可能會變週六，但在圖表上示意即可，或是使用商業日邏輯
            # 這裡為了簡單顯示，直接加一天做為示意點
            
            fig.add_trace(
                go.Scatter(x=[chart_data.index[-1], next_date], 
                           y=[chart_data['Close'].iloc[-1], predicted_price],
                           mode='lines+markers', name='AI 預測走勢', 
                           line=dict(color='red', dash='dash'),
                           marker=dict(size=10, symbol='star'))
            )

            fig.update_layout(
                title=f"{ticker} 股價走勢與預測",
                xaxis_title="日期",
                yaxis_title="價格",
                hovermode="x unified"
            )
            
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"發生錯誤: {e}")
            st.write("建議檢查股票代號是否正確，或網路連線是否正常。")

else:
    st.info("👈 請輸入股票代號並按下按鈕以開始訓練模型。")