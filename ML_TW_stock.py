import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time 
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier

# --- 【設定區塊】 ---
# 1. 訓練清單：希望模型向哪些股票學習共通動能規律？
train_stocks = ['2330', '2454', '2308', '2317' , '3711', '2303', '2327' , '2327' , '2383', '3037' ,
                '2345','2382', '2360', '3017', '2344', '2408' , '2357' , '3231', '6669' , '4958' ]

# 2. 測試標的：希望回測檢驗哪一檔股票的績效？
test_stock = '2603'  

start_date = '2023-01-01'
backtest_start = '2025-06-25'

# 3. 模型儲存設定
model_filename = 'macd_mlp_model.pkl'
scaler_filename = 'macd_scaler.pkl'
force_retrain = False  # 若更換了 train_stocks 股票清單或想重新訓練，請設為 True

# 設定 Matplotlib 中文顯示
plt.rcParams['font.sans-serif'] = ['PingFang TC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 核心函式：抓取資料與計算 MACD 特徵
# ==========================================
def get_stock_data_and_features(stock_id, start_date):
    print(f"   -> 正在獲取並計算 {stock_id} 的特徵資料...")
    url = f"https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockPrice&data_id={stock_id}&start_date={start_date}"
    response = requests.get(url, timeout=20)
    data = response.json().get('data', [])
    
    if not data:
        raise ValueError(f"找不到 {stock_id} 的資料，請確認代號。")
        
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df = df.sort_index()

    # 計算 MACD 與相對指標
    df['EMA12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD_DIF'] = df['EMA12'] - df['EMA26']
    df['MACD_MACD'] = df['MACD_DIF'].ewm(span=9, adjust=False).mean()
    df['MACD_OSC'] = df['MACD_DIF'] - df['MACD_MACD']

    df['MA10'] = df['close'].rolling(window=10).mean()
    df['Bias10'] = ((df['close'] - df['MA10']) / df['MA10']) * 100
    df['Vol_MA5'] = df['Trading_Volume'].rolling(window=5).mean()
    df['Vol_Ratio'] = df['Trading_Volume'] / df['Vol_MA5']

    df.dropna(inplace=True)

    # 建立時間序列資料集
    window_size = 10
    closes = df['close'].values 
    f_dif, f_macd, f_osc = df['MACD_DIF'].values, df['MACD_MACD'].values, df['MACD_OSC'].values
    f_bias, f_vol_ratio = df['Bias10'].values, df['Vol_Ratio'].values
    dates = df.index

    X, y_class, y_pct, target_dates = [], [], [], []

    for i in range(window_size, len(df) - 1):
        window_features = np.concatenate([
            f_dif[i-window_size : i], f_macd[i-window_size : i], f_osc[i-window_size : i],
            f_bias[i-window_size : i], f_vol_ratio[i-window_size : i]
        ])
        X.append(window_features)
        
        today_price = closes[i-1]
        tomorrow_price = closes[i]
        
        y_class.append(1 if tomorrow_price > today_price else 0)
        y_pct.append(((tomorrow_price - today_price) / today_price) * 100)
        target_dates.append(dates[i])

    return np.array(X), np.array(y_class), np.array(y_pct), pd.DatetimeIndex(target_dates), df

# ==========================================
# 階段一 & 階段三：模型載入或重新訓練
# ==========================================
# 檢查硬碟中是否已經有儲存好的模型檔案？
if os.path.exists(model_filename) and os.path.exists(scaler_filename) and not force_retrain:
    print("\n【系統訊息】找到已儲存的模型與縮放器！直接載入，跳過漫長的訓練過程...")
    scaler = joblib.load(scaler_filename)
    net = joblib.load(model_filename)
else:
    print("\n【階段一】開始收集多檔股票的訓練集資料 (這可能需要一些時間)...")
    X_train_all = []
    y_train_all = []

    for stock in train_stocks:
        X, y_class, _, target_dates, _ = get_stock_data_and_features(stock, start_date)
        
        # 嚴格切分：只拿 backtest_start 之前的資料來訓練
        split_idx = np.where(target_dates >= pd.to_datetime(backtest_start))[0]
        if len(split_idx) > 0:
            idx = split_idx[0]
            X_train_all.append(X[:idx])
            y_train_all.append(y_class[:idx])
        
        time.sleep(1) # 避免呼叫 API 頻率過高被擋

    X_train_all = np.vstack(X_train_all)
    y_train_all = np.concatenate(y_train_all)
    print(f"-> 訓練集組裝完成！共有 {len(X_train_all)} 筆歷史訓練樣本。")

    print('\n【階段三】開始訓練神經網路 (MLP)...')
    # 正規化 (注意：Scaler 必須用「全域訓練集」來 fit)
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_norm = scaler.fit_transform(X_train_all)
    
    net = MLPClassifier(hidden_layer_sizes=(20, 15, 10), max_iter=1000, random_state=42)
    net.fit(X_train_norm, y_train_all)
    
    print(f"-> 訓練完成！正在將模型與特徵縮放器儲存至硬碟 ({model_filename})...")
    joblib.dump(scaler, scaler_filename)
    joblib.dump(net, model_filename)

# ==========================================
# 階段二：取得回測標的的測試集
# ==========================================
print(f"\n【階段二】獲取回測標的 ({test_stock}) 的測試集資料...")
X_test_stock, y_class_test, y_pct_test, target_dates_test, df_test = get_stock_data_and_features(test_stock, start_date)

split_idx = np.where(target_dates_test >= pd.to_datetime(backtest_start))[0][0]
X_test = X_test_stock[split_idx:]
y_test_pct = y_pct_test[split_idx:]
test_dates = target_dates_test[split_idx:]

# 套用全域訓練集擬合好的 scaler 來縮放測試集
X_test_norm = scaler.transform(X_test)

print(f'\n正在對 {test_stock} 進行回測計算...')
y_pred_prob = net.predict_proba(X_test_norm)[:, 1] 
upper_threshold = np.percentile(y_pred_prob, 50) 

plot_signal = np.zeros(len(y_pred_prob))
plot_signal[y_pred_prob >= upper_threshold] = 1 

# ==========================================
# 階段四：績效結算與視覺化
# ==========================================
actual_signal = np.where(y_test_pct >= 0, 1, -1)
traded_days = plot_signal == 1
total_trades = np.sum(traded_days)

if total_trades > 0:
    is_correct = (plot_signal == actual_signal) & traded_days
    is_wrong = (plot_signal != actual_signal) & traded_days
    accuracy = (np.sum(is_correct) / total_trades) * 100
else:
    is_correct = np.zeros(len(plot_signal), dtype=bool)
    is_wrong = np.zeros(len(plot_signal), dtype=bool)
    accuracy = 0.0

print(f'\n========== MACD 聯合訓練策略回測結果 ({test_stock}) ==========')
print(f'訓練集來源: {train_stocks}')
print(f'總測試天數: {len(plot_signal)} 天')
print(f'進場交易次數: {total_trades} 次')
print(f'獲利次數: {np.sum(is_correct)} 次 | 虧損次數: {np.sum(is_wrong)} 次')
print(f'預測勝率 (Accuracy): {accuracy:.2f}%')
print('===========================================================\n')

# 繪圖用資料萃取
test_prices = df_test.loc[test_dates, 'close']
test_ma10 = df_test.loc[test_dates, 'MA10']

signal_diff = np.diff(plot_signal, prepend=0)
buy_dates = test_dates[signal_diff == 1]
buy_prices = test_prices[signal_diff == 1]
sell_dates = test_dates[signal_diff == -1]
sell_prices = test_prices[signal_diff == -1]

strategy_returns = plot_signal * y_test_pct
strategy_pct = ((1 + strategy_returns/100).cumprod() - 1) * 100
bnh_pct = ((1 + y_test_pct/100).cumprod() - 1) * 100

# 繪圖
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [1.5, 1]})
fig.suptitle(f'{test_stock} 聯合訓練策略回測 (勝率: {accuracy:.2f}%)', fontsize=16, fontweight='bold')

ax1.plot(test_dates, test_prices, label='收盤價', color='black', linewidth=1.5, alpha=0.8)
ax1.plot(test_dates, test_ma10, label='10日均線 (10MA)', color='#1f77b4', linewidth=1.5, linestyle='--')
ax1.scatter(buy_dates, buy_prices, marker='^', color='green', s=100, label='進場做多 (Buy)', zorder=5)
ax1.scatter(sell_dates, sell_prices, marker='v', color='red', s=100, label='出場空手 (Sell)', zorder=5)
ax1.set_title(f'1. 股價走勢與交易訊號 (已學習 {len(train_stocks)} 檔股票規律)', fontsize=12, fontweight='bold')
ax1.set_ylabel('股價 (TWD)')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

ax2.plot(test_dates, bnh_pct, label=f'持續持有 ({bnh_pct[-1]:.2f}%)', color='gray', linestyle='--', linewidth=1.5)
ax2.plot(test_dates, strategy_pct, label=f'神經網路策略 ({strategy_pct[-1]:.2f}%)', color='red', linewidth=2.5)
ax2.set_title('2. 累積報酬率 (%)', fontsize=12, fontweight='bold')
ax2.set_xlabel('日期')
ax2.set_ylabel('報酬率 (%)')
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()