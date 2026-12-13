# 港股每日自動預測系統

[English](README_EN.md)

純機器學習的港股每日預測系統，使用 XGBoost / LightGBM / RandomForest / CatBoost 集成模型進行漲跌預測，結果自動上傳至 Supabase 雲端資料庫，並透過 Streamlit 網站展示。

> **Warning:** 本系統僅供學習和研究使用，不構成任何投資建議。投資有風險，入市需謹慎。

## 系統架構

```
Windows 本地定時訓練 (平行) → 預測結果上傳至 Supabase (PostgreSQL) → Streamlit 網站顯示
```

## 功能特色

### 核心功能
- **多時間範圍預測**: 同時預測明日(1天)、下週(5天)、下月(20天)
- **四模型集成**: XGBoost + LightGBM + RandomForest + CatBoost
- **三種集成模式**: Voting (加權平均) / Stacking (元模型) / Blending (out-of-fold)
- **平行訓練**: 時間範圍同時訓練，速度提升 ~3x
- **平行預測**: 多支股票同時預測
- **SMOTE 類別平衡**: 自動處理正負樣本不平衡問題
- **33項技術指標**: 新增動量、波動率、威廉指標、MFI 等
- **15項擴展特徵**: 情緒分析、板塊輪動、沽空比率、互聯互通資金流、市場狀態偵測
- **特徵相關性過濾**: 自動移除 |corr| > 0.95 的冗餘特徵
- **閾值優化**: 自動搜尋最佳 Buy/Sell 信心度閾值 (取代固定 0.55/0.45)
- **模型版本化**: 帶時間戳的模型備份，自動保留最近 5 版，支持回滾
- **模型指標追蹤**: 記錄 F1 Score、AUC Score、冠軍模型類型
- **模型分歧檢測**: 當模型意見分歧 >= 50% 時強制 Hold，顯示分歧程度
- **GPU 支援**: CatBoost 可選擇使用 GPU 加速 (透過 `USE_GPU=True` 啟用)
- **互動式儀表板**: Streamlit 顯示預測結果、信心度趨勢、信號分佈
- **K線圖 (含買賣信號)**: 互動式K線圖，標示模型預測的買入/賣出信號位置，支援自選股票和時間範圍
- **MA均線疊加**: K線圖可疊加顯示 MA5 (短期)、MA10 (中期)、MA20 (長期) 移動平均線
- **股票對比圖**: 選擇兩支股票並排比較累計報酬率走勢和表現指標
- **技術指標展示**: 顯示 RSI、MACD、Stochastic、ADX、MFI、布林帶寬、ATR、量比等最新數值，作為信號依據
- **信號確認分析**: 每個 Buy/Sell 信號自動分析指標 alignment (支持/矛盾/中性)，幫助判斷信號可靠性
- **閾值互動控制**: 圖表可選擇時間範圍顯示 Buy/Sell 閾值線，避免多線重疊
- **數據匯出**: 支援 CSV 和 Excel 格式匯出預測記錄
- **投資模擬器**: 根據 Buy/Sell 信號模擬投資，計算實際收益、勝率、最大回撤，支援自訂資金與日期範圍
- **風險指標**: Sharpe Ratio、Sortino Ratio、利潤因子、平均持倉天數
- **基準對比**: 策略報酬 vs 買入持有 (Buy & Hold) 對比，顯示超額報酬 (Alpha)
- **預測準確度分析**: 驗證歷史預測是否正確，顯示各股票各時間範圍的真實準確度
- **組合模擬**: 多股票組合模擬，顯示組合表現和 diversification 效果
- **信心度加權策略**: 根據信號信心度調整倉位大小 (高信心=大倉位)
- **蒙地卡羅測試**: 隨機翻轉信號，測試策略穩健性，顯示報酬分佈 (可自訂模擬次數 100-5000)
- **HK 公曆日曆**: `src/trading_calendar.py` 是「今日是否開市」的單一判斷來源 — 同時處理週末與香港公眾假期 (假期資料取自官方 1823.gov.hk API，含農曆節日，快取 30 天)。`run_daily.bat`、`train_model.py`、`predict_upload.py` 皆呼叫它，因此排程執行與手動執行行為一致
- **滑點模擬**: 模擬實際交易滑點，買入價格略高、賣出價格略低 (可調 0-1%)
- **板手交易**: 按港股最低交易單位 (board lot) 計算買入股數，更貼近實際交易
- **止損/止盈執行**: 根據預測的止損/止盈水平自動平倉 (在信號日之間檢查每日價格)
- **本地數據快取**: 使用 Parquet 格式快取歷史數據，交易日內 4 小時快取、非交易日 24 小時快取
- **樹狀圖可視化**: VotingClassifier 集成匯出子模型影像至 `models/trees/`（RandomForest 為實際樹結構；XGBoost / LightGBM / CatBoost 為特徵重要性長條圖，純 matplotlib 無需 Graphviz）
- **平行訓練優化**: 一次獲取訓練數據，3 個時間範圍共享，節省 ~60-70% 數據處理時間

### 風險管理
- **止損/止盈建議**: 基於波動率自動計算建議止損止盈點
- **風險報酬比**: 評估潛在收益與風險的比例
- **預期報酬**: 基於信心度和波動率估算預期報酬率
- **信心度追蹤**: 顯示信心度變化趨勢 (↑↓→)
- **勝率統計**: 歷史預測準確率追蹤
- **模型分歧檢測**: 當模型意見分歧時自動 Hold，避免弱勢決策

### 模型監控
- **數據品質檢查**: 自動檢測缺失日期、信心度分佈異常
- **真實準確度驗證**: 透過實際價格數據驗證預測是否正確 (非僅信心度代理)
- **滾動準確度追蹤**: 30天滾動窗口計算真實預測準確度 (Buy後價格是否上漲？Sell後價格是否下跌？)
- **訓練指標展示**: 顯示各股票各時間範圍的 F1 Score、AUC Score、冠軍模型類型
- **模型漂移檢測**: 監控模型性能是否下降 (>10% = 高度, >5% = 中度)
- **回測引擎**: 實際模擬策略表現，計算真實回報、勝率、Sharpe Ratio
- **信號警報**: 強勢信號自動提醒 (信心度>70% 或 預期報酬>5%)
- **信心度校準**: 確保信心度分數可靠

## 快速開始

### 1. 安裝依賴

> **Python 版本**：本專案以 **Python 3.14** 為目標；`requirements.txt` 內的 `numpy>=2.3.2`、`pyarrow>=24`、`scikit-learn>=1.9,<1.10` 均提供 3.14 (cp314) wheel。Dockerfile 與 devcontainer 已固定 3.14。

```bash
# 方法一：使用批次檔一鍵安裝
setup.bat

# 方法二：手動安裝
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置環境變數

1. 複製 `.env.example` 為 `.env`
2. 填入你的 Supabase 專案資訊：

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-key
STOCK_LIST=0700,9988,0005,0939

# 模型訓練開關
USE_ENSEMBLE=True
USE_STACKING=False
USE_BLENDING=False
USE_CATBOOST=True
USE_SMOTE=True
USE_GPU=False

# 擴展特徵開關
USE_SENTIMENT=True
USE_SECTOR=True
USE_SHORT_SELL=True
USE_CONNECT=True
USE_REGIME=True
USE_ONLINE_LEARNING=False
USE_DYNAMIC_WEIGHTING=False
```

**⚠️ 重要:** 先在 [Supabase 官網](https://supabase.com) 取得專案 URL 與金鑰，填入 `.env` 後再執行。

> **Warning:** 絕對不要將 `.env` 檔案提交至版本控制 (Git)。該檔案包含 Supabase 金鑰等敏感資訊。請確認 `.gitignore` 中已包含 `.env`。

### 3. 初始化資料庫

```bash
python src/init_database.py
```

### 4. 訓練模型

```bash
python src/train_model.py
```

訓練完成後會顯示：
- 各時間範圍的冠軍模型 (xgboost/lightgbm/catboost/voting/stacking/blending)
- 模型比較表 (各模型 F1 分數)
- F1 Score 和 AUC Score
- Top 10 特徵重要性

### 5. 每日預測與上傳

```bash
python src/predict_upload.py
```

### 6. 啟動預測儀表板

```bash
streamlit run app/streamlit_app.py
```

儀表板包含兩個頁面 (側邊欄切換)：
- **📈 預測儀表板**: 分頁式設計，包含：
  - **📊 信號總覽**: 信號卡片 (1d/5d/20d) + 指標 alignment 分析 + 信號分佈
  - **📈 K線與指標**: K線圖 (含買賣信號) + 技術指標 + 股票對比
  - **🎯 信心度趨勢**: 信心度變化圖表 + Buy/Sell 閾值線
  - **📋 預測記錄**: 近期預測表格 + 匯出功能
  - **🔍 模型表現**: 滾動準確度 + 訓練指標 + 模型監控 + 市場狀態
- **💰 投資模擬器**: 自訂日期範圍、資金、時間範圍，模擬跟單收益
- **📊 策略回測**: 資金曲線、回撤、交易記錄、對比買入持有
- **💼 投資組合**: 持倉總覽、信號/信心度分佈、風險暴露

### 7. 執行測試

```bash
# 執行所有測試
python -m pytest tests/ -v

# 執行特定測試檔案
python -m pytest tests/test_config.py -v

# 執行特定測試類別
python -m pytest tests/test_feature_engineering.py::TestFeatureEngineering -v

# 執行特定測試函數
python -m pytest tests/test_train_model.py::TestModelTraining::test_train_xgboost -v

# 顯示詳細資訊
python -m pytest tests/ -v --tb=long

# 只顯示失敗的測試
python -m pytest tests/ -v --tb=short
```

**測試覆蓋範圍：**
| 測試檔案 | 測試數量 | 覆蓋範圍 |
|---|---|---|
| `test_config.py` | 10 | 環境變數、股票列表解析、Supabase 設定 |
| `test_feature_engineering.py` | 17 | RSI、MACD、Bollinger、ATR、ADX、Stochastic、MFI、Williams %R |
| `test_train_model.py` | 23 | XGBoost、LightGBM、RandomForest、CatBoost (含 early stopping)、SMOTE、Blending、Stacking、Purge/Embargo CV、Class-weight 開關、Walk-forward 回測 |
| `test_predict.py` | 13 | 預測日期、模型載入、信號判定、上傳功能、同日去重 (dedup)、動態集成機率 |
| `test_sentiment.py` | 6 | 新聞情緒特徵計算 (含真實數據驗證) |
| `test_sector.py` | 4 | 板塊輪動特徵計算 |
| `test_short_selling.py` | 4 | 沽空比率特徵計算 |
| `test_connect_flow.py` | 6 | 互聯互通資金流特徵計算、真實數據回退、代理模式 |
| `test_regime.py` | 5 | 市場狀態偵測 |
| `test_online_learner.py` | 4 | 增量學習 |
| `test_dynamic_weighting.py` | 14 | 動態集成權重、集成模型內部結構解析、保留元模型、正式檔案隔離 |
| `test_model_monitoring.py` | 8 | 預測驗證、信心度校準 (ECE) |
| `test_notifier.py` | 7 | Telegram 通知 (含截斷、啟用/停用) |
| `test_backtest.py` | 2 | 回測頁面 |
| `test_portfolio.py` | 2 | 投資組合頁面 |
| `test_trading_calendar.py` | 17 | 港股交易日曆：週末、公眾假期、fail-open、下一個交易日 |
| **總計** | **142** | |

## 設定 Windows 自動排程

使用 Windows 工作排程器，設定每日 16:30（港股收盤後）自動執行：

1. 按 `Win + R`，輸入 `taskschd.msc` 開啟工作排程器
2. 點擊右側「建立基本工作...」
3. 名稱：`港股每日預測`
4. 觸發器：選擇「每日」，開始時間設為 `16:30`
5. 動作：選擇「啟動程式」
6. 程式或指令：瀏覽選擇 `run_daily.bat`
7. 完成後，右鍵該工作 → 內容 → 設定：
   - ✅ 喚醒電腦執行此工作
   - ✅ 不論使用者是否登入都要執行

> **Note:** 港股市場交易時間為 9:30-16:00 HKT。建議排程設定在 16:30，確保收盤數據已完全載入。週六、日**及公眾假期**為休市日 — 整個流程會自動跳過 (訓練、清理、預測上傳全部不執行)，原因會寫入 `logs/run_log.txt`。

## 執行 run_daily.bat 後的輸出檔案

`run_daily.bat` 依序執行 3 個步驟：`train_model.py`（訓練）→ `cleanup_old.py`（清理 60 天前舊記錄）→ `predict_upload.py`（預測並上傳 Supabase）。以下為完成後會產生／更新的檔案（`{tf}` = `1d` / `5d` / `20d` 三個時間範圍）：

### 模型檔案 (`models/`)

| 檔案 | 說明 |
|---|---|
| `models/best_model_{tf}.pkl` | **當前使用的模型**（3 個：`best_model_1d.pkl`、`best_model_5d.pkl`、`best_model_20d.pkl`），預測時載入此檔 |
| `models/best_model_{tf}_{時間戳}.pkl` | 版本化備份（如 `best_model_5d_20260922_224621.pkl`），每個時間範圍自動保留最近 5 版，可用於回滾 |
| `models/feature_importance_{tf}.csv` | 特徵重要性排名（CSV，可用 Excel 開啟） |
| `models/dynamic_weights.json` | 動態集成權重（僅 `USE_DYNAMIC_WEIGHTING=True` 時更新） |

### 圖表影像 (`models/`)

| 檔案 | 說明 |
|---|---|
| `models/roc_curve_{tf}.png` | ROC 曲線圖（驗證集 F1/AUC 視覺化） |
| `models/walk_forward_{tf}.png` | 走動前推回測表現圖（僅 `USE_WALK_FORWARD=True` 時產生） |
| `models/trees/tree_{tf}_{model}.png` | 子模型可視化：RF = 實際樹結構；XGB / LGB / CB = 特徵重要性長條圖（僅集成模式時產生） |

### 回測數據 (`models/`)

| 檔案 | 說明 |
|---|---|
| `models/walk_forward_{tf}.csv` | 走動前推回測逐筆結果（`index` / `proba` / `target`），儀表板「🔬 走動前推回測」讀取此檔 |

### 日誌 (`logs/`)

| 檔案 | 說明 |
|---|---|
| `logs/run_log.txt` | 批次檔執行記錄（開始/結束時間、各步驟狀態） |
| `logs/app.log` | Python 模組日誌（訓練指標、警告、錯誤） |

### 其他輸出

| 位置 | 說明 |
|---|---|
| Supabase `stock_predictions` 表 | 當日預測結果（signal、confidence、F1/AUC、止損止盈等欄位）上傳至雲端資料庫 |
| `cache/hk_holidays.json` | 港股休市日快取（由 1823.gov.hk 官方 API 更新） |
| `catboost_info/` | CatBoost 訓練過程暫存檔（可忽略） |
| Telegram（可選） | 設定 `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` 後，成功/失敗會發送通知 |

> **Note:** 步驟 1（訓練）在 Voting 模式約 15-25 分鐘，但 Stacking 模式在預設 `OPTUNA_TRIALS=50` 下約需 **2 小時** — 詳見「訓練要多久？」，若太慢可調低 `OPTUNA_TRIALS`。步驟 2（清理）與步驟 3（預測上傳）各約數秒。週六、日及香港公眾假期會跳過整個流程，不產生任何輸出。

## Docker 部署

### 建立鏡像

```bash
docker build -t hk-stock-prediction .
```

### 執行儀表板

```bash
docker run -d -p 8501:8501 --env-file .env --name stock-dashboard hk-stock-prediction
```

開啟瀏覽器訪問 `http://localhost:8501`

### 執行訓練 (一次性)

```bash
docker run --env-file .env hk-stock-prediction python src/train_model.py
```

### 執行每日預測

```bash
docker run --env-file .env hk-stock-prediction python src/predict_upload.py
```

### Windows 自動排程 (Docker)

使用 Windows 工作排程器，每日 16:30 自動執行 Docker 容器：

```bash
docker run --env-file C:\hk_stock_prediction\.env hk-stock-prediction python src/predict_upload.py
```

### 參數說明

| 參數 | 說明 |
|---|---|
| `-d` | 背景運行 |
| `-p 8501:8501` | 映射 Streamlit 預設埠 |
| `--env-file .env` | 載入環境變數 |
| `--name stock-dashboard` | 容器名稱 |

> **Warning:** 絕對不要在 Docker 鏡像中硬編碼 Supabase 金鑰或任何 `.env` 內容。使用 `--env-file` 在運行時注入環境變數。切勿將 `.env` 檔案 COPY 到鏡像內部。

> **Note:** 使用 GPU 加速 (CatBoost) 時，Docker 需要額外安裝 NVIDIA Container Toolkit。確保宿主機已安裝 NVIDIA 驅動程式，並使用 `--gpus all` 參數運行容器。

## 專案結構

```
project_root/
├── .env.example          # 環境變數範例
├── .gitignore            # Git 忽略清單
├── .dockerignore         # Docker 忽略清單
├── Dockerfile            # Docker 鏡像定義
├── requirements.txt      # Python 依賴
├── config.py             # 讀取 .env，提供全域設定
├── run_daily.bat         # Windows 批次檔 (排程器用)
├── setup.bat             # 一鍵安裝依賴
├── logs/                 # 日誌資料夾
├── models/               # 訓練好的模型 (.pkl)
│   ├── best_model_{tf}.pkl           # 當前模型
│   ├── best_model_{tf}_{ts}.pkl      # 版本化模型 (保留最近5版)
│   ├── feature_importance_{tf}.csv   # 特徵重要性
│   └── roc_curve_{tf}.png            # ROC 曲線
│   └── trees/                        # 子模型可視化 (VotingClassifier 集成)
│       └── tree_{tf}_{model}.png     # RF=樹結構 / XGB·LGB·CB=特徵重要性
├── cache/                # 本地數據快取
├── tests/                # 單元測試
│   ├── __init__.py
│   ├── test_config.py           # 設定模組測試
│   ├── test_feature_engineering.py  # 特徵工程測試
│   ├── test_train_model.py      # 模型訓練測試 (含 Purge/Embargo、Class-weight、Walk-forward)
│   ├── test_predict.py          # 預測上傳測試 (含去重、動態機率)
│   ├── test_model_monitoring.py # 校準驗證、ECE 計算
│   ├── test_notifier.py         # Telegram 通知
│   └── test_predict.py          # 預測上傳測試
├── src/
│   ├── __init__.py
│   ├── logger.py         # 日誌設定
│   ├── init_database.py  # 自動建表 (冪等)
│   ├── data_fetcher.py   # 下載港股歷史數據 (akshare/yfinance)
│   ├── trading_calendar.py  # 港股交易日曆：週末 + 公眾假期 (每日作業的判斷閘門)
│   ├── feature_engineering.py  # 48項技術指標計算 (33基礎+15擴展)
│   ├── train_model.py    # Optuna 自動調參 + Voting/Stacking 集成 + SMOTE
│   ├── predict_upload.py # 每日預測並上傳 Supabase
│   ├── simulator.py      # 投資模擬引擎 (信號模擬、交易成本、績效追蹤)
│   ├── cleanup_old.py    # 清理舊數據 (保留60天)
│   ├── model_monitoring.py  # 數據品質、模型漂移、警報、校準
│   ├── sentiment.py      # 新聞情緒特徵
│   ├── sector.py         # 板塊輪動特徵
│   ├── short_selling.py  # 沽空比率特徵
│   ├── connect_flow.py   # 互聯互通資金流特徵
│   ├── regime.py         # 市場狀態偵測 (牛/熊/震盪)
│   ├── online_learner.py # 增量學習 (warm-start)
│   ├── dynamic_weighting.py  # 動態集成權重
│   └── notifier.py      # Telegram 失敗通知 (可選)
├── app/
│   ├── __init__.py
│   ├── streamlit_app.py  # Streamlit 預測儀表板
│   └── pages/
│       ├── __init__.py
│       ├── 1_💰_投資模擬器.py  # 投資模擬互動頁面
│       ├── 2_backtest.py      # 策略回測頁面
│       └── 3_portfolio.py     # 投資組合頁面
├── migrate_metrics.sql   # 資料庫遷移: 模型指標欄位
├── migrate_quick_wins.sql # 資料庫遷移: 風險管理欄位
├── migrate_thresholds.sql # 資料庫遷移: Buy/Sell 閾值欄位
├── migrate_disagreement.sql # 資料庫遷移: 模型分歧指標
└── migrations/
    └── 003_extended_features.sql # 擴展特徵說明 (無需資料庫變更)
```

> **Warning:** `.env` 和 `.pkl` 檔案不應提交至版本控制。`.gitignore` 已配置忽略這些檔案。如果意外提交，請立即從 Git 歷史中清除。

## 技術細節

### 機器學習模型
- **演算法**: XGBoost + LightGBM + RandomForest + CatBoost 集成
- **集成方式**: VotingClassifier (soft voting) 或 StackingClassifier (元模型 = LogisticRegression) 或 Blending (out-of-fold)
- **超參數優化**: Optuna (50 trials，同時搜尋四個模型；voting 權重僅在 Voting 模式下搜尋)
- **權重優化**: Voting 模式下由 Optuna 自動搜尋最佳權重組合 (如 [0.3, 0.3, 0.2, 0.2])，非固定 1:1:1:1。Stacking 與 Blending 由元模型自行學習組合，因此不搜尋權重參數
- **交叉驗證**: TimeSeriesSplit (n_splits=5) + Purge/Embargo (防止標籤視窗重疊洩漏)
- **類別不平衡處理**: SMOTE (僅在訓練折上套用) + Class-weight (USE_CLASS_WEIGHTS)
- **訓練數據**: 3 年歷史數據 (約 750 交易日)
- **走動前推回測**: 訓練後自動在 purged 擴展窗口上回測，並以**與剛儲存模型完全相同的模式、相同的 Optuna 最佳超參數、相同的最佳化 Buy/Sell 閾值**重新擬合 — 因此回測衡量的正是實際部署的模型。單模型模式下會重新擬合勝出的單一模型，而非集成。統計值包含 `returns_evaluated` / `returns_dropped_no_future_price`，因為末端 `days` 列沒有未來價格，會被排除而不是像以前那樣被當成 `NaN` 一起平均進去
- **評估指標**: F1 Score, AUC, Precision, Recall
- **ROC 曲線**: 自動儲存至 `models/roc_curve_{timeframe}.png`
- **特徵相關性過濾**: 自動移除 |corr| > 0.95 的冗餘特徵
- **閾值優化**: 自動搜尋最佳 Buy/Sell 信心度閾值 (取代固定 0.55/0.45)
- **模型版本化**: 帶時間戳備份，自動保留最近 5 版
- **特徵重要性**: 輸出至 `models/feature_importance_{timeframe}.csv`
- **模型分歧檢測**: 當四個模型意見分歧 >= 50% 時強制 Hold
- **特徵對齊**: 訓練時保存 `feature_columns`，預測時嚴格使用相同順序
- **CatBoost 早停**: CatBoost 使用 early_stopping_rounds=30，搭配 eval_set 驗證集，自動停止訓練避免過擬合 (iterations 200-300)
- **GPU 支援**: CatBoost 可選擇使用 GPU 加速 (透過 `USE_GPU=True` 啟用)

> **Note:** 特徵工程嚴禁 Look-ahead Bias。所有技術指標僅使用當天及之前數據計算，絕不使用未來資訊。任何特徵計算違規都將導致模型虛高表現，在實際預測中失效。

> **Warning:** SMOTE 僅在 TimeSeriesSplit 的訓練折 (training fold) 上套用，絕對不能跨越驗證折。這是防止數據洩漏的關鍵措施。如果 SMOTE 在整個訓練集上套用，模型會在驗證集上獲得虛高的 AUC。

> **Note:** GPU 加速需要 NVIDIA GPU 及已安裝的 NVIDIA 驅動程式。CatBoost GPU 訓練會使用更多記憶體，建議至少 4GB VRAM。非 NVIDIA GPU (如 AMD) 不支援。

### 技術指標 (48 Features)

**基礎技術指標 (33 Features)：**

| 類別 | 特徵 | 說明 |
|---|---|---|
| **報酬率** | `ret_1d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_30d` | 1/3/5/10/20/30日漲跌幅 |
| **價格形態** | `high_low_range`, `close_to_high`, `close_to_low` | 日內振幅、收盤位置 |
| **價格位置** | `ma50_deviation` | 當前價格與 50 日均線乖離率 |
| **成交量** | `vol_ratio_5d`, `vol_ratio_10d` | 量能相對強弱 |
| **成交量** | `obv_change` | OBV (能量潮) 變化 |
| **成交量** | `volume_cv` | 成交量變異係數 (20日) |
| **動量** | `rsi_14` | RSI 超買/超賣 |
| **動量** | `stoch_k`, `stoch_d` | 隨機震盪指標 |
| **動量** | `mfi` | 資金流量指標 |
| **動量** | `williams_r` | 威廉指標 (%R) |
| **趨勢** | `macd_diff`, `macd_dea`, `macd_hist` | MACD 三元件 |
| **趨勢** | `adx` | 趨勢強度 (不分方向) |
| **波動** | `bb_width` | 布林通道寬度 |
| **波動** | `atr_14`, `atr_ratio` | 平均真實波幅、ATR/收盤價比值 |
| **統計** | `ret_5d_skew`, `ret_5d_kurt` | 報酬率偏度/峰度 |
| **統計** | `volatility_10d`, `volatility_20d` | 10日/20日波動率 |
| **市場** | `hsi_ret_5d`, `hsi_ret_20d` | 恒生指數漲跌幅 |
| **匯率** | `usdhkd_change` | 美元/港幣匯率變化 |

**擴展特徵 (15 Features)：**

| 類別 | 特徵 | 說明 |
|---|---|---|
| **情緒分析** | `sentiment_5d`, `sentiment_10d`, `sentiment_change` | 5日/10日情緒分數及變化 (新聞/社群情緒) |
| **板塊輪動** | `sector_momentum_5d`, `sector_momentum_20d`, `sector_vs_hsi` | 板塊動量及相對恒指表現 |
| **沽空比率** | `short_sell_ratio`, `short_sell_ratio_5d`, `short_sell_ratio_change` | 即時/5日沽空比率及變化 |
| **互聯互通** | `southbound_net_5d`, `southbound_momentum`, `connect_sentiment` | 南向資金淨流入、動量、情緒 |
| **市場狀態** | `market_regime`, `regime_confidence`, `hsi_trend_50_200` | 牛/熊/震盪狀態、信心度、均線比率 |

### 模型訓練開關

| 環境變數 | 預設值 | 說明 |
|---|---|---|
| `USE_ENSEMBLE` | `True` | 啟用模型集成 (False = 單模型比較) |
| `USE_STACKING` | `False` | 使用 StackingClassifier。**實測劣於 Voting — 建議保持關閉** (見常見問題) |
| `USE_BLENDING` | `False` | 使用 Blending (out-of-fold)。與 Stacking 相同的限制，預設關閉 |
| `USE_CATBOOST` | `True` | 包含 CatBoost 作為第4個模型 |
| `USE_SMOTE` | `True` | 啟用 SMOTE 類別不平衡處理 |
| `USE_CLASS_WEIGHTS` | `True` | 啟用類別不平衡權重 (SMOTE=True 時通常無效) |
| `USE_GPU` | `False` | CatBoost 使用 GPU 訓練 (需要 NVIDIA GPU，會使用更多記憶體) |
| `USE_WALK_FORWARD` | `True` | 訓練後自動執行走動前推回測 (與部署模型相同的集成模式) |
| `OPTUNA_TRIALS` | `50` | 每個時間範圍的 Optuna 搜尋次數。執行時間幾乎成線性縮放；調低可換取速度。Stacking 每個 trial 約為 Voting 的 4 倍 |

**優先級規則：**
模式依下列順序解析，**第一個符合者勝出**，因此這些開關**並非互相獨立**：

1. `USE_BLENDING=True` → Blending (out-of-fold)
2. `USE_STACKING=True` → StackingClassifier (元模型學習組合)
3. `USE_ENSEMBLE=True` (預設) → VotingClassifier (加權平均)
4. `USE_ENSEMBLE=False` → 單一最佳模型 (XGBoost vs LightGBM vs CatBoost)

- `USE_STACKING=True` 或 `USE_BLENDING=True` **強制使用集成模式**，即使 `USE_ENSEMBLE=False`
- 因此 `USE_ENSEMBLE=True` **只有在** `USE_STACKING` 與 `USE_BLENDING` **皆為 False 時**才會產生 VotingClassifier。當 `USE_STACKING=True` 時，儲存的 `model_type` 為 `stacking`
- 若 `USE_STACKING` 與 `USE_BLENDING` 同時為 True，則 `USE_BLENDING` 優先
- `USE_SMOTE`、`USE_CATBOOST`、`USE_CLASS_WEIGHTS`、`USE_GPU`、`USE_WALK_FORWARD` 適用於以上所有模式
- `USE_ENSEMBLE=False` → 單一最佳模型 (XGBoost vs LightGBM vs CatBoost)

**訓練速度：**
- 時間範圍 (1d, 5d, 20d) **trained in parallel**, ~3x speedup
- 多支股票預測也支援**平行處理** / Multi-stock prediction also supports **parallel processing**
- **平行訓練優化**: 一次獲取訓練數據 (OHLCV + features + extended features)，3 個時間範圍共享，節省 ~60-70% 數據處理時間 / **Parallel Training Optimization**: Fetch data once (OHLCV + features + extended features), reuse across 3 timeframes — saves ~60-70% data processing time

### 目標變數 (Target)
- **目標**: N天後收盤價 > 今日收盤價 → 1 (Buy)，否則 → 0
- **類別權重**: 自動平衡正負樣本 (上限3倍) + SMOTE 擴充
- **多時間範圍**: 1天、5天、20天

### 模型表現 (F1 Score)
| 時間範圍 | F1 Score | 說明 |
|---|---|---|
| 1天 | ~0.57 | 可用 — 短期趨勢 |
| 5天 | ~0.69 | 良好 — 中期動量 |
| 20天 | ~0.73 | 最佳 — 長期趨勢 |

**注意**: 股票預測本身非常困難，AUC ~0.55-0.60 已是合理範圍。

> **Note:** 股票預測本身非常困難。即使是大型對沖基金，AUC 也通常在 0.55-0.65 之間。AUC 0.55-0.60 代表模型有一定預測能力，但並非「錯誤」。

> **Warning:** 過去表現不代表未來結果。模型在歷史數據上的 F1/AUC 不保證未來收益。切勿將模型表現等同於交易保證。使用投資模擬器時，務必考慮交易成本和滑點的影響。

### 信號判定
- 閾值由模型自動優化 (在驗證集上搜尋最佳 F1)，以下為預設值：
| 信心度 | 信號 |
|---|---|
| > 閾值 (優化後，預設55%) | Buy (買入) |
| < 閾值 (優化後，預設45%) | Sell (賣出) |
| 其餘 | Hold (持有) |

### 風險管理指標

| 指標 | 說明 | 計算方式 |
|---|---|---|
| **預期報酬** | 基於信心度和波動率估算 | `(信心度-0.5) × 2 × 波動率 × √天數` |
| **止損點** | 建議止損位置 | `2 × 波動率 × √天數` |
| **止盈點** | 建議止盈位置 | `1.5 × \|預期報酬\|` |
| **風險報酬比** | 收益與風險比例 | `報酬 / 風險` |
| **信心度趨勢** | 信心度變化方向 | ↑上升 ↓下降 →持平 |
| **勝率** | 歷史預測準確率 | `Buy+Sell信號比例` |

### 資料來源
- **股票數據**: yfinance (主) / akshare (備)
- **市場指數**: yfinance (^HSI 恒生指數)
- **匯率**: yfinance (USD/HKD)

### 投資模擬

根據歷史預測信號模擬跟單交易，計算實際投資收益。

| 項目 | 說明 |
|---|---|
| **初始資金** | 每檔股票 HKD 20,000 (可在頁面自訂) |
| **Buy 信號** | 以當日收盤價買入最大可購入股數 (整股) |
| **Sell 信號** | 以當日收盤價賣出所有持股 |
| **Hold 信號** | 不進行任何交易 (模擬結束時 counted as win/loss) |
| **不做空** | Sell 信號僅用於平倉，不做空 |

**交易成本 (香港標準)：**

| 費用 | 比例 | 說明 |
|---|---|---|
| 佣金 | 0.1% | 每筆交易最低 HKD 20 |
| 印花稅 | 0.13% | 僅賣出時收取 |

> **Note:** 交易成本按香港標準計算：佣金 0.1% (最低 HKD 20) + 印花稅 0.13% (僅賣出)。此費率可能因券商而異，實際成本請以你的券商為準。不同市場的交易成本差異很大，請勿直接套用於其他市場。

**計算公式：**
```
買入股數 = floor(可投資金額 / (股價 × (1 + 佣金率)))

賣出所得 = 股數 × 股價 × (1 - 佣金率 - 印花稅率)

盈虧 = 賣出所得 - 買入成本
```

**輸出指標：**

| 指標 | 說明 |
|---|---|
| 總盈虧 (HKD) | 投資組合最終價值 - 初始資金 |
| 報酬率 (%) | (最終價值 - 初始資金) / 初始資金 × 100 |
| 交易次數 | 買入 + 賣出次數 |
| 勝率 (%) | 盈利交易次數 / 總交易次數 × 100% (含持倉到期) |
| 最大回撤 (%) | 歷史最高點到最低點的跌幅百分比 |
| Sharpe Ratio | 年化風險調整報酬率 (>1 不錯, >2 很好) |
| Sortino Ratio | 只考慮下跌風險的風險調整報酬率 |
| 利潤因子 | 總盈利 / 總虧損 (>1 表示盈利大於虧損) |
| 平均持倉天數 | 每次買入到賣出的平均天數 |
| 買入持有報酬 | 基準策略：在開始時買入並持有到結束 |
| 超額報酬 (Alpha) | 策略報酬 - 買入持有報酬 |

**進階功能：**

| 功能 | 說明 |
|---|---|
| **組合模擬** | 模擬所有選中股票的組合表現，資金平均分配，顯示組合 Sharpe 和最大回撤 |
| **信心度加權** | 根據信號信心度調整倉位大小 (30%-100% 資金)，高信心=大倉位 |
| **蒙地卡羅測試** | 隨機翻轉信號 1000 次，測試策略穩健性，顯示報酬分佈和獲利機率 |
| **預測準確度** | 驗證歷史預測是否正確：Buy 後價格是否上漲？Sell 後價格是否下跌？ |
| **最佳時機模式** | 假設預知未來 N 天價格，選最佳買賣日 (後見之明模式) |

## 資料庫結構

```sql
CREATE TABLE stock_predictions (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    stock_code TEXT NOT NULL,
    prediction_date DATE NOT NULL,
    timeframe TEXT CHECK (timeframe IN ('1d', '5d', '20d')),
    signal TEXT CHECK (signal IN ('Buy', 'Sell', 'Hold')),
    confidence FLOAT8,
    model_version TEXT,
    model_type TEXT,          -- 'voting', 'stacking', 'blending', 'xgboost', 'lightgbm', 'catboost'
    f1_score FLOAT8,          -- 模型 F1 分數
    auc_score FLOAT8,         -- 模型 AUC 分數
    expected_return FLOAT8,   -- 預期報酬率 (%)
    risk_reward FLOAT8,       -- 風險報酬比
    stop_loss FLOAT8,         -- 止損點 (%)
    take_profit FLOAT8,       -- 止盈點 (%)
    confidence_trend TEXT,    -- 信心度趨勢: ↑↓→
    win_rate FLOAT8,          -- 歷史勝率 (%)
    threshold_buy FLOAT8,     -- 優化後的 Buy 閾值 (每個時間範圍不同)
    threshold_sell FLOAT8,    -- 優化後的 Sell 閾值 (每個時間範圍不同)
    model_disagreement FLOAT8, -- 模型分歧度 (0=一致, 0.5=2v2, 1=完全分歧)
    model_split TEXT,          -- 模型投票結果 (e.g., '4/0', '3/1', '2/2')
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 資料庫遷移

執行以下 SQL 語句來添加新欄位：

```sql
-- 模型指標欄位
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS model_type TEXT;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS f1_score FLOAT8;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS auc_score FLOAT8;

-- 風險管理欄位
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS expected_return FLOAT8;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS risk_reward FLOAT8;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS stop_loss FLOAT8;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS take_profit FLOAT8;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS confidence_trend TEXT DEFAULT '-';
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS win_rate FLOAT8;

-- 模型分歧指標
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS model_disagreement FLOAT8 DEFAULT 0;
ALTER TABLE stock_predictions ADD COLUMN IF NOT EXISTS model_split TEXT DEFAULT '0/0';

-- 移除唯一限制 (保留歷史記錄)
ALTER TABLE stock_predictions DROP CONSTRAINT IF EXISTS unique_stock_prediction;
```

## 模型監控

### 數據品質檢查
- 檢測缺失日期 (每個時間範圍至少需要 5 筆預測)
- 檢查信心度分佈是否合理性
- 檢測信號分佈是否異常 (某信號 >70%)

### 真實準確度驗證
- 透過 yfinance 獲取實際價格數據
- Buy 信號：N天後收盤價 > 預測日收盤價 = 正確
- Sell 信號：N天後收盤價 < 預測日收盤價 = 正確
- 顯示各股票、各時間範圍的真實準確度百分比

### 模型漂移檢測
- 比較最近 14 天 vs 60 天的預測準確度 (使用真實價格驗證)
- 準確度下降 >10% = 高度警報
- 準確度下降 >5% = 中度警報

### 回測引擎
- 實際模擬策略表現：買入 → 賣出 → 計算真實回報
- 計算 Sharpe Ratio、勝率、最大回撤
- 對比買入持有基準，計算超額報酬 (Alpha)

### 信號警報
- 信心度 >70% 的強勢信號
- 預期報酬 >5% 的高回報信號

### 信心度校準
- 監控平均信心度是否合理性
- 過度自信 (>60%) 或信心不足 (<40%) 會建議調整

## 注意事項

- 所有日期時間使用香港時區 (`Asia/Hong_Kong`)
- 特徵計算嚴禁 Look-ahead Bias（只使用當天之前的數據）
- `.env` 檔案包含敏感資訊，請勿上傳至版本控制
- 模型檔案 (`.pkl`) 不上傳至版本控制
- 每日預測會保留歷史記錄 (自動清理 60 天前的舊數據)

> **Warning:** 特徵工程嚴禁 Look-ahead Bias。這是量化交易中最常見的錯誤之一。所有特徵必須僅使用當天及之前的数据計算，確保模型在實際交易中能複製相同的表現。

> **Warning:** `.env` 檔案包含 Supabase 金鑰和資料庫憑證。絕對不要提交至 Git，也不要出現在 Docker 鏡像中。建議在 `.gitignore` 中明確排除 `.env`、`*.pkl` 和 `models/` 目錄。

## 常見問題

### Q: 為什麼 AUC 只有 0.55-0.60？
A: 股票預測本身非常困難。即使是大型對沖基金，AUC 也通常在 0.55-0.65 之間。你的模型已達到合理範圍。

> **Note:** 股票預測不是有明確答案的問題。市場充滿噪音和隨機性，AUC 0.55-0.60 已代表具有統計顯著性的預測能力。

### Q: F1 Score 代表什麼？
A: F1 = 精準率與召回率的平衡。F1 > 0.5 表示模型比隨機好，F1 > 0.6 表示可用於交易信號。

### Q: 什麼是模型集成 (Ensemble)？
A: 同時訓練 XGBoost、LightGBM、RandomForest、CatBoost 四個模型，透過 VotingClassifier (加權平均)、StackingClassifier (元模型學習) 或 Blending (out-of-fold stacking) 結合它們的預測機率。通常比單一模型更穩定、AUC 更高。

### Q: Voting、Stacking、Blending 有什麼差別？
A:
- **Voting**: 用加權平均結合四個模型的預測機率 (預設，最快)
- **Stacking**: 用一個元模型 (LogisticRegression) 學習如何最佳組合四個模型的預測 (較慢；**實測在此資料上更差**)
- **Blending**: 類似 Stacking，但使用 out-of-fold predictions (最慢；此處同樣不建議)

### Q: 為什麼預設是 Voting 而不是 Stacking？
A: 因為這是**實測**出來的，不是憑感覺。兩組實驗跑在**完全相同的資料**上、同一條正式 pipeline，只差在模式這一個變數，並且用**樣本外 walk-forward AUC** 判斷（不是看 log 裡的 holdout 分數）。

| 時間範圍 | Voting AUC | Stacking AUC | 差異 | 95% 信賴區間 | 結論 |
|---|---|---|---|---|---|
| 20d | **0.5904** | 0.5308 | **+0.0596** | [+0.039, +0.080] | Voting 勝 (P=1.000) |
| 1d | 0.5330 | 0.5194 | +0.0136 | [−0.012, +0.040] | 無顯著差異 |

（5000 次配對 bootstrap（paired bootstrap），每組使用完全相同的樣本列。訓練時間：Voting 約 8 分鐘 vs Stacking 約 23 分鐘／時間範圍。）

**為何 Stacking 在這裡沒有幫助 — 兩個原因：**

1. **四個子模型高度相關。** XGBoost、LightGBM、CatBoost、RandomForest 都是樹狀模型，而且用的是**同一份 48 項特徵**，所以它們的預測機率幾乎同步移動。Stacking 真正有價值的前提是子模型**多樣**；當子模型彼此高度相關，元模型其實沒有東西可以發揮。
2. **線性元模型餵 4 個高度相關的輸入，幾乎沒增加任何表達能力。** `LogisticRegression` 吃 4 個機率作輸入，实质上就是在學**另一組權重** — 而這正是加權 Voting 已經在做的事。換句話說，Stacking 沒有提供 Voting 做不到的表達能力，只增加了估計變異；但代價是約 **3 倍**的執行時間，因為 `StackingClassifier(cv=3)` 會在每個交叉驗證折內部重新擬合子模型。

**最容易踩到的陷阱：** 在 20d 上，Stacking 的 **holdout F1 反而比較高**（0.697 vs 0.655），但樣本外 AUC 卻**更差**。原因在於 holdout 分數是用來挑超參數的那同一個 validation 折算出來的，而 Stacking 的搜尋空間比較大，在這種「贏最大值」的比較下天然佔便宜。**比較模式時請一律看 walk-forward AUC，不要看儀表板上的 F1/AUC。**

**如果你還是想試：** 設 `USE_STACKING=True`，然後用 `models/walk_forward_{tf}.csv` 判斷；只有在樣本外 AUC 真的有改善時才值得保留。

### Q: CatBoost 是什麼？為什麼要加它？
A: CatBoost 是 Yandex 開發的梯度提升框架，對類別型特徵處理更好，在金融數據上通常表現優於 XGBoost/LightGBM。加入後可提升集成模型的準確度。

### Q: SMOTE 是什麼？為什麼需要它？
A: SMOTE (Synthetic Minority Over-sampling Technique) 在訓練集上生成少數類的合成樣本，解決正負樣本不平衡問題。僅在 TimeSeriesSplit 的訓練折上套用，不會洩漏未來資訊。

> **Warning:** SMOTE 僅在訓練折上套用，絕對不能在驗證折或測試集上套用。

### Q: 可以添加更多股票嗎？
A: 修改 `.env` 中的 `STOCK_LIST`，例如 `STOCK_LIST=0700,9988,0005,0939,1810`

### Q: 週末與香港公眾假期會怎樣？
A: 整個流程會被跳過 — 不訓練、不清理、不預測、不上傳 — 原因會記錄到 `logs/run_log.txt`。`src/trading_calendar.py` 是單一判斷來源：`run_daily.bat`、`train_model.py`、`predict_upload.py` 都會詢問它，因此排程執行與手動執行 `python src/train_model.py` 的行為一致。

假期日期取自官方 1823.gov.hk iCal，並快取於 `cache/hk_holidays.json` 30 天，因此農曆新年等農曆假期也能涵蓋；快取超過 30 天會自動更新。

**採 fail-open 設計：** 若無法確定假期清單（1823.gov.hk 連不上**且**沒有有效快取），流程會**照常執行**而非跳過。原因是「誤判為假期」會靜默漏掉真實交易日的預測，後果遠比「誤判為交易日」浪費算力嚴重。降級狀態會記錄為 `holiday list UNRELIABLE`。

兩項已知限制：
- **農曆新年／清明／佛誕／端午／中秋／重陽**無法硬編碼，因此當流程退回內建清單（API 失敗*且*快取遺失）時，這些日子無法偵測。回退清單正是因此被標記為「不可靠」，以確保它永不導致跳過作業。
- **八號風球／黑雨停市**為當日公布，任何預先公布的日曆都不包含，無法預先判斷。當日請查看 `logs/app.log`。

### Q: 如何查看訓練日誌？
A: 日誌位於 `logs/app.log`

### Q: 訓練要多久？
A: 取決於集成模式，因為 Stacking 與 Blending 會在**每個交叉驗證折內部**重新擬合子模型。

**實測**（20 核心、三個時間範圍平行、約 2750 列 × 46 項特徵）：

| 模式 | Optuna 主迴圈（50 trials） | 說明 |
|---|---|---|
| Voting | 約 15-25 分鐘 | 每折擬合 4 個子模型各一次 |
| **Stacking** | **約 2 小時** | `StackingClassifier(cv=3)` 會在每折之內再重跑子模型 3 次，因此每個 trial 約為 voting 的 4 倍 |
| Blending | 約 3 小時以上 | 每折額外執行一次 out-of-fold |

走動前推回測僅增加約 2 分鐘。若某次執行長達數小時，請查看 `logs/app.log` 中 `Optuna Ensemble` 與 `Ensemble best F1 (CV)` 之間的間隔 — 該區間就是 Optuna 主迴圈。

**三種縮短方式（依建議順序）：**

1. **調低 `OPTUNA_TRIALS`**（不需改程式）。執行時間幾乎成線性縮放：
   ```env
   OPTUNA_TRIALS=20   # 比 50 快約 40%，代價是超參數搜尋略弱
   ```
2. **改用 Voting 而非 Stacking** — 設定 `USE_STACKING=False`。約快 4 倍，且為本專案預設模式。
3. **縮小資料集** — 4 檔股票 3 年日線約 2750 列，每多一列都會倍增全部約 4000 次子模型擬合的成本。

### Q: 預測要多久？
A: 平行預測多支股票，約 5-10 秒 (取決於股票數量)。

### Q: 什麼是特徵相關性過濾？
A: 訓練前自動移除 |corr| > 0.95 的冗餘特徵。例如 `ret_3d` 與 `ret_1d`/`ret_5d` 高度相關，只保留最具資訊量的一個。減少噪音、加快訓練、降低過擬合。

### Q: 閾值優化是什麼？
A: 一般系統用固定閾值 (Buy > 55%, Sell < 45%)，但不同時間範圍的最佳閾值不同。系統會在驗證集上自動搜尋使 F1 最高的 Buy/Sell 閾值，訓練後存入模型。

### Q: 模型版本化有什麼用？
A: 每次訓練會保存帶時間戳的模型備份 (如 `best_model_5d_20260822_163000.pkl`)，自動保留最近 5 版。如果新模型效果不好，可以手動回滾到舊版。

### Q: 特徵重要性 CSV 怎麼用？
A: 訓練後自動輸出至 `models/feature_importance_{timeframe}.csv`。可用 Excel 開啟分析哪些特徵對模型預測最有影響，協助特徵工程優化。

### Q: 模型會自動更新嗎？
A: 需要手動執行 `train_model.py` 重新訓練，或設定 Windows 排程器自動執行

### Q: 如何解讀止損/止盈點？
A: 
- Buy 信號：止損為負數 (下跌止損)，止盈為正數 (上漲獲利)
- Sell 信號：止損為正數 (上漲止損)，止盈為負數 (下跌獲利)

### Q: 模型漂移是什麼？
A: 模型漂移是指模型預測能力隨時間下降。系統會自動檢測並提醒您重新訓練。

### Q: 信心度校準有什麼用？
A: 確保信心度分數可靠。如果模型過度自信或信心不足，系統會建議調整。

### Q: 投資模擬器是什麼？
A: 投資模擬器根據歷史預測信號 (Buy/Sell/Hold) 模擬跟單交易。每檔股票以 HKD 20,000 初始資金，Buy 時買入、Sell 時賣出，計算實際收益、勝率和最大回撤。可在 Streamlit 側邊欄切換至「💰 投資模擬器」頁面使用。

### Q: 模擬結果包含交易成本嗎？
A: 是的。模擬包含香港標準交易成本：佣金 0.1% (每筆最低 HKD 20) + 印花稅 0.13% (僅賣出)。計算出的盈虧為扣除成本後的淨收益。

### Q: 模擬器可以做空嗎？
A: 不可以。Sell 信號僅用於賣出已持有的股票 (平倉)，不進行做空操作。若沒有持股時出現 Sell 信號，則不執行任何交易。

### Q: 什麼是 Sharpe Ratio？
A: Sharpe Ratio 是年化風險調整報酬率。計算方式為 (平均報酬 - 無風險利率) / 報酬標準差 × √252。一般來說：>1 表示不錯，>2 表示很好，<0 表示不如無風險投資。

### Q: 什麼是 Sortino Ratio？
A: Sortino Ratio 與 Sharpe Ratio 類似，但只考慮下跌風險 (負報酬的標準差)。適合評估不對稱報酬的投資策略。

### Q: 什麼是利潤因子？
A: 利潤因子 = 總盈利 / 總虧損。>1 表示盈利大於虧損，>2 表示很好。如果利潤因子 < 1，表示策略整體虧損。

### Q: 什麼是買入持有基準？
A: 買入持有 (Buy & Hold) 是最簡單的投資策略：在開始時買入並持有到結束。系統會將信號策略的報酬與買入持有對比，顯示超額報酬 (Alpha)。正 Alpha 表示策略跑贏大盤。

### Q: 什麼是組合模擬？
A: 組合模擬將資金平均分配到所有選中的股票，模擬多股票組合的表現。這可以顯示分散投資的效果，以及組合的整體 Sharpe Ratio 和最大回撤。

### Q: 什麼是信心度加權策略？
A: 信心度加權策略根據信號的信心度調整倉位大小。高信心信號 (如 90%) 會投入更多資金 (最多 100%)，低信心信號 (如 50%) 只投入較少資金 (最少 30%)。這可以讓你在更有把握的交易上投入更多。

### Q: 什麼是蒙地卡羅測試？
A: 蒙地卡羅測試隨機翻轉信號 (如 20% 的 Buy/Sell 信號被隨機交換)，然後運行 1000 次模擬。這可以測試策略的穩健性：如果策略在信號被隨機干擾後仍然盈利，表示策略較為可靠。

### Q: 預測準確度如何計算？
A: 系統會驗證歷史預測是否正確：Buy 信號 → N天後收盤價是否上漲？Sell 信號 → N天後收盤價是否下跌？準確度 = 正確預測數 / 總預測數 × 100%。這使用真實價格數據驗證，而非僅用信心度作為代理。

### Q: 勝率和預測準確度有什麼差別？
A: 勝率是指模擬交易中盈利的交易比例 (賣出或持倉到期時計算)。預測準確度是指信號方向是否正確 (價格是否朝預測方向移動)。兩者可能不同，因為勝率還受到交易成本、進出場時機等因素影響。

### Q: 什麼是模型分歧 (Model Disagreement)？
A: 模型分歧是指四個模型 (XGBoost, LightGBM, RandomForest, CatBoost) 預測結果不一致的程度。例如：
- `4/0`：四個模型都認為 Buy → 分歧度 0 (完全一致)
- `3/1`：三個 Buy，一個 Sell → 分歧度 0.25
- `2/2`：兩個 Buy，兩個 Sell → 分歧度 0.5 (五五波)
系統會在分歧度 >= 50% 時強制將信號設為 Hold，避免在模型意見分歧時做出弱勢決策。

### Q: 模型分歧時為什麼要強制 Hold？
A: 當模型意見分歧時 (如 2v2)，表示市場方向不明確。此時做出 Buy 或 Sell 決策風險較高。強制 Hold 可以避免在不確定時刻進場，保護資金安全。儀表板會顯示 ⚠️ 警告標示分歧程度。

### Q: K線圖上的買賣信號怎麼看？
A: K線圖上標示了模型預測的買入 (▲ 綠色) 和賣出 (▼ 紅色) 信號位置。三角形位置對應預測日的價格，您可以直觀看到：信號發出後價格是否朝預測方向移動。例如 Buy 信號後價格上漲，表示預測正確。

### Q: 技術指標的作用是什麼？
A: 技術指標 (RSI、MACD、Stochastic 等) 是模型學習的輸入特徵。儀表板顯示這些指標的最新數值，讓您了解：模型做出 Buy/Sell 決策時，技術面是否支持這個判斷。例如 RSI > 70 (超買) 時出現 Buy 信號，可能需要謹慎。

### Q: 信號確認分析 (Signal Confirmation) 是什麼？
A: 每個 Buy/Sell 信號下方會自動分析當前指標是否支持該信號。例如：
- ✅ RSI 42 偏低 → 支持 Buy
- ❌ MACD -1.06 空頭動能 → 矛盾 Buy
- ➖ ADX 9 盤整 → 信號可靠性降低
最後顯示「幾項支持、幾項中性、幾項矛盾」，幫助快速判斷信號可靠性。Hold 信號不會顯示分析。

### Q: 技術指標是即時計算的嗎？
A: 是的。指標從 yfinance 即時獲取 2 年 OHLCV 數據，透過 `compute_features()` 計算。結果緩存 5 分鐘 (TTL=300s)，避免重複計算。如果今日市場尚未收盤，今日數據的 Close 可能為 NaN，系統會自動跳過該筆數據。

### Q: 滾動準確度怎麼計算？
A: 滾動準確度 = 最近 30 天內正確預測數 / 總預測數 × 100%。驗證方式：Buy 信號 → N天後收盤價是否上漲？Sell 信號 → N天後收盤價是否下跌？這使用真實價格數據，比單看訓練指標 (F1/AUC) 更可靠。

### Q: 如何執行測試？
A: 使用 pytest 執行測試：`python -m pytest tests/ -v`。測試覆蓋環境變數設定、特徵工程、模型訓練、預測上傳等核心功能。

### Q: 測試覆蓋了哪些功能？
A: 共 142 個測試，涵蓋：
- 環境變數載入與驗證 (10 個)
- 技術指標計算：RSI、MACD、ATR、ADX、Stochastic、MFI、Williams %R (17 個)
- 模型訓練：XGBoost、LightGBM、RandomForest、CatBoost (含 early stopping)、SMOTE、Blending、Stacking、Purge/Embargo CV、Walk-forward (23 個)
- 預測功能：日期計算、模型載入、信號判定、上傳、同日去重、動態集成機率 (13 個)
- 擴展特徵：情緒、板塊、沽空、互聯互通、市場狀態、增量學習、動態權重 (43 個)
- 港股交易日曆：週末、公眾假期、fail-open 查詢、下一個交易日 (17 個)
- 模型監控：預測驗證、信心度校準 ECE (8 個)
- Telegram 通知：截斷、啟用/停用 (7 個)
- 儀表板頁面：回測頁面、投資組合頁面 (4 個)

### Q: 15 項擴展特徵是什麼？
A: 擴展特徵分為兩階段新增，從外部數據源獲取額外資訊：

**第一階段 (10 Features)：**
- **情緒分析 (3)**: 從新聞/社群獲取市場情緒分數
- **板塊輪動 (3)**: 追蹤行業板塊ETF動量，判斷資金輪動方向
- **沽空比率 (3)**: 監控沽空活動變化，高沽空可能暗示看跌情緒
- **互聯互通 (1)**: 南向資金流向反映內地投資者情緒

**第二階段 (5 Features)：**
- **市場狀態 (3)**: 使用恒指 MA50/MA200 交叉判斷牛市/熊市/震盪

所有擴展特徵在無法獲取數據時自動回退為預設值，不影響核心功能。

### Q: 情緒分析 (Sentiment) 如何運作？
A: 情緒分析從東方財富 (AKShare) 獲取個股新聞，使用關鍵字匹配計算情緒分數。正面關鍵字 (如「上漲」、「突破」、「利好」) 加分，負面關鍵字 (如「下跌」、「跌破」、「利空」) 扣分。分數範圍 -1 (極度看空) 到 +1 (極度看多)。

**特徵說明：**
| 特徵 | 說明 | 用途 |
|---|---|---|
| `sentiment_5d` | 5天滾動情緒平均 | 短期市場情緒 |
| `sentiment_10d` | 10天滾動情緒平均 | 中期市場情緒 |
| `sentiment_change` | 情緒變化 (5d - 10d) | 情緒動量，正數表示情緒改善 |

**注意事項：**
- 新聞標題比內文更短，關鍵字匹配更精確
- 無新聞時回退為 0 (中性)
- 快取 4 小時，避免重複請求

### Q: 板塊輪動 (Sector) 如何運作？
A: 板塊輪動追蹤 6 個恒生行業 ETF (科技、金融、地產、能源、醫療、消費) 的動量，判斷資金輪動方向。當某板塊動量強於恒指，表示資金流入該板塊。

**板塊 ETF 對照表：**
| 板塊 | ETF 代碼 | 說明 |
|---|---|---|
| 科技 | `3033.HK` | 恒生科技指數ETF |
| 金融 | `3086.HK` | 恒生中國銀行ETF |
| 地產 | `3097.HK` | 恒生物業ETF |
| 能源 | `3046.HK` | 恒生能源ETF |
| 醫療 | `3069.HK` | 恒生醫療保健ETF |
| 消費 | `3053.HK` | 恒生消費ETF |

**特徵說明：**
| 特徵 | 說明 | 用途 |
|---|---|---|
| `sector_momentum_5d` | 5天板塊ETF動量 | 短期板塊輪動 |
| `sector_momentum_20d` | 20天板塊ETF動量 | 中期板塊輪動 |
| `sector_vs_hsi` | 板塊相對恒指表現 | 板塊超額報酬 |

### Q: 沽空比率 (Short Selling) 如何運作？
A: 沽空比率追蹤市場沽空活動變化。高沽空可能暗示看跌情緒，但極端沽空可能觸發軋空 (short squeeze)。使用 yfinance 恒指數據和成交量模式作為代理指標。

**特徵說明：**
| 特徵 | 說明 | 用途 |
|---|---|---|
| `short_sell_ratio` | 即時沽空比率 | 當前市場看空程度 |
| `short_sell_ratio_5d` | 5天滾動沽空比率 | 短期沽空趨勢 |
| `short_sell_ratio_change` | 沽空比率變化 | 沽空動量，正數表示沽空增加 |

**注意事項：**
- 港股沽空數據有延遲 (T+1)，使用成交量模式作為代理
- 極端沽空 (>0.8) 可能觸發軋空，反而是利多信號

### Q: 互聯互通 (Connect Flow) 如何運作？
A: 互聯互通追蹤南向資金 (內地投資者買港股) 的流向。南向資金流入增加時，表示內地投資者看好港股。使用恒指成交量和價格模式作為代理指標。

**特徵說明：**
| 特徵 | 說明 | 用途 |
|---|---|---|
| `southbound_net_5d` | 5天淨南向資金流 | 短期資金流向 |
| `southbound_momentum` | 南向資金動量 | 資金流入加速度 |
| `connect_sentiment` | 互聯互通市場情緒 | 內地投資者情緒 |

**情緒分數計算邏輯：**
| 條件 | 分數 | 說明 |
|---|---|---|
| HSI 5日報酬 > 1% | +0.3 | 恒指溫和上漲 |
| HSI 5日報酬 > 3% | +0.5 | 恒指強勢上漲 |
| HSI 5日報酬 < -1% | -0.3 | 恒指溫和下跌 |
| HSI 5日報酬 < -3% | -0.5 | 恒指強勢下跌 |
| 上漲 + 成交量 > 1.5倍均量 | +0.6 | 放量上漲，強勢信號 |
| 下跌 + 成交量 > 1.5倍均量 | -0.6 | 放量下跌，弱勢信號 |

### Q: 增量學習 (Online Learning) 如何運作？
A: 增量學習允許模型在不完全重訓的情況下，用近期數據進行增量更新。當上次全量訓練超過 7 天時，系統會自動使用最近 60 天數據更新模型權重，節省時間和計算資源。

**運作機制：**
1. **觸發條件**: 上次全量訓練 > 7 天前
2. **訓練數據**: 最近 60 天歷史數據
3. **更新方式**: 使用 warm-start (熱啟動) 載入舊模型權重，繼續訓練
4. **模型保存**: 更新後的模型覆蓋當前模型

**注意事項：**
- 目前預設關閉 (USE_ONLINE_LEARNING=False)
- 增量學習可能導致模型漂移，建議定期全量重訓
- 僅更新 XGBoost 和 LightGBM 模型

### Q: 動態權重 (Dynamic Weighting) 如何運作？
A: 動態權重追蹤每個模型 (XGBoost/LightGBM/RandomForest/CatBoost) 的近期表現，使用 EMA (指數移動平均) 調整集成權重。表現較好的模型獲得較高權重，使集成預測更準確。

**運作機制：**
1. **權重初始化**: 新股票/時間範圍使用等權重 (各 25%)
2. **EMA 更新**: `新權重 = α × 近期表現 + (1-α) × 舊權重`
3. **權重正規化**: 確保所有權重總和為 1
4. **最低權重**: 每個模型最低權重 10%，避免完全忽略

**EMA 衰減因子：**
- α = 0.3 (預設)：較重視近期表現
- α = 0.1：較重視歷史表現
- α = 0.5：平衡近期與歷史

**注意事項：**
- 目前預設關閉 (USE_DYNAMIC_WEIGHTING=False)
- 權重儲存在 `models/dynamic_weights.json`
- 每次預測後自動更新權重
- **僅適用於 Voting 模式。** Stacking 與 Blending 的元模型本身就是「已學習的組合器」，若手動重新加權子模型，等同丟棄實際訓練並儲存的那個模型。這兩種模式一律沿用模型自身的 `predict_proba`，動態權重僅用於追蹤各子模型的準確度以供展示。

### Q: 市場狀態偵測如何影響預測？
A: 市場狀態分為三種：牛市 (MA50>MA200)、熊市 (MA50<MA200)、震盪 (信號混合)。牛市中 Buy 信號更可靠，熊市中 Sell 信號更可靠。儀表板會顯示當前狀態 (🟢/🔴/🟡)，供參考。

## 近期更新

### 新增功能 (2026-09-15)

#### 第一階段：數據特徵 — 10 項新特徵

| 特徵 | 模組 | 說明 |
|---|---|---|
| `sentiment_5d` | `src/sentiment.py` | 5天滾動新聞情緒分數 (東方財富) |
| `sentiment_10d` | `src/sentiment.py` | 10天滾動新聞情緒分數 |
| `sentiment_change` | `src/sentiment.py` | 情緒變化 (5天 vs 10天) |
| `sector_momentum_5d` | `src/sector.py` | 5天板塊ETF動量 (3033.HK, 3086.HK, 3046.HK, 3069.HK, 3053.HK, 3097.HK) |
| `sector_momentum_20d` | `src/sector.py` | 20天板塊ETF動量 |
| `sector_vs_hsi` | `src/sector.py` | 板塊相對恒指表現 |
| `short_sell_ratio` | `src/short_selling.py` | 估算沽空比率 (基於價格/成交量模式) |
| `short_sell_ratio_5d` | `src/short_selling.py` | 5天滾動沽空比率 |
| `short_sell_ratio_change` | `src/short_selling.py` | 沽空比率變化 |
| `southbound_net_5d` | `src/connect_flow.py` | 5天淨南向資金流 |
| `southbound_momentum` | `src/connect_flow.py` | 南向資金動量 |
| `connect_sentiment` | `src/connect_flow.py` | 互聯互通市場情緒 |

#### 第二階段：模型特徵 — 3 項新特徵

| 特徵 | 模組 | 說明 |
|---|---|---|
| `market_regime` | `src/regime.py` | 市場狀態：0=熊市, 1=震盪, 2=牛市 |
| `regime_confidence` | `src/regime.py` | 狀態分類信心度 |
| `hsi_trend_50_200` | `src/regime.py` | 恒指50日均線 vs 200日均線比率 |

#### 第三階段：儀表板 — 2 個新頁面

| 頁面 | 檔案 | 說明 |
|---|---|---|
| 回測 | `app/pages/2_backtest.py` | 資金曲線、回撤、交易記錄、對比買入持有 |
| 投資組合 | `app/pages/3_portfolio.py` | 持倉總覽、信號/信心度分佈、風險暴露 |

#### 模型改進

| 功能 | 檔案 | 說明 |
|---|---|---|
| 增量學習 | `src/online_learner.py` | 增量學習，熱啟動更新模型 |
| 動態權重 | `src/dynamic_weighting.py` | 基於近期表現的動態集成權重調整 |
| 市場狀態顯示 | `app/streamlit_app.py` | 信號卡片和模型表現分頁顯示市場狀態 |
| Tree Visualization | `src/train_model.py` | 匯出 VotingClassifier 子模型影像至 `models/trees/`（RF=樹結構，XGB/LGB/CB=特徵重要性，純 matplotlib 無需 Graphviz） |
| Parallel Data Reuse | `src/train_model.py` | 獲取一次訓練數據，3 個時間範圍共享 — 快 ~60-70% |
| Correlation Threshold | `src/train_model.py` | 特徵相關性過濾閾值從 0.9 提高至 0.95，保留更多有效特徵 |
| `^HSTECH` Removed | `src/connect_flow.py` | 移除 `^HSTECH` (Yahoo Finance 404 錯誤，計算中未使用) |

#### 模型穩健性改進 (2026-09-21)

| 功能 | 檔案 | 說明 |
|---|---|---|
| Purge/Embargo CV | `src/train_model.py` | `_purged_splits()` — TimeSeriesSplit 加入 purge 視窗 + 1天 embargo，防止標籤視窗重疊造成訓練-驗證洩漏 |
| Class-weight 開關 | `src/train_model.py` | `USE_CLASS_WEIGHTS` 環境變數，可獨立切換 scale_pos_weight / auto_class_weights (配合 SMOTE 使用時通常無效) |
| Walk-forward Backtest | `src/train_model.py` | `_walk_forward_backtest()` — 訓練後自動在 purged 擴展窗口上回測，儲存 CSV + 圖表至 `models/` |
| 同日去重 | `src/predict_upload.py` | `upload_to_supabase()` — 查詢既有 (stock_code, prediction_date, timeframe)，改為 UPDATE 而非重複 INSERT |
| 真實信心度校準 | `src/model_monitoring.py` | `calculate_calibration()` — 使用真實價格驗證計算 ECE (Expected Calibration Error) + 校準曲線 |
| 真實南向資金流 | `src/connect_flow.py` | `_fetch_real_southbound()` — 從 AKShare `stock_hsgt_hist_em` 獲取真實南向資金數據，yfinance 作為 fallback |
| 崩潰安全清理 | `src/train_model.py` | `train_all_models()` — try/finally 確保 `_shared_training_data.pkl` 暫存檔在異常時也能清理 |
| pct_change 修正 | `src/*.py` | 所有 `pct_change()` 呼叫加入 `fill_method=None`，消除 pandas FutureWarning + 避免缺口日幻影報酬 |
| auto_adjust 固定 | `src/*.py` | 所有 `yf.download()` 統一 `auto_adjust=False`，保留未調整價格 (與訓練數據一致) |

#### 通知與運維 (2026-09-21)

| 功能 | 檔案 | 說明 |
|---|---|---|
| Telegram 通知 | `src/notifier.py` | 訓練或預測失敗時發送 Telegram 通知 (可選，留空停用) |
| 動態集成機率 | `src/predict_upload.py` | `_dynamic_ensemble_proba()` — 根據近期準確度動態調整子模型權重，使用 EMA 更新 |

#### 新增環境變數

```env
# 第一階段
USE_SENTIMENT=True     # 新聞情緒特徵
USE_SECTOR=True        # 板塊輪動特徵
USE_SHORT_SELL=True    # 沽空比率特徵
USE_CONNECT=True       # 南向資金流特徵

# 第二階段
USE_ONLINE_LEARNING=False   # 增量模型更新
USE_REGIME=True             # 市場狀態偵測
USE_DYNAMIC_WEIGHTING=False # 動態集成權重

# 穩健性改進
USE_CLASS_WEIGHTS=True      # 類別不平衡權重 (SMOTE=True 時通常無效)
USE_WALK_FORWARD=True       # 訓練後走動前推回測

# 通知 (可選，留空停用)
TELEGRAM_BOT_TOKEN=         # Telegram Bot Token
TELEGRAM_CHAT_ID=           # Telegram Chat ID
```

**無需資料庫變更** — 所有 15 項新特徵在訓練和預測時即時計算，不會存入資料庫。`stock_predictions` 表結構保持不變。

**新增 8 個測試檔案** — 58 個新測試，全部 115 個測試通過。

### 改進項目 (2026-09-12)

| 改進 | 說明 |
|---|---|
| **分頁式儀表板** | 預測儀表板重構為 5 個分頁：信號總覽、K線與指標、信心度趨勢、預測記錄、模型表現 |

### 改進項目 (2026-09-11)

| 改進 | 說明 |
|---|---|
| **K線圖 (含買賣信號)** | 新增互動式K線圖，標示模型預測的買入(▲)/賣出(▼)信號位置，支援自選股票和時間範圍 (30/60/90/180天) |
| **技術指標展示** | 新增技術指標面板，顯示 RSI、MACD、Stochastic、ADX、MFI、布林帶寬、ATR、量比等最新數值，作為信號依據 |
| **信號確認分析** | 每個 Buy/Sell 信號下方自動分析指標 alignment，顯示「幾項支持/矛盾/中性」及每個指標的具體判斷 |
| **滾動準確度追蹤** | 新增30天滾動窗口計算真實預測準確度，驗證 Buy 後價格是否上漲、Sell 後價格是否下跌 |
| **訓練指標展示** | 新增訓練指標面板，顯示各股票各時間範圍的 F1 Score、AUC Score、冠軍模型類型 |
| **Bug Fix: MFI 缺失** | 修正 `get_latest_indicators()` 回傳字典缺少 `mfi` 鍵，導致 MFI 永遠顯示 `—` |
| **Bug Fix: MA50 偏離** | 修正 MA50 偏離顯示錯誤 (原始值 -0.05% → 正確值 -4.85%)，因小數未乘以 100 |
| **Bug Fix: 準確度顯示** | 修正滾動準確度顯示 5000.0% (因 `:.1%` 格式誤將百分比當小數處理) |
| **Bug Fix: 鍵名錯誤** | 修正 `total_predictions`/`correct_predictions` → `total`/`correct` (與 `calculate_accuracy` 回傳值一致) |
| **NaN 資料處理** | 修正 yfinance 今日數據 Close 為 NaN 導致所有指標顯示 `—`，改為先 `dropna(subset=["Close"])` |

**無資料庫變更** — 所有功能讀取現有 `stock_predictions` 表或即時計算。

#### Bug Fixes (2026-09-15)

| Bug | 模組 | 根本原因 | 修正 |
|---|---|---|---|
| **情緒: 0 articles** | `src/sentiment.py` | `str(int("0700"))` → `"700"`, AKShare 需要 5 位格式 | 使用 `.zfill(5)` → `"00700"` |
| **情緒: all scores = 0** | `src/sentiment.py` | 日期欄位 `'发布时间'` 未偵測 → 選擇 `'關鍵詞'` | 新增 `'时间'`/`'時間'` 到日期欄位檢查 |
| **情緒: all scores = 0** | `src/sentiment.py` | 文字欄位首先匹配標題，太短無法匹配關鍵字 | 優先使用內容 (`'新闻内容'`) 而非標題 |
| **沽空: timedelta error** | `src/short_selling.py` | `fetch_stock_short_selling(code, days=30)` — 函數期望 `years` | 改為 `years=1` |
| **板塊 ETF: delisted** | `src/sector.py` | `3022.HK` (金融) 在 Yahoo Finance 已下架 | 改為 `3086.HK` (恒生中國銀行) |
| **板塊 ETF: delisted** | `src/sector.py` | `3048.HK` (地產) 在 Yahoo Finance 已下架 | 改為 `3097.HK` (恒生物業) |

### 修改的檔案
- `app/streamlit_app.py` — 分頁式儀表板重構；新增 K線圖、技術指標、信號確認分析、滾動準確度、訓練指標展示；修正 MFI、MA50、準確度顯示 bug

### 改進項目 (2026-09-10)

| 改進 | 說明 |
|---|---|
| **CatBoost 模型** | 新增 CatBoost 作為第4個模型選項，通常在金融數據上表現更好 |
| **Blending 集成** | 新增 Blending 模式 (out-of-fold stacking)，通常比 Voting 更準確 |
| **平行訓練** | 時間範圍 (1d, 5d, 20d) 平行訓練，速度提升 ~3x |
| **平行預測** | 多支股票預測平行處理，大幅提升預測速度 |
| **模型比較表** | 訓練時顯示各模型 F1 分數比較，清楚標示贏家 |
| **模型分歧檢測** | 當模型意見分歧 >= 50% 時強制 Hold，顯示分歧程度 (如 2/2) |
| **CatBoost 優化** | 降低記憶體使用 (depth 4-6, iterations 200-300, early_stopping_rounds=30, thread_count=4) |
| **GPU 支援** | 新增 `USE_GPU` 環境變數，可選擇使用 GPU 加速 CatBoost 訓練 |
| **每日批次檔** | 改進 `run_daily.bat` 顯示進度訊息，修復 Windows 相容性問題 |
| **單元測試** | 新增 51 個測試，覆蓋設定、特徵工程、模型訓練 (含 early stopping)、預測功能 |
| **新增環境變數** | `USE_CATBOOST=True`, `USE_BLENDING=False`, `USE_GPU=False` |

### 修改的檔案
- `src/train_model.py` — CatBoost、Blending、平行訓練、模型比較表、GPU 偵測、記憶體優化
- `src/predict_upload.py` — 平行預測多支股票、模型分歧計算、特徵對齊修正
- `config.py` — 新增 USE_CATBOOST、USE_BLENDING、USE_GPU 環境變數
- `run_daily.bat` — 改進進度顯示、修復 Windows 相容性
- `.env.example` — 新增 USE_GPU 文件
- `requirements.txt` — 新增 catboost>=1.2.0、pytest>=8.0.0
- `app/streamlit_app.py` — 顯示模型分歧警告
- `migrate_disagreement.sql` — 新增資料庫遷移腳本
- `tests/` — 新增測試目錄與 4 個測試檔案

### 改進項目 (2026-09-08)

| 改進 | 說明 |
|---|---|
| **真實準確度驗證** | model_monitoring.py 現在使用實際價格數據驗證預測，而非僅用信心度作為代理 |
| **回測引擎重寫** | Backtester 現在實際模擬策略，計算真實回報、勝率、Sharpe Ratio |
| **Win Rate 修正** | 模擬結束時若仍持有股票，會計算未實現盈虧並計入勝率 |
| **風險指標** | 新增 Sharpe Ratio、Sortino Ratio、利潤因子、平均持倉天數 |
| **基準對比** | 新增買入持有 (Buy & Hold) 基準，顯示策略超額報酬 (Alpha) |
| **預測準確度儀表板** | 顯示各股票各時間範圍的真實預測準確度，含長條圖 |
| **組合模擬** | 多股票組合模擬，資金平均分配，顯示組合表現 |
| **信心度加權策略** | 根據信號信心度調整倉位大小 (30%-100%)，高信心=大倉位 |
| **蒙地卡羅測試** | 隨機翻轉信號 1000 次，顯示報酬分佈、獲利機率、風險指標 |
| **yfinance 優先** | 資料來源改為 yfinance 優先，akshare 作為備援 |

### 修改的檔案
- `src/simulator.py` — 新增風險指標、基準對比、組合模擬、信心度加權、蒙地卡羅
- `src/model_monitoring.py` — 重寫 calculate_accuracy 使用真實價格驗證、重寫回測引擎
- `app/pages/1_💰_投資模擬器.py` — 新增風險指標顯示、基準對比、準確度分析、進階功能
- `src/data_fetcher.py` — yfinance 優先，akshare 備援

### 改進項目 (2026-09-04)

| 改進 | 說明 |
|---|---|
| **投資模擬器** | 新增 Streamlit 模擬頁面，可自訂日期範圍、資金、時間範圍，模擬跟單收益 |
| **交易成本** | 模擬包含佣金 0.1% + 印花稅 0.13%，計算淨收益 |
| **多頁面導航** | Streamlit 側邊欄自動顯示頁面導航 (預測儀表板 + 投資模擬器) |

### 修改的檔案
- `src/simulator.py` — 新增投資模擬引擎
- `app/pages/1_💰_投資模擬器.py` — 新增投資模擬互動頁面

### 改進項目 (2026-09-03)

| 改進 | 說明 |
|---|---|
| **日誌系統** | 全面使用 `setup_logger()` 取代 `print()`，統一日誌格式 |
| **單例模式** | Supabase 客戶端改為單例模式，避免重複連接 |
| **勝率計算修正** | `get_win_rate()` 改為驗證實際價格變動 (之前返回虛假數據) |
| **MFI 向量化** | MFI 計算從 Python 迴圈改為 NumPy 向量化運算 (速度提升 ~10x) |
| **環境變數檢查** | 啟動時自動檢查 `.env` 檔案是否存在，缺失時提供清楚錯誤訊息 |
| **依賴版本鎖定** | requirements.txt 加入版本上限 (`<2.0.0`)，防止未來不相容更新 |
| **型別標註** | cleanup_old.py, predict_upload.py 新增型別提示，提升程式碼可維護性 |

### 修改的檔案
- `config.py` — 新增 `.env` 檔案存在檢查
- `src/cleanup_old.py` — 使用 logger、型別標註、新增刪除前記錄筆數顯示
- `src/predict_upload.py` — 單例 Supabase 客戶端、修正勝率計算、型別標註
- `src/feature_engineering.py` — MFI 計算向量化
- `src/train_model.py` — 新增文件字串
- `requirements.txt` — 版本鎖定、分類整理

![screen-cap1](screen-cap1.png)
![screen-cap2](screen-cap2.png)
![screen-cap3](screen-cap3.png)
![screen-cap4](screen-cap4.png)
![screen-cap5](screen-cap5.png)

## 授權

本專案僅供學習和研究使用，不構成任何投資建議。投資有風險，入市需謹慎。

> **Warning:** 過去表現不代表未來結果。本系統的所有回測和模擬結果僅供參考，不應作為實際投資決策的依據。
