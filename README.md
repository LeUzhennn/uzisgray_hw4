# ✍️ 手寫數字辨識 Web App

這是一個使用 Streamlit 建立的互動式網頁應用程式，可以即時辨識使用者在畫布上書寫的數字（0-9）。專案內建了兩種不同的神經網路模型，讓使用者可以比較其辨識效果。

## ✨ 主要功能

- **互動式畫布**：提供一個 280x280 的畫布，讓使用者可以用滑鼠自由書寫數字。
- **即時辨識**：在書寫完成後，應用程式會立即進行預測，並顯示辨識結果與信心分數。
- **模型切換**：使用者可以在側邊欄的下拉選單中，自由切換兩種不同的辨識模型：
    - **CNN (卷積神經網路)**：專為圖像設計，辨識準確率較高。
    - **FCN (全連結神經網路)**：一個較基礎的神經網路模型。
- **視覺化分析**：以長條圖顯示模型對於 0-9 所有數字的預測機率分佈。
- **預處理預覽**：顯示經過預處理後，實際輸入模型的 28x28 圖像，方便使用者了解資料處理流程。

## 🚀 如何執行

### 1. 環境設定

首先，建議建立一個 Python 虛擬環境，並安裝所需的套件。

```bash
# 建立並啟用虛擬環境 (以 venv 為例)
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 安裝依賴套件
pip install -r requirements.txt
```

### 2. 訓練模型

專案提供了訓練腳本 `train_mnist.py` 來產生 CNN 模型。
*注意：為了讓模型切換功能正常運作，請確保您的資料夾中同時存在 `mnist_cnn.h5` (由 `train_mnist.py` 產生) 和 `mnist_fcn.h5` (由舊版腳本產生) 這兩個檔案。*

執行以下指令以產生 CNN 模型：
```bash
python train_mnist.py
```

### 3. 啟動應用程式

完成以上步驟後，執行以下指令來啟動 Streamlit 應用程式：

```bash
streamlit run app.py
```

應用程式將會在您的瀏覽器中自動開啟。

## 📁 檔案結構

- `app.py`: Streamlit 應用程式的主要程式碼。
- `train_mnist.py`: 用於訓練 CNN 模型的 Python 腳本。
- `requirements.txt`: 專案所需的 Python 套件列表。
- `mnist_cnn.h5`: 預訓練的卷積神經網路 (CNN) 模型檔案。
- `mnist_fcn.h5`: 預訓練的全連結神經網路 (FCN) 模型檔案。
