# 專案執行計畫：Danbooru 動漫角色分類分析

## 第一階段：數據清洗與標註（Data Cleanup）
爬蟲下來的原始數據通常很髒，這是報告中「數據集文檔」的重要部分。
1.  **過濾標籤雜訊**：Danbooru 有許多低品質圖或同人圖，需剔除損壞檔案。
2.  **處理類別不平衡**：確保你選定的角色（Tags）樣本數相對均勻。
3.  **定義標籤**：將多標籤數據轉化為單一角色分類（Classification）。
4.  **劃分資料集**：記錄你的 Cross-validation 策略（建議 K-fold, K=5）。

---

## 第二階段：模型選擇（Algorithms）
根據規定，你必須選擇**兩種**模型：

1.  **傳統機器學習模型（必須有一項）**：
    *   **建議**：Random Forest 或 SVM。
    *   **特徵提取**：因為傳統模型不能直接吃圖片，你需要手動提取特徵（如：Color Histograms、HOG 或是利用預訓練 CNN 提取出的 Feature Vector）。
2.  **深度學習模型（最多一項）**：
    *   **建議**：ResNet50 或 EfficientNet（可以使用預訓練權重，但需註明）。

---

## 第三階段：核心實驗設計（Experiments）
這是作業要求的精華部分，請務必針對以下四點設計實驗對照組：

### 1. 數據量對效能的影響 (Impact of Data Amount)
*   **實驗方法**：分別使用 20%、50%、80%、100% 的訓練數據來訓練模型。
*   **觀察重點**：傳統模型和深度學習模型誰在小數據量下表現更好？數據量增加時，曲線是否趨於飽和？

### 2. 數據平衡與權重 (Data Balance & Composition)
*   **實驗方法**：
    *   對照組 A：原始比例數據（通常會有某個角色特別多）。
    *   對照組 B：使用 **Class Weighting**（損失函數加權）或 **SMOTE**（過採樣）。
*   **觀察重點**：在少數類別（Minority classes）的 Recall 是否有提升？

### 3. 數據增強的有效性 (Data Augmentation)
*   **實驗方法**：
    *   對照組 A：僅縮放（Resize）圖片。
    *   對照組 B：加入翻轉、旋轉、亮度調整、隨機裁切。
*   **觀察重點**：動漫圖片的構圖較固定，數據增強是否真的能顯著提升 Accuracy？

### 4. 特徵降維分析 (Dimensionality Reduction)
*   **實驗方法**：
    *   在訓練傳統模型前，先對特徵進行 **PCA**（主成分分析）降維。
    *   比較「原始高維特徵」vs「降維後特徵」的訓練速度與準確率。
*   **觀察重點**：保留多少百分比的變異量（Variance）就能維持性能？

---

## 第四階段：評估指標（Metrics & Analysis）
實驗完成後，請整理成以下格式：
1.  **表格化數據**：列出各實驗的 Accuracy, F1-score, AUROC。
2.  **視覺化圖表**：
    *   **混淆矩陣 (Confusion Matrix)**：分析哪兩個動漫角色最常被認錯（可能因為畫風相似？）。
    *   **訓練曲線**：Loss 與 Accuracy 的變化。

---

## 第五階段：報告撰寫要點（Submission Prep）
在撰寫那 10 頁 PDF 時，請特別注意以下「助教加分項」：

*   **討論區 (Discussion)**：
    *   解釋為什麼某個模型失敗（例如：傳統模型無法處理過於複雜的線條特徵）。
    *   討論 Danbooru 標籤的侷限性（標籤是人貼的，可能存在主觀偏差）。
*   **GitHub 整理**：
    *   上傳數據集（或提供下載腳本）。
    *   **README 必寫**：清楚說明如何跑你的程式碼來重現實驗結果。
*   **格式檢查**：
    *   確認字體大小（內文 12pt, 表格 10pt）。
    *   確認所有圖表都不是截圖，而是清晰的圖檔或手繪表格。

---

## 專案程式結構

```text
HW1/
├─ data/
│  ├─ raw/
│  └─ processed/
├─ outputs/
├─ scripts/
│  ├─ prepare_dataset.py
│  └─ run_experiments.py
├─ src/
│  └─ anime_classifier/
│     ├─ data.py
│     ├─ deep_learning.py
│     ├─ evaluation.py
│     ├─ experiments.py
│     ├─ features.py
│     └─ traditional.py
└─ requirements.txt
```

## 已完成的實驗程式

目前已建立以下能力：

1. 從 `data/raw` 自動重建 `data/processed/train` 與 `data/processed/val`。
2. 自動輸出 `manifest.csv` 與 `folds.json`，方便報告記錄資料切分方式。
3. 傳統模型基線：`SVM`。
4. 傳統模型特徵：`Color Histogram + HOG`。
5. 深度學習基線：`EfficientNet-B0`。
6. 實驗自動跑四組對照：
     - 資料量影響
     - 類別權重
     - 資料增強
     - PCA 降維
7. 自動輸出：
     - `summary.csv`
     - `summary.json`
     - 混淆矩陣
     - 訓練曲線
     - 資料量效果圖

## 安裝

建議先建立虛擬環境，再安裝套件：

```bash
pip install -r requirements.txt
```

## 使用方式

### 1. 從 raw 資料建立 processed 資料

當 `data/raw` 下載完成後，先執行：

```bash
python scripts/prepare_dataset.py \
    --raw-dir data/raw \
    --processed-dir data/processed \
    --val-ratio 0.2 \
    --min-images-per-class 5 \
    --k-folds 5
```

這會：

1. 重新切出 train/val。
2. 產生 `data/processed/manifest.csv`。
3. 產生 `data/processed/folds.json`。
4. 產生 `outputs/prepare_dataset_report.json`。

### 2. 執行完整實驗

```bash
python scripts/run_experiments.py \
    --data-root data/processed \
    --output-dir outputs/experiments \
    --traditional-model svm \
    --cnn-backbone efficientnet_b0 \
    --epochs 5 \
    --batch-size 64
```

