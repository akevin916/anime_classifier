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
