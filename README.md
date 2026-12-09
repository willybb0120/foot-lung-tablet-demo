# 足印心肺功能預測：平板離線 Demo

**基於足印影像與生理訊號之心肺功能智慧預測系統**（逢甲大學跨領域畢業專題）的平板展示版。
只要一台平板、一個網頁，就能完成「拍照 → 腳部分割 → 量測 → 預測 FEV1/FVC」全流程。所有運算都在平板瀏覽器本機執行，照片不會上傳。

👉 線上 Demo（開啟 GitHub Pages 後）：https://willybb0120.github.io/foot-lung-tablet-demo/

## 流程

1. 拍照或選照片（整張腳印紙入鏡、正上方拍攝、腳趾朝上）
2. **整腳 UNet** 分割左右腳：`docs/models/unet_foot_fp16.onnx`（由 `best_model_phase1_foot.pth` 轉出，fp16，27 MB）
3. 幾何量測（每隻腳）：
   - **L1 / R1 腳長**：沿腳的主軸（PCA）從腳跟到腳趾的長度
   - **L2 / R2 最寬處**：垂直主軸的最大寬度（通常在前掌）
   - **L3 / R3 腳跟寬**：腳跟端 1/3 內的最大寬度
4. 像素→公分：預設假設照片寬度 = A3 紙長邊 42 cm，可改 A4 或用「點兩點」手動校正
5. 輸入身高、體重 → **TabPFN 蒸餾 MLP**（8→10→5→2，`docs/models/lung_student.json`）輸出 FEV1、FVC

量測值都可以在畫面上手動修改後再預測。

## 專案結構

```
docs/                 網頁本體（GitHub Pages 從這裡提供）
  index.html app.js style.css sw.js manifest.webmanifest
  models/             unet_foot_fp16.onnx、lung_student.json
  vendor/             onnxruntime-web 1.31.1（MIT License, © Microsoft）
  sample/foot.jpg     範例足印（已遮蔽手寫編號）
models/               lung_student.onnx / .json（蒸餾 MLP）
tools/                model_defs.py（模型結構）、convert_models.py（.pth → 網頁用檔案）
```

## 開啟 GitHub Pages

1. Settings → General → 最下方 Danger Zone → **Change visibility → Public**（免費帳號的 Pages 需要公開 repo）
2. Settings → **Pages** → Source：Deploy from a branch → Branch：`main`、資料夾 `/docs` → Save
3. 1～2 分鐘後開啟 https://willybb0120.github.io/foot-lung-tablet-demo/

Pages 是 HTTPS，第一次開啟（約 70 MB）後會由 service worker 快取，之後可離線使用；瀏覽器選單「加入主畫面」即可當 App 用。

## 本機測試

```bash
cd docs
python3 -m http.server 8000
```

平板與電腦連同一個 Wi-Fi，平板開 `http://<電腦IP>:8000`。

## 重新產生模型檔

```bash
pip install torch onnx onnxruntime onnxconverter-common numpy
python tools/convert_models.py best_model_phase1_foot.pth lung_regression_student.pth docs/models/
```

## 驗證結果（headless Chromium 模擬 iPad Pro 11，範例圖、身高 160、體重 55）

| 解析度 | UNet 時間（單執行緒 CPU） | L1 / L2 / L3（cm） | FEV1 / FVC（L） |
|---|---|---|---|
| 640 | 約 12 秒 | 22.68 / 8.17 / 5.21 | 3.16 / 3.53 |
| 448（預設） | 約 6 秒 | 22.64 / 8.19 / 5.28 | 3.15 / 3.53 |
| 320 | 約 3 秒 | 22.56 / 8.30 / 4.88 | 3.15 / 3.53 |

支援 WebGPU 的瀏覽器會自動改用 GPU，速度會快很多。

## 待確認的假設

- **L1–L3 的定義**依手寫 FPGA 流程與訓練資料平均值推測（實測 L3/L1 = 0.22，訓練平均 0.219；L2/L1 = 0.35，訓練平均 0.386），請與原始量測方式核對。
- **比例尺**預設照片剛好拍滿 A3 紙寬；實際使用建議在紙上放尺，用「點兩點校正」。
- **MLP 激活函數** checkpoint 未儲存，假設 ReLU。
- 畫面左邊的腳視為左腳，不對時按「左右腳對調」。

> 研究展示用途，非醫療診斷。
