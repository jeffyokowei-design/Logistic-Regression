# Logistic Regression Learning Simulator

這是一個可直接部署到 GitHub Pages 的純前端 Logistic Regression 教學工具。

## 功能

- 可編輯訓練資料表
- 預設 6 個特徵欄位與 10 筆資料
- 可新增特徵欄位與資料列
- 可刪除資料列與重設資料
- 使用 Min-Max Normalization
- 逐筆顯示 Logistic Regression 訓練計算過程
- 顯示每一步的權重與偏差更新
- 顯示訓練結果總表
- 顯示最終模型
- 提供新資料預測功能

## 技術

- HTML5
- CSS3
- Vanilla JavaScript ES6
- 無後端
- 無資料庫
- 所有計算皆在瀏覽器端完成

## 使用方式

1. 開啟 `index.html`
2. 修改學習率與資料表內容
3. 點擊「開始訓練」
4. 查看標準化資料、逐筆訓練過程、結果總表與最終模型
5. 在「新資料預測」區輸入資料並點擊「預測」

## GitHub Pages 部署

將以下檔案上傳到 GitHub repository：

- `index.html`
- `style.css`
- `script.js`
- `README.md`

在 repository 的 Settings > Pages 中選擇部署分支，即可直接使用。
