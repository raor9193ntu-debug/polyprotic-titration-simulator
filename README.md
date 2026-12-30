# 多質子酸鹼滴定曲線與物種分布數值模擬暨實驗數據擬合系統

**Polyprotic Acid-Base Titration Simulator & Experimental Data Fitting Toolkit**

本專題以分析化學之嚴謹熱力學平衡方程式為核心，搭配自主實作之 Python 數值解根、非等距中央差分微分與非線性最小平方最佳化演算法，建立一套**不依賴課本分段近似公式**的通用 $n$ 元酸鹼滴定數值模擬與實驗數據反推系統，並提供基於 Streamlit 的互動式操作介面。

---

## 目錄
1. [程式功能與目的](#1-程式功能與目的)
2. [主要原理與理論依據](#2-主要原理與理論依據)
3. [安裝與使用方式](#3-安裝與使用方式)
4. [執行成果展示](#4-執行成果展示)
5. [程式架構說明（與理論原理對應）](#5-程式架構說明與理論原理對應)
6. [參考資料來源](#6-參考資料來源)

---

## 1. 程式功能與目的

### 專題目的與欲解決的問題
在普通化學與分析化學實驗中，計算多質子酸（如磷酸 $\mathrm{H_3PO_4}$、檸檬酸 $\mathrm{H_3Cit}$、碳酸 $\mathrm{H_2CO_3}$ 或胺基酸）在滴定過程中的 $\mathrm{pH}$ 變化，通常依賴課本提供的分段近似公式（如弱酸 $\sqrt{K_a C_a}$、Henderson-Hasselbalch 緩衝公式、兩性中間點 $\frac{1}{2}(\mathrm{p}K_{a,k}+\mathrm{p}K_{a,k+1})$ 或忽略水自身解離）。然而，在下列實務情境下，傳統近似法會產生超過 $1.0\ \mathrm{pH}$ 的顯著誤差：
* **樣品濃度極稀**（如 $C_a \le 10^{-4}\ \mathrm{M}$）：水的自身解離 $K_w$ 貢獻不可忽略。
* **相鄰解離常數過近**（如檸檬酸 $\mathrm{p}K_a = 3.13, 4.76, 6.40$，間距僅約 $1.6$）：相鄰緩衝區高度重疊，前兩階當量點消失。
* **當量點鄰域與過弱解離階**（如磷酸 $\mathrm{p}K_{a3} = 12.375$）：受水的拉平效應影響，簡化公式完全失效。

此外，實驗課學生量測真實滴定曲線後，常缺乏工具能同時精準定位反曲點，並從含雜訊的實驗點反推未知樣品的準確濃度 $C_a$ 與各階 $\mathrm{p}K_a$。

### 主要程式功能
1. **通用 $n$ 元酸鹼嚴謹數值模擬引擎**：內建 10 種常見酸、鹼、兩性胺基酸與四元配位劑（EDTA），並支援使用者自訂任意 $n$ 元體系；完整計入稀釋效應、水自身解離與溫度修正 $K_w(T)$。
2. **自主實作 $\mathrm{pH}$ 空間混合解根器與演算法基準測試**：實作安全守護混合牛頓–二分法（Hybrid Newton-Bisection），並與純二分法、阻尼牛頓法及線性 $[\mathrm{H}^+]$ 空間牛頓法進行收斂率與速度對照。
3. **多維度化學分析與當量點自動定位**：以二階中央差分計算 $d\mathrm{pH}/dV$ 與 $d^2\mathrm{pH}/dV^2$ 自動定位當量點，並繪製物種分率圖（$\alpha$-fraction）、對數濃度圖（Sillén Diagram）與嚴謹 Van Slyke 緩衝容量曲線 $\beta$。
4. **嚴謹解 vs. 課本近似法誤差量化比較**：即時計算全曲線誤差分布、最大誤差、MAE 及誤差大於 $0.1\ \mathrm{pH}$ 之比例。
5. **實驗 CSV 數據匯入與非線性迴歸反推**：以多起點 Trust-Region Reflective 最佳化自動反推未知樣品濃度 $C_a$ 與各階 $\mathrm{p}K_a$，並計算 95% 信賴區間、判定係數 $R^2$、RMSE 與殘差分布圖。
6. **Streamlit 互動式網頁介面與一鍵匯出**：支援即時調參、上傳 CSV 與匯出高解析度 PNG 圖表及模擬數據表。

---

## 2. 主要原理與理論依據

### 2.1 通用多質子酸鹼系統之質量平衡與物種分率（Log-Sum-Exp 穩定演算法）

考慮任意 $n$ 質子酸鹼體系，令完全質子化態（$j=0$）之電荷為 $z_0$，第 $j$ 階去質子化態（$j = 0, 1, \dots, n$）之電荷為 $z_j = z_0 - j$。各階逐級酸解離常數定義為：

$$
K_{a,k} = \frac{[\mathrm{H}^+]\,[\mathrm{H}_{n-k}\mathrm{A}^{z_k}]}{[\mathrm{H}_{n-k+1}\mathrm{A}^{z_{k-1}}]}, \quad \mathrm{p}K_{a,k} = -\log_{10} K_{a,k}, \quad k = 1, 2, \dots, n
$$

由質量平衡 $c_a = \sum_{j=0}^{n} [\mathrm{H}_{n-j}\mathrm{A}^{z_j}]$，第 $j$ 階物種之莫耳分率 $\alpha_j(\mathrm{pH})$ 相對於完全質子化態的權重比為 $w_j = \left(\prod_{k=1}^{j} K_{a,k}\right) / [\mathrm{H}^+]^j$（$w_0 = 1$）。若直接以高次冪計算 $w_j$，在高元系統（如 EDTA 或 $n \ge 6$）與極端 $\mathrm{pH}$ 下極易發生浮點溢位或下溢。本程式改於對數空間執行 **Log-Sum-Exp 平移演算法**：

$$
\log_{10} w_j(\mathrm{pH}) = j \cdot \mathrm{pH} - \sum_{k=1}^{j} \mathrm{p}K_{a,k}, \qquad M = \max_{0 \le m \le n} \log_{10} w_m(\mathrm{pH})
$$

$$
\alpha_j(\mathrm{pH}) = \frac{10^{\,\log_{10} w_j - M}}{\sum_{m=0}^{n} 10^{\,\log_{10} w_m - M}}, \qquad \sum_{j=0}^{n} \alpha_j(\mathrm{pH}) = 1
$$

### 2.2 通用電荷平衡方程式與稀釋效應

設待測物初始濃度與體積為 $C_a, V_a$，滴定劑濃度與加入體積為 $C_t, V_t$，則滴定過程中稀釋後的分析濃度為：

$$
c_a(V_t) = \frac{C_a V_a}{V_a + V_t}, \qquad c_t(V_t) = \frac{C_t V_t}{V_a + V_t}
$$

定義分析物之平均去質子數 $\bar{j}(\mathrm{pH})$、去質子數變異數 $\mathrm{Var}(j)$ 與平均電荷 $\bar{z}(\mathrm{pH})$：

$$
\bar{j}(\mathrm{pH}) = \sum_{j=0}^{n} j\,\alpha_j(\mathrm{pH}), \qquad \bar{z}(\mathrm{pH}) = z_0 - \bar{j}(\mathrm{pH}), \qquad \mathrm{Var}(j) = \sum_{j=0}^{n} \alpha_j(\mathrm{pH})\left(j - \bar{j}\right)^2
$$

若樣品溶解時之初始物種表觀電荷為 $z_{\mathrm{init}}$（由惰性抗衡離子提供 $-z_{\mathrm{init}} c_a$ 電荷以維持電中性，例如 $\mathrm{H_3PO_4}$ 為 $z_0=0, z_{\mathrm{init}}=0$；$\mathrm{Na_2CO_3}$ 為 $z_0=0, z_{\mathrm{init}}=-2$；甘胺酸鹽酸鹽 $\mathrm{H_2Gly^+Cl^-}$ 為 $z_0=+1, z_{\mathrm{init}}=+1$），則所有酸、鹼與兩性物質之嚴謹**通用電荷平衡殘差方程式**皆可統一表示為：

$$
F(\mathrm{pH}) = [\mathrm{H}^+] - [\mathrm{OH}^-] + q_t c_t + c_a \left(\bar{z}(\mathrm{pH}) - z_{\mathrm{init}}\right) = 0
$$

**變數定義總表**：

| 符號 | 物理意義與單位 |
| :--- | :--- |
| $\mathrm{pH}$ | 氫離子負對數濃度，$[\mathrm{H}^+] = 10^{-\mathrm{pH}}$（$\mathrm{M}$） |
| $K_w(T)$ | 水的離子積常數，$[\mathrm{OH}^-] = K_w / [\mathrm{H}^+] = K_w \cdot 10^{\mathrm{pH}}$（$25^\circ\mathrm{C}$ 時為 $1.0 \times 10^{-14}$） |
| $c_a, c_t$ | 考慮體積稀釋後之待測物與滴定劑分析濃度（$\mathrm{M}$） |
| $q_t$ | 滴定劑抗衡離子電荷符號：強鹼（$\mathrm{NaOH}$）取 $+1$，強酸（$\mathrm{HCl}$）取 $-1$ |
| $z_0, z_{\mathrm{init}}$ | 完全質子化態電荷與樣品初始溶解態表觀電荷（無因次整數） |
| $\alpha_j(\mathrm{pH})$ | 第 $j$ 階去質子化態物種之莫耳分率（$0 \le \alpha_j \le 1$） |

溫度修正之 $K_w(T)$ 採用 Harned & Robinson (1940) 熱力學經驗式（$T$ 為絕對溫度 $\mathrm{K}$，$25.0^\circ\mathrm{C}$ 採標準定義值 $10^{-14}$）：

$$
\mathrm{p}K_w(T) = \frac{4470.99}{T} - 6.0875 + 0.01706\,T
$$

### 2.3 解析導數、唯一解證明與 Van Slyke 緩衝容量

對 $\alpha_j(\mathrm{pH})$ 微分可得 $\frac{d\alpha_j}{d\mathrm{pH}} = \ln(10)\,\alpha_j (j - \bar{j})$，進而推導出 $\bar{z}(\mathrm{pH})$ 與 $F(\mathrm{pH})$ 的**嚴謹解析導數**：

$$
\frac{d\bar{z}}{d\mathrm{pH}} = -\ln(10)\,\mathrm{Var}(j) \le 0
$$

$$
F'(\mathrm{pH}) = \frac{dF}{d\mathrm{pH}} = -\ln(10)\left([\mathrm{H}^+] + [\mathrm{OH}^-] + c_a\,\mathrm{Var}(j)\right) < 0
$$

此結果具兩大關鍵數學與化學意義：
1. **解的存在唯一性保證**：由於 $[\mathrm{H}^+] > 0, [\mathrm{OH}^-] > 0, c_a\mathrm{Var}(j) \ge 0$，故 $F'(\mathrm{pH}) < 0$ 在全實數軸恆成立；搭配 $\lim_{\mathrm{pH}\to-\infty} F = +\infty$ 與 $\lim_{\mathrm{pH}\to+\infty} F = -\infty$，證明 $F(\mathrm{pH}) = 0$ 必存在**唯一實根**。
2. **嚴謹 Van Slyke 緩衝容量 $\beta(\mathrm{pH})$**：定義為改變單位 $\mathrm{pH}$ 所需加入強鹼之當量濃度 $\beta = \frac{dc_t}{d\mathrm{pH}}$，由隱函數微分定理直接得：

$$
\beta(\mathrm{pH}) = -F'(\mathrm{pH}) = \ln(10)\left([\mathrm{H}^+] + [\mathrm{OH}^-] + c_a\,\mathrm{Var}(j)\right) \quad (\mathrm{M \cdot pH^{-1}})
$$

### 2.4 $\mathrm{pH}$ 空間安全守護混合解根演算法（Hybrid Newton-Bisection）

若直接於線性 $[\mathrm{H}^+]$ 空間使用牛頓法，因 $[\mathrm{H}^+]$ 橫跨 $10^0$ 至 $10^{-14}$ 共 14 個數量級，切線更新極易跨入 $[\mathrm{H}^+] \le 0$ 的非物理區域而發散。本系統將未知數轉為 $x = \mathrm{pH}$，維護異號包夾區間 $[x_{\mathrm{low}}, x_{\mathrm{high}}]$（滿足 $F(x_{\mathrm{low}}) > 0 > F(x_{\mathrm{high}})$），每步優先計算牛頓候選點：

$$
x_{\mathrm{newton}} = x_k - \frac{F(x_k)}{F'(x_k)}
$$

若 $x_{\mathrm{newton}} \in (x_{\mathrm{low}}, x_{\mathrm{high}})$ 則採納以獲得**二次收斂速度**；若越界則自動退回二分中點 $\frac{1}{2}(x_{\mathrm{low}}+x_{\mathrm{high}})$，確保 **100% 全域收斂**。此外，收斂條件採步長估計量 $|F(x_k)/F'(x_k)| < 10^{-12}$ 而非僅檢驗 $|F(x_k)|$，避免在當量點（$|F'(x)| = \beta$ 極小處）過早停止造成 $\mathrm{pH}$ 精度損失。

### 2.5 非等距二階中央差分微分與當量點定位

針對任意體積網格點 $(V_{i-1}, V_i, V_{i+1})$，設 $h_1 = V_i - V_{i-1}$、$h_2 = V_{i+1} - V_i$，以三點 Lagrange 差商實現二階精度數值一階與二階微分：

$$
\left.\frac{d\mathrm{pH}}{dV}\right|_i = -\frac{h_2}{h_1(h_1+h_2)}\mathrm{pH}_{i-1} + \frac{h_2 - h_1}{h_1 h_2}\mathrm{pH}_i + \frac{h_1}{h_2(h_1+h_2)}\mathrm{pH}_{i+1}
$$

$$
\left.\frac{d^2\mathrm{pH}}{dV^2}\right|_i = 2\left[\frac{\mathrm{pH}_{i-1}}{h_1(h_1+h_2)} - \frac{\mathrm{pH}_i}{h_1 h_2} + \frac{\mathrm{pH}_{i+1}}{h_2(h_1+h_2)}\right]
$$

系統先偵測一階導數顯著峰值，再於峰鄰域以二階導數過零點（$d^2\mathrm{pH}/dV^2 = 0$）線性內插，精準反求各階當量體積 $V_{\mathrm{eq},k}$。

### 2.6 實驗數據非線性最小平方擬合與不確定度估計

給定實驗量測點 $\{(V_i, \mathrm{pH}_i^{\mathrm{exp}})\}_{i=1}^{N}$，目標為最小化殘差平方和：

$$
\min_{\boldsymbol{\theta}} \sum_{i=1}^{N} \left[\mathrm{pH}_{\mathrm{model}}(V_i; \boldsymbol{\theta}) - \mathrm{pH}_i^{\mathrm{exp}}\right]^2
$$

為保證最佳化過程恆滿足 $\mathrm{p}K_{a1} < \mathrm{p}K_{a2} < \dots < \mathrm{p}K_{an}$，採用**單調重參數化** $\boldsymbol{\theta} = [C_a, \mathrm{p}K_{a1}, \Delta_2, \dots, \Delta_n]^T$（其中 $\mathrm{p}K_{a,k} = \mathrm{p}K_{a,k-1} + \Delta_k,\ \Delta_k \ge 0.05$），並結合自動多起點初始猜測與 Trust-Region Reflective (`trf`) 求解。收斂後由 Jacobian 矩陣 $\mathbf{J}$ 與轉換矩陣 $\mathbf{A}$ 估計物理參數共變異數與 95% 信賴區間：

$$
\mathrm{Cov}(\hat{\boldsymbol{\theta}}) \approx s^2 (\mathbf{J}^T \mathbf{J})^{+}, \qquad s^2 = \frac{\sum r_i^2}{N - p}, \qquad \mathrm{CI}_{95\%} = 1.96\sqrt{\mathrm{diag}\!\left(\mathbf{A}\,\mathrm{Cov}(\hat{\boldsymbol{\theta}})\,\mathbf{A}^T\right)}
$$

---

## 3. 安裝與使用方式

### 執行環境與必要套件
* **Python 版本**：Python 3.9 以上（本專案於 Python 3.10 實測通過）
* **必要套件**：`numpy>=1.24.0`、`scipy>=1.10.0`、`matplotlib>=3.6.0`、`pandas>=2.0.0`、`streamlit>=1.30.0`

### 安裝步驟
```bash
# 1. 下載或解壓縮專案並進入專案目錄
git clone https://github.com/raor9193ntu-debug/polyprotic-titration-simulator.gitcd polyprotic-titration-simulator
cd polyprotic-titration-simulator

# 2. 建議建立並啟動虛擬環境（選用）
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. 安裝必要套件
pip install -r requirements.txt
```

### 操作方式

#### 方式一：啟動 Streamlit 互動式網頁介面（推薦）
```bash
streamlit run app.py
# 若 Windows PowerShell 顯示找不到 streamlit 指令，請改用以下指令：
python -m streamlit run app.py
```
開啟瀏覽器後，可於左側欄選擇 10 種內建化學體系或自訂 $n$ 元酸鹼、調整 $C_a, V_a, C_t$、溶液溫度 $T$（自動修正 $K_w$），並切換五大功能分頁即時檢視圖表、上傳 CSV 進行反推擬合或下載高解析度 PNG／CSV。

#### 方式二：命令列完整示範與批次產圖
```bash
python main.py
```
執行後將自動於 `data/` 生成三組含電極量測雜訊之示範實驗 CSV，於終端機印出完整數值分析與演算法效能基準表，並於 `assets/` 匯出 6 張高解析度展示圖表。

#### 方式三：執行自動化單元測試與驗證套件
```bash
python -m unittest discover -s tests -v
```
將執行 12 項嚴謹驗證測試（包含 `scipy.optimize.brentq` 交叉驗證至小數點後 10 位、高元數防溢位測試、經典分析化學基準值檢驗與全自動擬合測試）。

---

## 4. 執行成果展示

### 4.1 三質子酸滴定曲線與當量點自動定位（$0.10\ \mathrm{M}\ \mathrm{H_3PO_4},\ 25\ \mathrm{mL} + 0.10\ \mathrm{M}\ \mathrm{NaOH}$）

程式精準偵測到第一當量點 $V_{\mathrm{eq},1} = 24.997\ \mathrm{mL}$ ($\mathrm{pH} = 4.695$, 最大斜率 $2.558\ \mathrm{mL}^{-1}$) 與第二當量點 $V_{\mathrm{eq},2} = 50.001\ \mathrm{mL}$ ($\mathrm{pH} = 9.671$, 最大斜率 $2.408\ \mathrm{mL}^{-1}$)，與理論值 $25.00, 50.00\ \mathrm{mL}$ 誤差低於 $0.003\ \mathrm{mL}$；同時清楚呈現第三當量點（$75\ \mathrm{mL}$）因 $\mathrm{p}K_{a3} = 12.375$ 過接近 $\mathrm{p}K_w$ 而受水的拉平效應掩蓋。

![磷酸滴定曲線與一階二階微分圖](assets/01_titration_derivatives_H3PO4.png)

### 4.2 物種分布圖（$\alpha$-fraction & Sillén 對數濃度圖）與緩衝容量 $\beta$

物種分率圖中各相鄰物種精確交會於 $\mathrm{pH} = \mathrm{p}K_{a1}, \mathrm{p}K_{a2}, \mathrm{p}K_{a3}$ 處（$\alpha_{k-1} = \alpha_k = 0.5$），對數濃度圖同步繪出 $[\mathrm{H}^+]$ 與 $[\mathrm{OH}^-]$ 基準線；緩衝容量圖（右）顯示 $\beta(V)$ 在第一、二當量點處降至局部極小值，對應滴定曲線斜率最大處。

![磷酸物種分布與對數濃度圖](assets/02_species_distribution_H3PO4.png)

![磷酸緩衝容量曲線圖](assets/03_buffer_capacity_H3PO4.png)

### 4.3 嚴謹數值解 vs. 傳統課本分段近似法誤差分析

下表與圖表量化展示了課本分段近似法在「相鄰 $\mathrm{p}K_a$ 過近（檸檬酸）」與「稀薄溶液（$10^{-4}\ \mathrm{M}$ 醋酸）」下的顯著失真：

| 測試體系 | 最大絕對誤差 $\max|\Delta\mathrm{pH}|$ | 平均絕對誤差 (MAE) | 誤差 $> 0.1\ \mathrm{pH}$ 之比例 | 失效主因 |
| :--- | :---: | :---: | :---: | :--- |
| **檸檬酸** ($0.05\ \mathrm{M}$) | **$1.198\ \mathrm{pH}$**（於 $25.13\ \mathrm{mL}$） | $0.117\ \mathrm{pH}$ | **29.8%** | $\Delta\mathrm{p}K_a \approx 1.6$，三緩衝區高度重疊 |
| **稀醋酸** ($10^{-4}\ \mathrm{M}$) | **$1.611\ \mathrm{pH}$**（於 $0.32\ \mathrm{mL}$） | $0.225\ \mathrm{pH}$ | **61.6%** | 忽略解離消耗與水自身解離 $K_w$ |

![檸檬酸嚴謹解與課本近似法比較](assets/04_approx_comparison_citric.png)

### 4.4 實驗數據匯入與非線性最小平方反推未知濃度與 $\mathrm{p}K_a$

以含電極隨機雜訊（$\sigma = 0.025\ \mathrm{pH}$）的 50 筆檸檬酸實驗數據（`data/sample_citric_acid.csv`）進行**無初始猜測全自動反推**，即便檸檬酸前兩階當量點肉眼無法辨識，系統仍精確還原所有真實參數：

| 參數 | 真實設定值 | 非線性擬合估計值 ($\pm 95\%$ CI) | 絕對偏差 |
| :--- | :---: | :---: | :---: |
| 樣品濃度 $C_a$ | $0.05200\ \mathrm{M}$ | **$0.05203 \pm 0.00002\ \mathrm{M}$** | $+0.00003\ \mathrm{M}$ ($0.06\%$) |
| $\mathrm{p}K_{a1}$ | $3.128$ | **$3.129 \pm 0.013$** | $+0.001$ |
| $\mathrm{p}K_{a2}$ | $4.761$ | **$4.758 \pm 0.013$** | $-0.003$ |
| $\mathrm{p}K_{a3}$ | $6.396$ | **$6.395 \pm 0.012$** | $-0.001$ |
| 擬合優度指標 | — | **$R^2 = 0.999965$，$\mathrm{RMSE} = 0.0183\ \mathrm{pH}$** | 殘差均勻分布於 $\pm 2\sigma$ 內 |

![檸檬酸實驗數據非線性擬合與殘差圖](assets/05_experimental_fit_citric.png)

### 4.5 數值解根演算法效能與收斂性基準測試

於 $0.10\ \mathrm{M}\ \mathrm{H_3PO_4}$ 整條滴定曲線（$V \in [0, 85]\ \mathrm{mL}$，共 200 點，收斂精度 $\mathrm{tol} = 10^{-12}\ \mathrm{pH}$）實測各演算法表現：

| 演算法 | 收斂成功率 | 平均迭代次數 | 最大迭代次數 | 最大電荷殘差 $\|F\|$ (M) | 200 點耗時 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid Newton-Bisection ($\mathrm{pH}$, 熱啟動)** | **100.0%** | **4.95** | 29 | **$8.33 \times 10^{-17}$** | **202.58** |
| Hybrid ($\mathrm{pH}$, 冷啟動 $\mathrm{pH}_0=7$) | 100.0% | 10.23 | 33 | $8.33 \times 10^{-17}$ | 345.91 |
| Damped Newton ($\mathrm{pH}$, 步長限幅) | 100.0% | 8.56 | 12 | $9.71 \times 10^{-17}$ | 323.72 |
| Bisection ($\mathrm{pH}$, 純二分法) | 100.0% | 45.00 | 45 | $4.38 \times 10^{-14}$ | 702.70 |
| Naive Newton ($[\mathrm{H}^+]$ 線性空間) | **48.0%** | 4.58 | 12 | $3.47 \times 10^{-17}$ | 153.92 |

實測證明：直接於 $[\mathrm{H}^+]$ 線性空間執行牛頓法有一半以上（52%）的體積點因步進越界至負濃度而發散；而本專題實作的 **$\mathrm{pH}$ 空間混合法**在維持 **100% 收斂率**與機器精度等級殘差（$\sim 10^{-17}\ \mathrm{M}$）的同時，平均僅需 **4.95 次迭代**，較純二分法（45 次）減少近 90% 迭代次數。

![解根演算法迭代次數與單點收斂歷史對照圖](assets/06_solver_benchmark.png)

---

## 5. 程式架構說明（與理論原理對應）

### 專案目錄結構
```text
polyprotic-titration-simulator/
├── app.py                   # Streamlit 五分頁互動式網頁介面
├── main.py                  # 命令列示範、實驗 CSV 生成與 6 張高解析度圖表輸出腳本
├── requirements.txt         # Python 套件相依清單
├── README.md                # 專題說明文件（本檔）
├── DEVELOPMENT.md           # 開發歷程、遭遇問題與原創貢獻紀錄
├── AI_USAGE.md              # AI 協作對話與驗證紀錄
├── src/                     # 核心科學計算套件
│   ├── __init__.py          # 套件公開 API 匯出
│   ├── database.py          # 酸鹼／胺基酸化學資料庫與自訂 n 元系統工廠
│   ├── equilibrium.py       # 平衡方程式、Log-Sum-Exp 物種分率、解析導數與緩衝容量
│   ├── solver.py            # 自主實作解根器（混合法、二分法、阻尼牛頓法、[H+] 對照組）
│   ├── titration.py         # 完整滴定曲線模擬引擎與課本分段近似公式誤差對照
│   ├── analysis.py          # 二階非等距差分、當量點定位與非線性最小平方擬合反推
│   └── visualizer.py        # 6 種 Matplotlib 科學視覺化繪圖函式
├── data/                    # 示範實驗數據 CSV（磷酸、檸檬酸、醋酸）
├── assets/                  # 實測輸出圖表 PNG
└── tests/
    └── test_all.py          # 12 項自動化單元測試與 SciPy brentq 交叉驗證套件
```

### 模組、核心函式與理論原理對應表

| 程式模組 | 核心類別／函式 | 對應之理論原理與實作細節 |
| :--- | :--- | :--- |
| `src/database.py` | `AcidBaseSystem`, `SYSTEM_DATABASE`, `create_custom_system()` | 透過 $(z_0, z_{\mathrm{init}}, \{\mathrm{p}K_{a,k}\})$ 統一參數化模型，將一元／多元酸、多元鹼（$\mathrm{Na_2CO_3}$）與兩性胺基酸（甘胺酸）歸一至同一數學架構。 |
| `src/equilibrium.py` | `alpha_fractions()`, `mean_charge_and_variance()`, `charge_balance_residual()`, `charge_balance_derivative()`, `buffer_capacity_analytical()`, `water_kw()` | 實作 **2.1–2.3 節**之 Log-Sum-Exp 分率 $\alpha_j(\mathrm{pH})$、通用電荷平衡 $F(\mathrm{pH})$、嚴謹解析導數 $F'(\mathrm{pH}) = -\ln(10)([\mathrm{H}^+]+[\mathrm{OH}^-]+c_a\mathrm{Var}(j))$、Van Slyke 緩衝容量 $\beta = -F'$ 及 Harned-Robinson $K_w(T)$。 |
| `src/solver.py` | `solve_hybrid_ph()`, `solve_bisection()`, `solve_newton_ph()`, `solve_newton_h_space()`, `benchmark_solvers()` | 實作 **2.4 節**之 $\mathrm{pH}$ 空間安全守護混合法（牛頓法 + 二分法備援，搭配步長收斂條件 $|F/F'|<\mathrm{tol}$），以及 $[\mathrm{H}^+]$ 線性空間牛頓法對照組與效能基準測試。 |
| `src/titration.py` | `simulate_titration()`, `textbook_approx_titration()` | 實作 **2.2 節**之稀釋效應 $c_a(V_t), c_t(V_t)$ 與熱啟動連續求解整條滴定曲線；並建立普通化學分段近似公式以量化計算絕對誤差與 MAE。 |
| `src/analysis.py` | `numerical_derivatives()`, `detect_equivalence_points()`, `fit_experimental_data()` | 實作 **2.5–2.6 節**之三點非等距二階中央差分、$d^2\mathrm{pH}/dV^2=0$ 線性內插定位當量點，以及單調重參數化 + 多起點 Trust-Region Reflective 擬合與 Jacobian 95% 信賴區間推估。 |
| `src/visualizer.py` | `plot_titration_and_derivatives()`, `plot_species_distribution()`, `plot_buffer_capacity()`, `plot_approximation_comparison()`, `plot_experimental_fit()`, `plot_solver_benchmark()` | 將數值計算結果轉化為出版級多面板圖表（滴定與微分三合一、$\alpha$ 與 Sillén 對數濃度圖、緩衝容量雙圖、近似誤差陰影圖、實驗殘差圖與收斂對數曲線）。 |
| `app.py` / `main.py` | `main()` / `run_all_demos()` | 分別提供 Streamlit 互動網頁介面與命令列批次驗證入口，串接上述全部核心模組。 |
| `tests/test_all.py` | `TestEquilibriumPhysics`, `TestSolversAndCrossValidation`, `TestAnalysisAndFitting` | 執行 12 項自動化驗證：包含分率守恆、8 元酸防溢位、有限差分導數驗證、跨 10 系統與 `scipy.optimize.brentq` 精度至 $10^{-10}$ 交叉比對及實驗數據反推回歸測試。 |

---

## 6. 參考資料來源

1. **分析化學與酸鹼平衡理論**：
   * D. C. Harris, *Quantitative Chemical Analysis*, 9th ed., W. H. Freeman, 2015.（各標準酸鹼 $25^\circ\mathrm{C}$ 之 $\mathrm{p}K_a$ 參考值、電荷平衡、$\alpha$ 分率與緩衝容量推導）
   * D. A. Skoog, D. M. West, F. J. Holler, and S. R. Crouch, *Fundamentals of Analytical Chemistry*, 9th ed., Brooks/Cole, 2014.（多元酸鹼滴定曲線與當量點微分分析）
   * R. de Levie, *Aqueous Acid-Base Equilibria and Titrations*, Oxford University Press, 1999.（$\mathrm{pH}$ 空間嚴謹電荷平衡與緩衝容量理論）
2. **熱力學常數經驗公式**：
   * H. S. Harned and R. A. Robinson, "A note on the temperature variation of the ionization constants of weak electrolytes," *Transactions of the Faraday Society*, vol. 36, pp. 973–978, 1940.（$K_w(T)$ 溫度修正公式）
3. **數值方法與最佳化理論**：
   * R. L. Burden and J. D. Faires, *Numerical Analysis*, 9th ed., Brooks/Cole, 2011.（混合解根法、數值微分與截斷誤差分析）
   * W. H. Press et al., *Numerical Recipes: The Art of Scientific Computing*, 3rd ed., Cambridge University Press, 2007.（Safeguarded Newton-Raphson / `rtsafe` 演算法設計概念）
4. **Python 科學計算套件官方文件**：
   * NumPy Documentation: https://numpy.org/doc/
   * SciPy Optimization (`scipy.optimize.least_squares`, `brentq`) & Signal (`find_peaks`): https://docs.scipy.org/doc/scipy/
   * Matplotlib Documentation: https://matplotlib.org/stable/
   * Streamlit Documentation: https://docs.streamlit.io/
