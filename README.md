#  Multi-Output Time-Series Forecasting using LSTM (PyTorch)
### SBIN Stock — NIFTY-50 Dataset

---

##  Overview

This project implements a **multi-output time-series forecasting model** using a **Long Short-Term Memory (LSTM)** neural network built with **PyTorch**. The model is trained on historical stock market data for **State Bank of India (SBIN)** sourced from the NIFTY-50 dataset, and forecasts **5 future trading days across all 11 stock features** given the last 10 days as input.

---

##  Dataset

- **Source:** [NIFTY-50 Stock Market Data (2000–2021) — Kaggle](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data/data)
- **File used:** `SBIN.csv`
- **Date Range:** January 1, 2000 to April 30, 2021
- **Exchange:** NSE (National Stock Exchange of India)

###  Features Used (11 total)

| # | Feature              |
|---|----------------------|
| 1 | Prev Close           |
| 2 | Open                 |
| 3 | High                 |
| 4 | Low                  |
| 5 | Last                 |
| 6 | Close                |
| 7 | VWAP                 |
| 8 | Volume               |
| 9 | Turnover             |
|10 | Trades               |
|11 | Deliverable Volume   |

---

##  ML Pipeline

The full pipeline follows standard machine learning best practices:

### 1. Data Cleaning
- Duplicate rows are detected and removed
- Date column parsed and sorted chronologically
- Missing/NaN values handled via **linear interpolation**, followed by forward-fill and back-fill

### 2. Train / Validation / Test Split
- **80%** of data → Training + Validation
  - 80% of that → Training
  - 20% of that → Validation
- **20%** of data → Test set

### 3. Normalization
- Column-wise **L2 normalization** (`sklearn.preprocessing.normalize`) applied independently to train, validation, and test sets to prevent data leakage

### 4. Sequence Generation
- **Input:** last `10` trading days × 11 features
- **Output:** next `5` trading days × 11 features
- **Stride:** 2 (overlap of 8 days)
- Sequences built using a sliding window approach

---

##  Model Architecture

```
LSTM(
  (lstm): LSTM(input_size=11, hidden_size=32, batch_first=True)
  (fc):   Linear(in_features=32, out_features=55)
)
```

- **Input shape:** `(batch, 10, 11)`
- **Output shape:** `(batch, 5, 11)` — 5 days × 11 features
- **Optimizer:** Adam (`lr=0.001`)
- **Primary Loss:** MSELoss (used for training and early stopping)
- **Additional Losses tracked:** RMSELoss (custom), MAELoss (L1)
- **LR Scheduler:** `ReduceLROnPlateau` (patience=10)
- **Early Stopping:** Patience of 20 epochs on validation MSE loss
- **Max Epochs:** 300
- **Batch Size:** 32

---

##  Loss Curves

Training and validation loss curves are plotted for all three metrics side-by-side:

- **MSE** (Mean Squared Error) — primary training criterion
- **RMSE** (Root Mean Squared Error) — derived from MSE for training, evaluated directly for validation
- **MAE** (Mean Absolute Error) — evaluated separately each epoch

---

##  Evaluation & Visualizations

After training, the model is evaluated on the test set using all three losses:

| Metric | Description                  |
|--------|------------------------------|
| MSE    | Mean Squared Error           |
| RMSE   | Root Mean Squared Error      |
| MAE    | Mean Absolute Error          |

Per-feature MSE, RMSE, and MAE breakdown is also reported for all 11 features.

### Plots Generated
1. **Turnover & High vs Low** over time (EDA)
2. **Loss curves** — Train vs Validation for MSE, RMSE, MAE (3 subplots)
3. **Predicted vs True** for `Prev Close` feature under each loss (MSE / RMSE / MAE)
4. **All 11 features × 5 days** — single sample prediction vs true (scatter)
5. **Date-wise Close price** — predicted vs true on actual calendar dates
6. **Date-wise grid ** — all 11 features predicted vs true over test dates

---

##  How to Run

### Prerequisites

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

### Steps

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Download the dataset**  
   Download `SBIN.csv` from [Kaggle](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data/data) and place it in the project root directory.

3. **Open the notebook**
   ```bash
   jupyter notebook SBIN_RNN.ipynb
   ```

4. **Run all cells** top to bottom. The notebook will:
   - Load and clean the data
   - Train the LSTM model (with early stopping)
   - Plot all visualizations
   - Print final metrics

---

##  Repository Structure

```
├── SBIN_RNN.ipynb       # Main Jupyter Notebook
├── SBIN.csv             # Dataset file (download from Kaggle)
└── README.md            # This file

```

##  Author Details

| Field        | Details                        |
|--------------|-------------------------------|
| **Name**     | Muhammad Fuzail               |
| **Roll No.** | 25MCA039                      |
| **Course**   | MCA 2nd Semester              |
| **Institute**| Jamia Millia Islamia          |
| **Assignment**| CA 24: Assignment            |


