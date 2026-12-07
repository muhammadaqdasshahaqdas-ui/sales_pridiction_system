# 📈 SALES PREDICT — Sales Prediction System

**Smarter Insights. Better Decisions.**

A professional sales prediction web app built with Python and Streamlit. It
stores your sales, forecasts the future with Linear Regression
(Scikit-learn), and can back everything up to Google Firebase (Firestore).

![Stack](https://img.shields.io/badge/Python-3.10%2B-blue)
![UI](https://img.shields.io/badge/UI-Streamlit-red)
![ML](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Cloud](https://img.shields.io/badge/Cloud-Firebase-yellow)

---

## ✨ Features

| Page | What you can do |
|---|---|
| **Dashboard** | Total Revenue, Total Units Sold, Average Order Value, Predicted Sales for Next Month, Actual vs Predicted chart, Top Selling Products, Recent Sales, Firebase status — all calculated live from the database |
| **Sales Records** | Add, search (by product name), filter by date, edit and delete records; import CSV files with validation |
| **Products** | Add products; see units sold, revenue, average price and last sale per product; revenue-share chart |
| **Predictions** | Pick a product and period (daily / weekly / monthly), train a Linear Regression model, see the forecast with estimated revenue, MSE / RMSE / MAE / R², a trust verdict, and the actual-vs-predicted chart; save predictions to history |
| **Reports** | Filterable performance report (monthly + product-wise), download as CSV |
| **Cloud Backup** | Back up / restore everything to Firebase Firestore, including prediction history; live cloud counts and sync status |

**Machine learning:** every forecast comes from a real trained
`LinearRegression` model — train/test split in time order, MSE/RMSE/MAE/R²
evaluation, refit on all data, forecast clipped at zero. No fake numbers.

**Database:** SQLite (`data/sales.db`, created automatically). Products,
sales records and prediction history survive restarts. Firebase is an
optional cloud backup, not a requirement.

---

## 🚀 Installation

### 1. Requirements

- **Python 3.10 or newer** — check with `python --version`
- A terminal / command prompt

### 2. Install dependencies

```bash
# (optional but recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# install everything the app needs
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Open the address Streamlit prints (usually **http://localhost:8501**).

On the **first run** the app automatically loads the sample dataset
(5 products, 3,345 sales records, Jan 2025 – Oct 2026) so the dashboard,
charts and predictions work immediately. Replace it with your own data on
the **Sales Records** page (CSV import) or delete records there.

---

## 📁 Project structure

```
sales_prediction_system/
├── app.py                    # entry point: theme, sidebar navigation, page dispatch
├── config.py                 # paths & settings (database location, Firebase key)
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── sample_sales.csv      # sample data for testing
├── firebase_config/
│   └── serviceAccountKey.json   # <-- YOU add this (see Firebase setup). Never commit it.
├── modules/
│   ├── database.py           # SQLite: products, sales, predictions
│   ├── data_utils.py         # CSV validation & cleaning
│   ├── prediction.py         # Linear Regression forecasting + scores
│   ├── charts.py             # interactive Plotly charts
│   ├── firebase_config.py    # Firestore backup / restore
│   ├── sample_data.py        # demo dataset generator
│   └── ui.py                 # colours, CSS, shared widgets
└── views/
    ├── dashboard.py
    ├── sales_records.py
    ├── products.py
    ├── predictions.py
    ├── reports.py
    └── cloud_backup.py
```

> **Why is there no top-level `pages/` folder?** Streamlit automatically
> turns any `pages/` folder into extra navigation entries. The pages here
> live in `views/` instead, so the custom navy sidebar stays the only
> navigation — exactly as designed.

---

## 📊 Sample data

`data/sample_sales.csv` — 5 products (Basmati Rice, Cooking Oil, Notebook,
Bottled Water, Laundry Detergent), daily sales from 2025-01-01 to
2026-10-31. Regenerate it any time with:

```bash
python -m modules.sample_data
```

CSV format for your own data:

```csv
date,product_id,product_name,category,quantity,amount
2025-01-01,P001,Basmati Rice 5kg,Grocery,18,225.00
```

Required columns: `date`, `product_id`, `product_name`, `quantity`,
`amount` (optional: `category`). Dates as `YYYY-MM-DD`. Quantity must be a
whole number above 0, amount 0 or more. Bad rows are dropped and reported
— never silently kept.

---

## ☁️ Firebase setup (optional — 4 steps)

Firebase is only the cloud backup. The app works fully without it.

1. Go to [console.firebase.google.com](https://console.firebase.google.com)
   → **Add project** (any name) → create it.
2. **Build → Firestore Database → Create database** → choose **Native mode**
   → pick a location → create.
3. **Project settings (⚙️) → Service accounts → Generate new private key**
   → a JSON file downloads.
4. Save that file as **`firebase_config/serviceAccountKey.json`** in this
   project (or set the `FIREBASE_CREDENTIALS` environment variable to its
   path), then restart the app:
   ```bash
   pip install firebase-admin
   streamlit run app.py
   ```

The **Cloud Backup** page will then show "✅ Connected". **Back up** uploads
products, sales and predictions (existing documents with the same ID are
overwritten). **Restore** downloads them and merges them into the local
database.

⚠️ **Security:** the service-account key is a master key for your Firebase
project. It is excluded in `.gitignore` — never commit it, email it, or
paste it into a chat.

---

## 🧠 How the prediction works

1. A product's daily sales are summed into one value per period
   (day / week starting Monday / calendar month). Incomplete first/last
   periods are dropped and reported.
2. History is split in time order: oldest 80% trains, newest 20% tests
   (adjustable 10–40%).
3. Features: time index `0, 1, 2, …` (+ 6 weekday flags for daily data,
   Monday as baseline). Model: `sales = a + b × time`.
4. Scores on the test part: **MSE, RMSE, MAE, R²**.
   R² = 1 is perfect, 0 means "no better than the average", negative means
   "worse than the average".
5. The model is refitted on **all** data and the line is extended
   `horizon` periods ahead. Forecasts are clipped at 0.
6. Estimated revenue = predicted quantity × average unit price of the product.

Minimum history: 30 days (daily), 12 weeks (weekly), 12 months (monthly).
Maximum forecast: 90 days, 26 weeks, 12 months.

**Honest limit:** a straight line cannot learn seasons, promotions or price
changes. If your product is strongly seasonal, R² will be low and the app
says so plainly with a "Weak fit" verdict — that is the model telling you
its limit, not a bug.

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` | Activate the virtual environment first, then `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'modules'` | Run `streamlit run app.py` from inside the `sales_prediction_system` folder |
| Dashboard shows "not enough history" | Monthly forecasts need 12 months of data — load the sample dataset or import a longer CSV |
| Firebase shows "not configured" | Complete the 4 Firebase setup steps above; check the key file path |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502` |
| `R² is negative` on a forecast | The straight-line model does not fit that product's pattern — try a different period (daily/weekly/monthly) or check the data for seasonality |

---

## 📝 Notes for developers

- All database access goes through `modules/database.py` — the UI never
  writes SQL.
- All forecasting goes through `modules/prediction.py:run_forecast`.
- All charts go through `modules/charts.py` (Plotly, built from live data).
- Change the look by editing the colour tokens at the top of
  `modules/ui.py` — the whole app re-skins from there.
- Environment overrides: `SALES_DB_PATH` (database file),
  `FIREBASE_CREDENTIALS` (service-account key path).
