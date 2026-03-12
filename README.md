# 🏠 House Prices — Kaggle Competition

Predicting residential home sale prices using the [Ames Housing Dataset](https://www.kaggle.com/competitions/home-data-for-ml-course).

**Best Public Leaderboard Score: 13,660.45 (MAE)**

---

## 📁 Repository Structure

```
house-pricing-kaggle/
├── house_pricing_final_submission.ipynb   # Full EDA + modelling notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Approach

### EDA & Outlier Removal
- Explored all 80 features with scatter plots against `SalePrice`
- Removed known outliers (e.g., large `GrLivArea` with low price, extreme `LotArea`)
- Grouped rare categorical values (< 10 occurrences) into an `"Other"` bucket

### Preprocessing
| Type | Strategy |
|------|----------|
| Numerical | Constant imputation (`-1` for missing/absent) |
| Ordinal | Ordinal encoding with meaningful order (Po → Ex) |
| Nominal | One-hot encoding |

- `CentralAir` binary-encoded: `Y → 1, N → 0`
- Post-sale columns dropped to prevent data leakage (`MoSold`, `YrSold`, `SaleType`, `SaleCondition`)
- Basement / garage / pool numeric features set to `-1` when amenity is absent

### Model
- **XGBoost** tuned with `GridSearchCV` (5-fold CV)
- Final params: `n_estimators=1350`, `learning_rate=0.02`, `max_depth=3`, `subsample=0.8`, `colsample_bytree=0.8`

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/house-pricing-kaggle.git
cd house-pricing-kaggle
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run on Kaggle
Upload the notebook to [Kaggle](https://www.kaggle.com) and connect the **Home Data for ML Course** dataset. The data paths are already set to `/kaggle/input/home-data-for-ml-course/`.

---

## 🔮 Future Improvements

- [ ] Log-transform `SalePrice` target (optimize RMSLE directly)
- [ ] Add engineered features: `TotalSF`, `TotalBath`, `HouseAge`, `OverallQual × GrLivArea`
- [ ] Model stacking: XGBoost + LightGBM + Ridge → meta-learner
- [ ] Hyperparameter tuning with Optuna
- [ ] Neighborhood-based median imputation for `LotFrontage`
