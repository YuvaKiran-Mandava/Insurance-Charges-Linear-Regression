# Insurance Charges Prediction (Linear Regression)

Predicts medical insurance `charges` from demographic, lifestyle, and claim-related features using a `scikit-learn` Linear Regression pipeline in Google Colab.

## Dataset
- **Rows / Columns:** 1,338 rows × 13 columns (0 duplicates)
- **Target:** `charges` (range: `$1,121.87` – `$63,770.43`, median: `$9,382.03`)
- **Features:** 10 numeric (`age`, `bmi`, `children`, `Claim_Amount`, `past_consultations`, `num_of_steps`, `Hospital_expenditure`, `NUmber_of_past_hospitalizations`, `Anual_Salary`) and 3 categorical (`sex`, `smoker`, `region`)
- **Missing values:** Imputed with column medians inside the training pipeline

## Key EDA Insights
- **Smoker gap:** Smokers (`n = 274`) average **$32,050.23** vs. **$8,434.27** for non-smokers (`n = 1,064`)
- **Outliers:** 136 of 139 IQR charge outliers are smokers
- **Top correlations with `charges`:** `Anual_Salary` (`0.95`), `num_of_steps` (`0.89`), `Hospital_expenditure` (`0.87`), `NUmber_of_past_hospitalizations` (`0.82`)

## Pipeline & Preprocessing
- 80/20 train-test split (`random_state=42`) performed **before** preprocessing to prevent data leakage
- Numeric features: `SimpleImputer(strategy='median')` → `StandardScaler()`
- Categorical features: `OneHotEncoder(drop='first', handle_unknown='ignore')`
- Model: `LinearRegression()`

## Test-Set Results
| Metric | Value |
| --- | ---: |
| **R² Score** | `0.9724` |
| **RMSE** | `$2,099.38` |
| **MAE** | `$940.09` |

*Note: Strongly correlated post-policy features (`Anual_Salary`, `Hospital_expenditure`, `num_of_steps`) create multicollinearity, causing `Hospital_expenditure` to receive a negative standardized coefficient (`-$1,067.24`).*

## Files
- `insurance_charges_linear_regression.ipynb` — Complete Colab notebook with EDA, pipeline, evaluation, and residual plots
- `linear_regression_predictions.csv` — Test-set actuals, predicted charges, and residuals

## How to Run
1. Open `insurance_charges_linear_regression.ipynb` in Google Colab.
2. Upload the dataset CSV to Colab's sidebar.
3. Run all cells (`Runtime` → `Run all`).
