import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- CONFIG ----------
CSV_PATH = "used_cars_simplified.csv"
RANDOM_STATE = 42

# ---------- 0. Load ----------
df = pd.read_csv(CSV_PATH)
print("Initial shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())



# ---------- 1. Data Cleaning & Preprocessing ----------
df['price_original'] = df['price']
df['milage'] = df['milage'].astype(str).str.replace(' mi.', '', regex=False)
df['milage'] = pd.to_numeric(df['milage'], errors='coerce')

# Convert price to numeric
df['price'] = df['price'].astype(str).str.replace('[\$,]', '', regex=True)
df['price'] = pd.to_numeric(df['price'], errors='coerce')

# Numeric columns
numeric_cols = ['model_year', 'milage', 'engine_displacement_l', 'engine_cylinders']

# Convert to numeric
for c in numeric_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# Boolean-like columns
df['accident'] = df['accident'].map(lambda x: 0 if str(x).strip() != 'None reported' and str(x).strip() != '' else 1)
df['clean_title'] = df['clean_title'].map(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

# Identify numeric and categorical features
num_feats = numeric_cols.copy()  # numeric features to impute
cat_feats = df.select_dtypes(include='object').columns.tolist()

# Impute missing values
num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='constant', fill_value='Missing')
df[num_feats] = num_imputer.fit_transform(df[num_feats])
df[cat_feats] = cat_imputer.fit_transform(df[cat_feats])
print(df.head())
print(df.info())

#  2. EDA
# Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['price_original'], bins=40, kde=True)
plt.title("Price distribution")
plt.xlabel("Price (USD)")
plt.tight_layout()
plt.show()

# Price vs mileage scatter
if "milage" in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x="milage", y="price_original", data=df, alpha=0.6)
    plt.title("Price vs Mileage")
    plt.xlabel("Mileage (mi.)")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.show()

# Price vs model_year
if "model_year" in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x="model_year", y="price_original", data=df, alpha=0.6)
    plt.title("Price vs Model Year")
    plt.xlabel("Model Year")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.show()

# Boxplot brand vs price (top 10 brands by count)
if "brand" in df.columns:
    top_brands = df["brand"].value_counts().nlargest(10).index
    plt.figure(figsize=(12,6))
    sns.boxplot(x="brand", y="price_original", data=df[df["brand"].isin(top_brands)])
    plt.xticks(rotation=45)
    plt.title("Price distribution across top brands")
    plt.xlabel("Brand")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.show()

# 3. Model Building
# Features and target
if "price_original" in df.columns:
    df.drop(columns=["price_original"], inplace=True)
X = df.drop(columns=["price", "model", "int_col", "ext_col"])  # drop model and raw color details if present as unnecessary
y = df["price"].values

# Define categorical/numeric columns for pipeline
cat_columns = [c for c in X.columns if X[c].dtype == "object"]
num_columns = [c for c in X.columns if c not in cat_columns]

# Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, num_columns),
    ("cat", categorical_transformer, cat_columns)
], remainder="drop")

# Prepare X_train, X_test
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print("Train shape:", X_train_raw.shape, "Test shape:", X_test_raw.shape)

# Make pipelines for two models: Linear and Random Forest
lin_pipeline = Pipeline(steps=[
    ("pre", preprocessor),
    ("model", LinearRegression())
])

rf_pipeline = Pipeline(steps=[
    ("pre", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
])

# Train Linear Regression
print("\nTraining Linear Regression...")
lin_pipeline.fit(X_train_raw, y_train)

# Train Random Forest
print("Training Random Forest...")
rf_pipeline.fit(X_train_raw, y_train)

# ---------- 4. Evaluation ----------
def evaluate(pipeline, X_test, y_test, name="Model"):
    pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(f"\n{name} Performance:")
    print(f"MAE:  ${mae:,.2f}")
    print(f"MSE:  ${mse:,.2f}")
    print(f"RMSE: ${np.sqrt(mse):,.2f}")
    print(f"R^2:  {r2:.4f}")
    return pred

lin_preds = evaluate(lin_pipeline, X_test_raw, y_test, "Linear Regression")
rf_preds  = evaluate(rf_pipeline, X_test_raw, y_test, "Random Forest")

# ---------- Interpret Linear Regression Coefficients ----------
# Get feature names from preprocessor
pre = lin_pipeline.named_steps["pre"]
# numeric feature names after transformation:
num_feats_after = num_columns
# categorical feature names from onehot
cat_transformer = pre.named_transformers_["cat"].named_steps["onehot"]
cat_feature_names = list(cat_transformer.get_feature_names_out(cat_columns))
feature_names = num_feats_after + cat_feature_names

coef = lin_pipeline.named_steps["model"].coef_
coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coef})
coef_df = coef_df.sort_values(
    by='coefficient', key=lambda x: x.abs(), ascending=False)
print("\nTop features by absolute coefficient (Linear Regression):")
print(coef_df.head(20).to_string(index=False))

# Show a few predicted vs actual
compare = pd.DataFrame({
    "actual": y_test,
    "lin_pred": lin_preds,
    "rf_pred": rf_preds
})
print("\nSample predictions (actual vs linear vs rf):")
print(compare.head(10).to_string(index=False))
