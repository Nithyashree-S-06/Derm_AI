import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# -----------------------------
# LOAD CSV
# -----------------------------

CSV_PATH = "../CSV_DS/dermatology_database_1.csv"

df = pd.read_csv(CSV_PATH)

print("Dataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())


# -----------------------------
# CHECK MISSING VALUES
# -----------------------------

print("\nMissing values:")
print(df.isnull().sum())


# -----------------------------
# REMOVE DUPLICATE ROWS
# -----------------------------

df = df.drop_duplicates()

print("\nShape after removing duplicates:")
print(df.shape)


# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------

numeric_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = df.select_dtypes(
    include=["object"]
).columns


# Numerical → median
for column in numeric_columns:

    df[column] = df[column].fillna(
        df[column].median()
    )


# Categorical → mode
for column in categorical_columns:

    df[column] = df[column].fillna(
        df[column].mode()[0]
    )


# -----------------------------
# TARGET COLUMN
# -----------------------------

TARGET_COLUMN = "class"

y = df[TARGET_COLUMN]

X = df.drop(
    TARGET_COLUMN,
    axis=1
)


# -----------------------------
# ENCODE CATEGORICAL FEATURES
# -----------------------------

label_encoders = {}

categorical_features = X.select_dtypes(
    include=["object"]
).columns


for column in categorical_features:

    encoder = LabelEncoder()

    X[column] = encoder.fit_transform(
        X[column].astype(str)
    )

    label_encoders[column] = encoder


# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -----------------------------
# FEATURE SCALING
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# -----------------------------
# DISPLAY RESULTS
# -----------------------------

print("\nCSV preprocessing completed!")

print("Training features:",
      X_train_scaled.shape)

print("Testing features:",
      X_test_scaled.shape)

print("Training labels:",
      y_train.shape)

print("Testing labels:",
      y_test.shape)