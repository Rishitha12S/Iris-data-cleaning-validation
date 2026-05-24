import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------------
# 1. Create Output Folder
# -----------------------------------

output_folder = "output"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# -----------------------------------
# 2. Load Dataset
# -----------------------------------

df = pd.read_csv("iris.csv")

print("=================================")
print("IRIS DATASET")
print("=================================")

# -----------------------------------
# 3. Display Dataset Information
# -----------------------------------

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

# -----------------------------------
# 4. Check Missing Values
# -----------------------------------

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# -----------------------------------
# 5. Handle Missing Values
# -----------------------------------

# Fill numeric missing values with mean
numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].mean())

# -----------------------------------
# 6. Remove Duplicate Rows
# -----------------------------------

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

# -----------------------------------
# 7. Standardize Text Data
# -----------------------------------

# Convert species names to lowercase
df['species'] = df['species'].str.lower().str.strip()

# -----------------------------------
# 8. Validate Data Types
# -----------------------------------

print("\nData Types:")
print(df.dtypes)

# -----------------------------------
# 9. Structural Validation
# -----------------------------------

# Remove invalid values
df = df[df['sepal_length'] > 0]
df = df[df['sepal_width'] > 0]
df = df[df['petal_length'] > 0]
df = df[df['petal_width'] > 0]

# -----------------------------------
# 10. Detect and Remove Outliers
# -----------------------------------

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    df = df[
        (df[column] >= Q1 - 1.5 * IQR) &
        (df[column] <= Q3 + 1.5 * IQR)
    ]

# -----------------------------------
# 11. Final Missing Value Check
# -----------------------------------

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -----------------------------------
# 12. Save Cleaned Dataset
# -----------------------------------

cleaned_file = os.path.join(output_folder, "cleaned_iris.csv")

df.to_csv(cleaned_file, index=False)

print("\nCleaned dataset saved successfully!")

# -----------------------------------
# 13. Data Visualization
# -----------------------------------

# Graph 1: Species Distribution
plt.figure(figsize=(6, 4))

df['species'].value_counts().plot(kind='bar')

plt.title("Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")

species_graph = os.path.join(output_folder, "species_distribution.png")

plt.savefig(species_graph)

plt.close()

# -----------------------------------

# Graph 2: Sepal Length Distribution
plt.figure(figsize=(6, 4))

plt.hist(df['sepal_length'], bins=20)

plt.title("Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")

sepal_graph = os.path.join(output_folder, "sepal_length_distribution.png")

plt.savefig(sepal_graph)

plt.close()

# -----------------------------------

# Graph 3: Petal Length Distribution
plt.figure(figsize=(6, 4))

plt.hist(df['petal_length'], bins=20)

plt.title("Petal Length Distribution")
plt.xlabel("Petal Length")
plt.ylabel("Frequency")

petal_graph = os.path.join(output_folder, "petal_length_distribution.png")

plt.savefig(petal_graph)

plt.close()

# -----------------------------------
# 14. Final Output
# -----------------------------------

print("\n=================================")
print("DATA CLEANING COMPLETED SUCCESSFULLY")
print("=================================")

print("\nFiles saved in 'output' folder:")
print("1. cleaned_iris.csv")
print("2. species_distribution.png")
print("3. sepal_length_distribution.png")
print("4. petal_length_distribution.png")

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows of Cleaned Dataset:")
print(df.head())