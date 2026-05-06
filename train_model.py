import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("Quikr_car.csv")

# Select useful features
df = df[['Price',
         'Kms_driven','Owner','Year']]

# Rename columns (simpler names)
df.columns = ['Price', 'Kms_driven','Owner','Year']
df['Year'] = df['Year'].astype(int)
df['Owner'] = df['Owner'].str.extract(r'(\d+)', expand=False).fillna(1).astype(int)

# Removing unwanted characters and converting into float datatype from string
df = df[df['Price'] != 'Ask For Price']
df['Price'] = df['Price'].str.replace('₹', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['Kms_driven'] = df['Kms_driven'].str.replace(',', '', regex=False).str.replace(' kms', '', regex=False).astype(float)

# Split features and target
X = df.drop('Price', axis=1)
y = df['Price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully!")