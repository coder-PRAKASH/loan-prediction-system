import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("loan_data.csv")

# Convert text data into numbers
le_income = LabelEncoder()
le_credit = LabelEncoder()
le_status = LabelEncoder()

df['Income'] = le_income.fit_transform(df['Income'])
df['CreditScore'] = le_credit.fit_transform(df['CreditScore'])
df['LoanStatus'] = le_status.fit_transform(df['LoanStatus'])

# Features
X = df[['Income', 'CreditScore']]

# Output
y = df['LoanStatus']

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X, y)

# Test data
test = pd.DataFrame([[0,1]], columns=['Income','CreditScore'])

# Prediction
prediction = model.predict(test)

# Convert result back to text
result = le_status.inverse_transform(prediction)

print("Loan Prediction:", result[0])