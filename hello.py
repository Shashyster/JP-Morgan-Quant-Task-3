import pandas as pd
df = pd.read_csv('Task 3 and 4_Loan_Data.csv')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


print(df.head())
print(df.info())

x = df.drop(columns=['customer_id', 'default'])
y = df['default']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(x_train.shape)

print(x.head())


model=LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred_proba = model.predict_proba(x_test)
print(y_pred_proba[:5])

pd_values = y_pred_proba[:, 1]
print(pd_values[:5])

loan_amounts = x_test['loan_amt_outstanding'].values
expected_loss = pd_values * loan_amounts * .90
print(expected_loss[:5])

def expected_loss_func(credit_lines, loan_amt, total_debt, income, years_employed, fico_score):
    borrower=[[credit_lines, loan_amt, total_debt, income, years_employed, fico_score]]
    pd = model.predict_proba(borrower)[0,1]
    return pd * loan_amt * .90

print(expected_loss_func(2, 5000, 8000, 50000, 3, 600))