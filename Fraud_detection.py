#!/usr/bin/env python
# coding: utf-8

# In[29]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import warnings
warnings.filterwarnings('ignore')


# In[30]:


data = pd.read_csv(r"C:/XYZ/AIML Dataset.csv")


# In[31]:


data.shape


# In[32]:


data.head(5)


# In[33]:


data.info()


# In[34]:


data.describe()


# In[35]:


data.isnull().sum()


# In[36]:


data.duplicated().sum()


# # EDA

# In[37]:


plt.style.use('seaborn-v0_8')
sns.set_palette("Set2")


# In[38]:


# Target variable analysis
print(" Fraud Distribution ")
fraud_dist = data['isFraud'].value_counts()
fraud_percent = data['isFraud'].value_counts(normalize=True) * 100
print(fraud_dist)
print("\nPercentage:")
print(fraud_percent.round(4))
# viz
plt.figure(figsize=(8,5))
sns.countplot(data=data, x='isFraud')
plt.title('Fraud vs Non-Fraud Transactions')
plt.ylabel('Count')
plt.show()
# pie chart
plt.figure(figsize=(6,6))
plt.pie(fraud_percent, labels=['Non-Fraud (0)', 'Fraud (1)'],
        autopct='%1.3f%%', colors=['#66b3ff', '#ff9999'], explode=[0, 0.1])
plt.title('Fraud Distribution (%)')
plt.show()


# In[39]:


# Transaction type analysis
print(data['type'].value_counts())
type_fraud = data.groupby('type')['isFraud'].agg(['count', 'sum', 'mean'])
type_fraud['fraud_rate'] = type_fraud['mean'] * 100
print("\nFraud Rate by Transavtion Type:")
print(type_fraud.round(4))
# viz
plt.figure(figsize=(10,4))
sns.countplot(data=data, x= 'type', hue='isFraud')
plt.title('Transaction types - Fraud vs Non-Fraud')
plt.xticks(rotation=45)
plt.show()


# In[40]:


# Amount analysis
plt.figure(figsize=(12, 6))
plt.subplot(1,2,1)
sns.histplot(data=data, x='amount', bins=50, kde=True)
plt.title('Transaction Amount Distribution')
plt.subplot(1,2,2)
sns.histplot(data=data[data['isFraud']==1], x='amount', bins=50, kde=True, color='red')
plt.title('Fraudulent Transaction Amount Distribution')
plt.tight_layout()
plt.show()
# summary statistics for amount
print("Amount Statistics:")
print(data['amount'].describe())
print("\nFraud Amount Statistics:")
print(data[data['isFraud'] ==1]['amount'].describe())


# In[41]:


# Balance Feature analysis
balance_cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
plt.figure(figsize=(15, 10))
for i, col in enumerate(balance_cols, 1):
    plt.subplot(2,2,i)
    sns.boxplot(data=data, y=col, x='isFraud')
    plt.title(f'{col} by Fraud Status')
plt.tight_layout()
plt.show()


# In[42]:


# Feature Engineering(basic)
data['balance_diff_orig'] = data['oldbalanceOrg'] - data['newbalanceOrig']
data['balance_diff_dest'] = data['oldbalanceDest'] - data['newbalanceDest']
data['is_merchant'] = data['nameDest'].str.startswith('M').astype(int)


# In[43]:


# Correlation analysis
numeric_cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                'oldbalanceDest', 'newbalanceDest', 'isFraud', 
                'balance_diff_orig', 'balance_diff_dest']

plt.figure(figsize=(6, 4))
corr = data[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix')
plt.show()


# In[44]:


# Time analysis (step = 1 hour)
plt.figure(figsize=(12, 6))
sns.histplot(data=data, x='step', bins=50, hue='isFraud', multiple='stack')
plt.title('Transactions Over Time (Steps)')
plt.xlabel('Step (1 step = 1 hour)')
plt.show()

# Fraud rate by step (hour)
hourly_fraud = data.groupby('step')['isFraud'].mean()
plt.figure(figsize=(12, 5))
hourly_fraud.plot()
plt.title('Fraud Rate by Hour (Step)')
plt.ylabel('Fraud Rate')
plt.xlabel('Step')
plt.show()


# # Feature Engineering

# In[45]:


data = data.drop_duplicates()
# dropping highly correlated / redudant columns
data = data.drop(['newbalanceOrig', 'newbalanceDest', 'isFlaggedFraud'], axis=1)
print("shape after dropping cols:", data.shape)


# In[46]:


# Transaction type encoding
data = pd.get_dummies(data, columns=['type'], prefix='type', drop_first=True)

# Merchant flag
data['is_merchant_dest'] = data['nameDest'].str.startswith('M').astype(int)

# Account frequency (simple version)
data['account_usage_orig'] = data.groupby('nameOrig')['nameOrig'].transform('count')
data['account_usage_dest'] = data.groupby('nameDest')['nameDest'].transform('count')

# Amount related features
data['amount_to_oldbalance_ratio'] = data['amount'] / (data['oldbalanceOrg'] + 1e-8) 
data['amount_flag'] = (data['amount'] > 200000).astype(int)  

# Time features
data['hour'] = data['step'] % 24
data['is_night'] = data['hour'].isin([0,1,2,3,4,5]).astype(int)

print("Feature Engineering Completed!")
print("New Shape:", data.shape)
data.head()


# In[47]:


# Final feature selection
# Drop identifier columns (not useful for modeling)
data = data.drop(['nameOrig', 'nameDest'], axis=1)
# Final columns
print("Final Columns:", data.columns.tolist())


# In[48]:


# Saving processed data
data.to_csv('fraud_data_processed.csv', index=False)
print("Processed dataset saved as 'fraud_data_processed.csv'")


# In[49]:


df = pd.read_csv('fraud_data_processed.csv')
print("Fraud rata:", df['isFraud'].mean().round(5))


# In[50]:


import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve


# In[51]:


# preparing features & targets
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")


# In[55]:


import xgboost as xgb


# In[59]:


# cleaning any potential NaN/INF values
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
x_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)
# Calculate scale_pos_weight for imbalance
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'aucpr',           # Important for fraud
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'max_depth': 8,
    'learning_rate': 0.05,
    'random_state': 42,
    'scale_pos_weight': scale_pos_weight,
    'tree_method': 'hist'
}

model = xgb.XGBClassifier(**params, n_estimators=500)
# Trainning with early stoppings
model.fit(
    X_train, y_train, 
    eval_set=[(X_test, y_test)],
    verbose=100
)


# In[60]:


# Model evaluation
# Predictions
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba >= 0.5).astype(int)
# Metrics
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
print(f"PR-AUC Score : {average_precision_score(y_test, y_pred_proba):.4f}")


# In[61]:


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()


# In[70]:


# Threshold tuning
from sklearn.metrics import precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
# finding the best threshold
f1_scores = 2 * (precisions *recalls)/(precisions + recalls +1e-8)
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Best Threshold: {best_threshold:.4f}")
print(f"Precision at best threshold: {precisions[np.argmax(f1_scores)]:.4f}")
print(f"Recall at best thrshold: {recalls[np.argmax(f1_scores)]:.4f}")
# testing a few thresholds
for thresh in [0.3, 0.5, 0.7, 0.8]:
    y_pred_new = (y_pred_proba >= thresh).astype(int)
    print(f"/--Threshold = {thresh} --")
    print(classification_report(y_test, y_pred_new))


# In[73]:


# Feature importance == top 15 features
xgb.plot_importance(model, max_num_features=15, importance_type='gain', height=0.8)
plt.title('Top 15 Most important Features')
plt.show
# table
importance = pd.DataFrame({
    'Feature': model.feature_names_in_,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(importance.head(15))


# In[75]:


import joblib
joblib.dump(model, 'xgboost_fraud_model.pkl')
# saving the feature names
joblib.dump(list(X_train.columns), 'model_features.pkl')


# In[76]:


import os
print(os.getcwd())


# In[77]:


# Trying to go up and find the folder
os.chdir('..')  # Go up one level
print("Moved up. Current path:", os.getcwd())
print("Available folders:", os.listdir('.'))


# In[78]:


# Print current path
print("Current path:", os.getcwd())

# Go up several levels to find your user folder
for i in range(5):
    os.chdir('..')
    print(f"Level {i+1} up:", os.getcwd())
    if 'user1' in os.getcwd().lower() or 'appdata' in os.getcwd().lower():
        print("Found user folder!")
        break

print("\nCurrent files/folders:")
print(os.listdir('.'))


# In[79]:


# Go to Users folder
os.chdir(r'C:\Users')

print("Now in:", os.getcwd())
print("Available user folders:", os.listdir('.'))


# In[80]:


print(os.path.abspath('.'))


# In[ ]:




