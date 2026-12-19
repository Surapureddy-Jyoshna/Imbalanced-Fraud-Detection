# Example implementation: expects transactions.csv with Time, Class and numeric features.
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix

df = pd.read_csv('transactions.csv').sort_values('Time')
X = df.drop(columns=['Class'])
y = df['Class']
a, b = int(.7*len(df)), int(.85*len(df))
model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))
model.fit(X.iloc[:a], y.iloc[:a])
p = model.predict_proba(X.iloc[a:b])[:,1]
v = y.iloc[a:b].to_numpy()
# Illustrative costs; replace with actual business costs.
C_FP, C_FN = 10, 500

def cost(t):
    pred = p >= t
    return C_FP * np.sum(pred & (v == 0)) + C_FN * np.sum(~pred & (v == 1))
threshold = min(np.r_[np.linspace(0,1,1001), np.inf], key=cost)
print('Validation average precision:', average_precision_score(v,p))
print('Selected threshold:', threshold)
p_test = model.predict_proba(X.iloc[b:])[:,1]
pred = p_test >= threshold
print('Test average precision:', average_precision_score(y.iloc[b:],p_test))
print(classification_report(y.iloc[b:],pred,zero_division=0))
tn,fp,fn,tp = confusion_matrix(y.iloc[b:],pred,labels=[0,1]).ravel()
print('Test business cost:', C_FP*fp+C_FN*fn)
