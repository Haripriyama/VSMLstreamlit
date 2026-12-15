import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

import numpy as np

#loading dataset


df=pd.read_csv("train.csv")

print("Dataset Loaded successfully")
print("Shape:",df.shape)
print("\nColumns:")
print(df.columns.tolist())



#remove unnessary columns

df=df.drop(columns=['Employee ID','Date of Joining'])


#handling missing values

df['Resource Allocation'] = df['Resource Allocation'].fillna(
    df["Resource Allocation"].median()
)

df['Mental Fatigue Score'] = df['Mental Fatigue Score'].fillna(
    df['Mental Fatigue Score'].median()
)

#target variable
df = df.dropna(subset=["Burn Rate"])


#categorical faeatures
categorical_columns=[
    "Gender",
    "Company Type",
    "WFH Setup Available"]

for column in categorical_columns:    
    df[column]= df[column].fillna(df[column].mode()[0])

#encode categoraical columns
encoders={}

for column in categorical_columns:
    encoder=LabelEncoder()
    df[column]=encoder.fit_transform(df[column])

    encoders[column]=encoder

#seperate input and target

X=df.drop(columns=['Burn Rate'])
y=df['Burn Rate']


print("\n Input Columns:")
print(X.columns.tolist())

print("\n Target:")
print("Burn Rate")


#train test split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#create model

model=RandomForestRegressor(
    n_estimators=100,
    random_state=42

)

#train model

model.fit(X_train,y_train)
print("\n Model Training Completed!")


#to make predictions
y_pred=model.predict(X_test)

#evaluation
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)


print("\nModel Evaluation")
print("=================")
print("MAE",mae)
print("MSE",mse)
print("RMSE",rmse)
print("R2 Score",r2)

#saving model
joblib.dump(model,"burnout_model.pkl")
print("\nModel saved as burnout_model.pkl")

joblib.dump(encoders,"encoders.pkl")
print("Encoders saved as encoders.pkl")
print("\n Everything completed successfully")
