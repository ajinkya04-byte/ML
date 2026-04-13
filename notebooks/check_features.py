import pandas as pd
import numpy as np

df=pd.read_csv('Algerian_forest_fires_dataset_CLEANED.csv')
df["Classes"]=np.where(df['Classes'].str.contains('not fire'),0,1)

x=df.drop('FWI',axis=1)
y=df["FWI"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)

def coorelation(dataset,threshold):
    col_corr=set()
    matrix_corr=dataset.corr()
    for i in range (len(matrix_corr.columns)):
        for j in range (i):
            if abs(matrix_corr.iloc[i,j])>threshold:
                colname=matrix_corr.columns[i]
                col_corr.add(colname)
    return col_corr

corr_feature=coorelation(x_train,0.85)
x_train.drop(corr_feature,axis=1,inplace=True)

print("Features kept:", list(x_train.columns))
