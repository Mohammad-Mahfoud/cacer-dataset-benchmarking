import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split
from EDA.eda import dataset,X,y
from models.knn_model import knn_grid 
from models.nb_model import nb_grid
from performance.metrics import evaluation_metrics

## dataset loading : 

df = dataset 

### applying train test split on X and y: 
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)


## fitting and predicting on KNN model : 
knn_model = knn_grid
knn_model.fit(X_train,y_train)
knn_prediction = knn_model.predict(X_test)

## fitting and predicting on naive bayes model : 
nb_model = nb_grid
nb_model.fit(X_train,y_train)
nb_prediction = nb_model.predict(X_test)



### Perfromance metrics on Both Models:  
evaluation_metrics("KNN",y_test,knn_prediction)
evaluation_metrics("Naive Bayes",y_test,nb_prediction)