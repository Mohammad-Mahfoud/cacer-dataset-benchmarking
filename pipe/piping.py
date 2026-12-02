import pandas as pd 
import numpy as np 
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from EDA.eda import num_cols,cat_cols,pca1_cols,pca2_cols


pca_cols = set(pca1_cols + pca2_cols)
knn_num_cols = [col for col in num_cols if col not in pca_cols]

### num cols pipeline: 
num_pipe = Pipeline([
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler())
])

### cat cols pipeline: 
cat_pipe = Pipeline([
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])

## pca1 cols pipeline: 
pca_1_pipe = Pipeline([
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler()),
    ("pca",PCA(n_components=1,random_state=42))
])

pca_2_pipe = Pipeline([
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler()),
    ("pca",PCA(n_components=1,random_state=42))
])


knn_col_transformer = ColumnTransformer([
    ("num",num_pipe,knn_num_cols),
    ("cat",cat_pipe,cat_cols),
    ("pca1",pca_1_pipe,pca1_cols),
    ("pca2",pca_2_pipe,pca2_cols)
])

nb_col_transformer = ColumnTransformer([
    ("num",num_pipe,num_cols),
    ("cat",cat_pipe,cat_cols)
])