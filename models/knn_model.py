import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from pipe.piping import knn_col_transformer 
from sklearn.pipeline import Pipeline


preprocessor = knn_col_transformer

knn_pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("model",KNeighborsClassifier())
])


# models/knn_model.py
param_grid = {
    "model__n_neighbors": np.arange(1, 31, 2),
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan", "minkowski"],
    "model__p": [1, 2],
}

knn_grid = GridSearchCV(param_grid=param_grid,estimator=knn_pipeline,cv=5,n_jobs=-1)

