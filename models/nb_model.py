import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
from pipe.piping import nb_col_transformer
from sklearn.pipeline import Pipeline


preporcessor = nb_col_transformer

naive_bayes_pipeline = Pipeline([
    ("preprocessor",preporcessor),
    ("model",GaussianNB())
])


# models/nb_model.py
param_grid = {
    "model__var_smoothing": np.logspace(0, -9, num=100),
}

nb_grid = GridSearchCV(param_grid=param_grid,estimator=naive_bayes_pipeline,cv=5,n_jobs=-1)