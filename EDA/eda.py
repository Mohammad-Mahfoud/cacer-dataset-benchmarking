import numpy as np 
import pandas as pd 
from sklearn.decomposition import PCA
from pathlib import Path 
import matplotlib.pyplot as plt 
import seaborn as sns 


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data" / "data.csv"

dataset = pd.read_csv(DATA_PATH)

## dropping the id column: 
dataset = dataset.drop(["id","Unnamed: 32"],axis=1)

## dropping duplicates
dataset = dataset.drop_duplicates()

## fixing names of columns: 
dataset = dataset.rename({"concave points_worst":"concave_points_worst",
                          "concave points_se":"concave_points_se",
                          "concave points_mean":"concave_points_mean"},axis=1)


## checking collinearity: 
collinearity = dataset[["radius_mean","area_mean","perimeter_mean"]].corr()
sns.heatmap(collinearity,cmap="coolwarm",annot=True)
# plt.show()

collinearity_2 = dataset[["radius_se","perimeter_se","area_se"]].corr()
sns.heatmap(collinearity_2,cmap="coolwarm",annot=True)
# plt.show()


# splitting into features and target and mapping the target into 0 or 1 based on type: 

X = dataset.drop(["diagnosis"],axis=1)
y = dataset["diagnosis"].map({"M":1,"B":0})

 
## creating the cat and num and pca1 and pca2 columns: 
num_cols = X.select_dtypes(include=["int64","float64"]).columns.to_list()
cat_cols = X.select_dtypes(include=["string","category","object"]).columns.to_list()
pca1_cols = ["radius_mean","area_mean","perimeter_mean"]
pca2_cols = ["radius_se","perimeter_se","area_se"]


