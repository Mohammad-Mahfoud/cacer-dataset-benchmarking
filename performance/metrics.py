import pandas as pd 
import numpy as np 
from sklearn.metrics import f1_score,accuracy_score,precision_score,confusion_matrix,recall_score




def evaluation_metrics(model,y_test,y_pred):
    
    acc = accuracy_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    conf_matrix = confusion_matrix(y_test,y_pred)
    recall = recall_score(y_test,y_pred)
    print(
        f"=== {model} ===\n"
        f"Accuracy Score : {acc:.4f}\n"
        f"Precision Score: {precision:.4f}\n"
        f"Recall Score   : {recall:.4f}\n"
        f"F1 Score       : {f1:.4f}\n"
        f"Confusion Matrix:\n{conf_matrix}"
    )

    return {
        "model": model,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": conf_matrix,
    }
    
    


