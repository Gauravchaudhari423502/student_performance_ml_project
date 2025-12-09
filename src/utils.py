import os
import sys
import dill
import numpy as np 
import pandas as pd
import pickle
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from src.exception import customException


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise customException(e, sys)
    

def evaluate_models(x_train, y_train, x_test, y_test, models, param):
    try:
        report = {}

        # yaha index use mat karo, direct name & model lo
        for model_name, model in models.items():
            # us model ke liye param grid lo, agar diya ho
            para = param.get(model_name, {})

            if para:   # agar param dict empty nahi hai
                gs = GridSearchCV(model, para, cv=3)
                gs.fit(x_train, y_train)
                # best estimator lo
                model = gs.best_estimator_
            else:
                # bina gridsearch simple training
                model.fit(x_train, y_train)

            y_train_pred = model.predict(x_train)
            y_test_pred = model.predict(x_test)

            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test, y_test_pred)

            report[model_name] = test_model_score

        return report

    except Exception as e:
        raise customException(e, sys)
    

def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise customException(e, sys)
