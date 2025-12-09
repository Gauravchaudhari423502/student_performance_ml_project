import os
import sys 
import pandas as pd 
from dataclasses import dataclass
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,AdaBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from src.logger import logging
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from src.exception import customException
from src.utils import save_object
from src.utils import evaluate_models

@dataclass
class modeltrainerconfig:
    trained_model_file_path=os.path.join("artifacts","model.pkl")
class modeltrainer:
    
    def __init__(self):
        self.model_trainer_config=modeltrainerconfig()
        
    def initiate_model_trainer(self,train_array,test_array):
        try:
            logging.info("split training and split data")
            x_train,y_train,x_test,y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],
                test_array[:,-1]
            )
            
            models={
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regressor": LinearRegression(),
                "k-neighbours classifier":KNeighborsRegressor(),
                "XGBClassifier": XGBRegressor(),
                "CatBoosting Classifier":CatBoostRegressor(),
                "AdaBoost Classifier":AdaBoostRegressor(),
                    
            }
            
            params={
                "Decision Tree": {
                'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                },
                "Random Forest":{
                'n_estimators': [8,16,32,64,128,256]
                 },
                "Gradient Boosting":{
                'learning_rate':[.1,.01,.05,.001],
                'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                'n_estimators': [8,16,32,64,128,256]
                },
                "Linear Regressor": {},   

                "XGBClassifier":{         
                'learning_rate':[.1,.01,.05,.001],
                'n_estimators': [8,16,32,64,128,256]
                },
                "CatBoosting Classifier":{   
                'depth': [6,8,10],
                'learning_rate': [0.01, 0.05, 0.1],
                'iterations': [30, 50, 100]
                },
                 "AdaBoost Classifier":{    
                'learning_rate':[.1,.01,0.5,.001],
                'n_estimators': [8,16,32,64,128,256]
                }
            }


            model_report:dict=evaluate_models(x_train=x_train,y_train=y_train,x_test=x_test,
                                             y_test=y_test,models=models,param=params)
            
            ## to get the best model score
            best_model_score=max(sorted(model_report.values()))
            ## to get the best model name 
            best_model_name = list(model_report.keys())[  # ✅ sahi
                list(model_report.values()).index(best_model_score)
            ]

            best_model=models[best_model_name]
            
            if best_model_score<0.6:
                raise customException("no best model is found")
            logging.info("best found model  on training and testing dataset") 
            
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
                  
            )
            predicted=best_model.predict(x_test)
            test_r2_score=r2_score(y_test,predicted)
            
            return  test_r2_score
            
             
        
        
        except Exception as e:
            raise customException(e,sys)
        
            
        



 