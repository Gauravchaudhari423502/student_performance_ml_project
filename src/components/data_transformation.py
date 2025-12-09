import sys
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.logger import logging
from src.exception import customException
from src.utils import save_object
import os 

class datatranformationconfig:
    preprocessor_obj_file_path=os.path.join('artifacts',"preprocessor.pkl")
    
class datatransformation:
    def __init__(self):
        self.data_tranformation_config=datatranformationconfig()
    def get_data_transformer_objet(self):
        ## this function is responsible for data transformation 
        try:
            numerical_columns=["writing_score","reading_score"]
            categorical_features=["gender","race_ethnicity","parental_level_of_education",
                                  "lunch","test_preparation_course"]
            numerical_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scalar",StandardScaler())
                    
                ]
            )
            
            
            categorical_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder",OneHotEncoder(handle_unknown="ignore")),
                    ("scalar",StandardScaler(with_mean=False))
                ]
            )
            
            logging.info("numericals column standard scalling completed")
            logging.info("categorical column standard scalling completed")
            
            preprocessor=ColumnTransformer(
                [
                    ("numerical_pipeline",numerical_pipeline,numerical_columns),
                    ("categorical_pipeline",categorical_pipeline,categorical_features)
                ]
            )
            
            return preprocessor
            
        except Exception as e:
            raise customException(e,sys)
    
    
    def initiate_data_transformation(self,train_path,test_path):
        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            
            logging.info("read train andf test data completed ")
            
            logging.info("obtaioning preprossing object")
            
            preprocessing_object=self.get_data_transformer_objet()
            target_column_name="math_score"
            numerical_columns=["writing_score","reading_score"]
            
            input_feature_train_df=train_df.drop(columns=[target_column_name],axis=1)
            target_feature_train_df=train_df[target_column_name]
            
            input_feature_test_df=test_df.drop(columns=[target_column_name],axis=1)
            target_feature_test_df=test_df[target_column_name]
            
            logging.info(f"aaplying prerocessing object on traing and test dataframe")
            
            input_feature_train_arr=preprocessing_object.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessing_object.transform(input_feature_test_df)
            
            train_arr=np.c_[
                input_feature_train_arr,np.array(target_feature_train_df )
                
            ]
            test_arr=np.c_[input_feature_test_arr,np.array(target_feature_test_df)]
            logging.info(f"saved processing object")
            save_object(
                file_path=self.data_tranformation_config.preprocessor_obj_file_path,
                obj=preprocessing_object
                
            )
            
            return (
                train_arr,
                test_arr,
                self.data_tranformation_config.preprocessor_obj_file_path,
            )
            
        except Exception as e:
            raise customException(e,sys)
            