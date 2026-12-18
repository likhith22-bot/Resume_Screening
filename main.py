import numpy as np
import pandas as pd
import sys
import pickle
from loge_code import setup_logging
logger=setup_logging('main')
from preprocessing_level_1 import preprocess1
from preprocess_level_2 import tfidf
from imblearn.over_sampling import SMOTE
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
class Resume_Screeing:
    def __init__(self,df):
        try:
            self.df=df.copy()
            self.df=df.dropna()
            logger.info(f"Null values:\n{self.df.isnull().sum()}")
            logger.info(f"Shape of df is {self.df.shape}")
            a={}
            for i in range(len(df['Category'].unique())):
                a[df['Category'].unique()[i]]=i
            self.df['Category']=df['Category'].map(a)
            self.X=self.df.iloc[:,-1]
            self.y=self.df.iloc[:,0]
            #logger.info(f'{self.X.columns}')
            self.X_train,self.X_test,self.y_train,self.y_test=train_test_split(self.X,self.y,test_size=0.2,random_state=42)
            logger.info(f'Training Data : {self.X_train.shape}  \t {self.y_train.shape}')
            logger.info(f'Testing Data : {self.X_test.shape}  \t {self.y_test.shape}')
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
    def preprocess_1(self):
        try:
            logger.info(f'----------------------- preprocessing level 1------------------------------------')
            logger.info(f'Training data before preprocessing level 1{self.X_train.head()}')
            logger.info(f'Testing data before preprocessing level 1{self.X_test.head()}')
            self.X_train,self.X_test=preprocess1(self.X_train,self.X_test)
            logger.info(f'Training data after preprocessing level 1{self.X_train.head()}')
            logger.info(f'Testing data after preprocessing level 1{self.X_test.head()}')
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            logger.info(f'Error line {er_line.tb_lineno}: error type:{er_type} : due to{er_msg}')
    def preprocess_2(self):
        try:
            logger.info(f'----------------------- preprocessing level 2------------------------------------')
            logger.info(f'Training data before preprocessing level 2{self.X_train.head()}')
            logger.info(f'Testing data before preprocessing level 2{self.X_test.head()}')
            self.X_train,self.X_test=tfidf(self.X_train,self.X_test)
            logger.info(f'Training data after TF-IDF vectorization:\n{self.X_train[:2]}')
            logger.info(f'Test data after TF-IDF vectorization:\n{self.X_test[:2]}')
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            logger.info(f'Error line {er_line.tb_lineno}: error type:{er_type} : due to{er_msg}')
    def data_balance(self):
        try:
            logger.info(f'----------------------- data_balance --------------------------')
            logger.info(f'Before Data balance training data is:\n')
            for i in range(len(self.y_train.unique())):
                logger.info(f"Number of Rows for Yes :{i} : Class : {sum(self.y_train == i)}")
            sm_obj = SMOTE(random_state=42)
            self.X_train, self.y_train = sm_obj.fit_resample(self.X_train, self.y_train)
            logger.info(f'After Data balance training data is:\n')
            for i in range(len(self.y_train.unique())):
                logger.info(f"Number of Rows for Yes :{i} : Class : {sum(self.y_train == i)}")
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            logger.info(f'Error line {er_line.tb_lineno} :error type :{er_type} : due to {er_msg}')
    def train(self):
        try:
            logger.info(f'-------------------------------------- Training the algorithm --------------------------------')
            global nb_reg
            nb_reg=GaussianNB()
            nb_reg.fit(self.X_train, self.y_train)
            logger.info(f"Test Data Accuracy : {accuracy_score(self.y_test, nb_reg.predict(self.X_test))}")
            logger.info(f"Test Data Confusion Matrix : {confusion_matrix(self.y_test, nb_reg.predict(self.X_test))}")
            logger.info(f"Test Data Classification Report  : {classification_report(self.y_test, nb_reg.predict(self.X_test))}")
            logger.info(f'Model training is completed successfully')
        except Exception as e:
            er_type,er_msg,er_line=sys.exc_info()
            logger.info(f'Error line {er_line.tb_lineno}: error type:{er_type} :due to : {er_msg}')

    def select_best_parameter(self):
        try:
            global grid_search
            param_grid = {'var_smoothing': np.logspace(0, -9, num=30)}
            grid_search = GridSearchCV(estimator=nb_reg, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=1)
            grid_search.fit(self.X_train, self.y_train)
            logger.info(f"Best Parameters:{grid_search.best_params_}")
            logger.info(f"Best CV Score:{grid_search.best_score_}")
            logger.info(f"Test Accuracy:{grid_search.best_estimator_.score(self.X_test, self.y_test)}")
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f'Error in line no: {er_line.tb_lineno} due to {er_type} : reason : {er_msg}')
    def save_to_file(self):
        try:
            with open('Model.pkl', 'wb') as m:
                pickle.dump(grid_search, m)
            logger.info(f"Model Saved Successfully")
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f'Error line in :{er_line.tb_lineno} due to {er_type} : reason :{er_msg}')
if __name__=="__main__":
    try:
        dfs=pd.read_csv('Data.csv')
        obj = Resume_Screeing(dfs)
        obj.preprocess_1()
        obj.preprocess_2()
        obj.data_balance()
        obj.train()
        obj.select_best_parameter()
        obj.save_to_file()
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error in line {er_line.tb_lineno}: error type {er_type} due to {er_msg}')

