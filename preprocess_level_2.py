import numpy as np
import pandas as pd
import pickle
import warnings
import sys
warnings.filterwarnings('ignore')
from loge_code import setup_logging
logger = setup_logging('Preprocess_level_2')
from sklearn.feature_extraction.text import TfidfVectorizer
def tfidf(x_train, x_test):
    try:
        logger.info(f'----------------------------------- TF-IDF ----------------------------------------------')
        logger.info(f'Training data before TF-IDF vectorization ...\n{x_train.head()}')
        logger.info(f'Test data after TF-IDF vectorization ...\n{x_test.head()}')
        for i in x_train.index:
            x_train[i] = ' '.join(x_train[i])

        for i in x_test.index:
            x_test[i] = ' '.join(x_test[i])

        tfidf_obj = TfidfVectorizer()
        x_train = tfidf_obj.fit_transform(x_train)
        x_test = tfidf_obj.transform(x_test)
        with open('tfidf.pkl', 'wb') as f:
            pickle.dump(tfidf_obj, f)
        logger.info(f'Training data after TF-IDF vectorization:\n{x_train[:2].toarray()}')
        logger.info(f'Test data after TF-IDF vectorization:\n{x_test[:2].toarray()}')
        return x_train.toarray(), x_test.toarray()

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: Error type :{er_type} : due to{er_msg}')