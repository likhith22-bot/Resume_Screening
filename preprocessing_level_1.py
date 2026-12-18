import sys
import string
import numpy as np
import pandas as pd
import nltk
#nltk.download('wordnet')
#nltk.download('omw-1.4')
import warnings
warnings.filterwarnings('ignore')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from loge_code import setup_logging
logger = setup_logging('preprocessing_level_1')
def convert_to_lower(x_train,x_test):
    try:
        logger.info(f'-------------------------------- Converting to lowercase-------------------------------------\n')
        logger.info(f'x_train data before converting to lower:\n {x_train.head()}')
        logger.info(f'x_test data before converting to lower: \n{x_test.head()}')
        for i in x_train.index:
            x_train[i] = x_train[i].lower()
        for i in x_test.index:
            x_test[i] = x_test[i].lower()
        logger.info(f'x_train data after converting to lowercase: \n{x_train.head()}')
        logger.info(f'x_test data after converting to lowercase: \n{x_test.head()}')
        return x_train,x_test
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
def remove_punctuation(x_train,x_test):
    try:
        logger.info(f'-------------------------------- Removing punctuation -------------------------------\n')
        logger.info(f'x_train data before removing punctuation:\n {x_train.head()}')
        logger.info(f'x_test data before removing punctuation: \n{x_test.head()}')
        for i in x_train.index:
            x_train[i] = ''.join([j for j in x_train[i] if j not in string.punctuation])
        for i in x_test.index:
            x_test[i] = ''.join([j for j in x_test[i] if j not in string.punctuation])
        logger.info(f'x_train data after removing punctuation: \n{x_train.head()}')
        logger.info(f'x_test data after removing punctuation: \n{x_test.head()}')
        return x_train,x_test
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
def word_tokenize(x_train,x_test):
    try:
        logger.info(f'--------------------------------- WordTokenizer --------------------------------------\n')
        logger.info(f'x_train data before tokenization:\n {x_train.head()}')
        logger.info(f'x_test data before tokenization: \n{x_test.head()}')
        for i in x_train.index:
            x_train[i]=x_train[i].split()
        for i in x_test.index:
            x_test[i]=x_test[i].split()
        logger.info(f'x_train data after tokenization:\n {x_train.head()}')
        logger.info(f'x_test data after tokenization: \n{x_test.head()}')
        return x_train,x_test
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
def stop_words_removal(x_train,x_test):
    try:
        logger.info(f'------------------------------- StopWordRemoval ------------------------------------\n')
        logger.info(f'x_train data before stop removal:\n {x_train.head()}')
        logger.info(f'x_test data before stop removal: \n{x_test.head()}')
        for i in x_train.index:
            words = []
            for j in x_train[i]:
                if j not in stopwords.words("english"):
                    words.append(j)
            x_train[i] = words
        for i in x_test.index:
            words = []
            for j in x_test[i]:
                if j not in stopwords.words("english"):
                    words.append(j)
            x_test[i] = words
        logger.info(f'x_train data after stop removal:\n {x_train.head()}')
        logger.info(f'x_test data after stop removal:\n{x_test.head()}')
        return x_train,x_test
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
def lemmatize(x_train,x_test):
    logger.info(f'--------------------------------- LemmatizeLemmatizer ---------------------------------\n')
    logger.info(f'x_train data before lemmatization:\n {x_train.head()}')
    logger.info(f'x_test data before lemmatization: \n{x_test.head()}')
    lem_obj= WordNetLemmatizer()
    for i in x_train.index:
        words = []
        for j in x_train[i]:
            words.append(lem_obj.lemmatize(j))
        x_train[i] = words

    for i in x_test.index:
        words = []
        for j in x_test[i]:
            words.append(lem_obj.lemmatize(j))
        x_test[i] = words
    logger.info(f'x_train data after lemmatization:\n {x_train.head()}')
    logger.info(f'x_test data after lemmatization: \n{x_test.head()}')
    return x_train,x_test
def preprocess1(x_train,x_test):
    try:
        x_train = x_train.astype(object)
        x_test = x_test.astype(object)
        x_train, x_test = convert_to_lower(x_train, x_test)
        x_train, x_test = remove_punctuation(x_train, x_test)
        x_train, x_test = word_tokenize(x_train, x_test)
        x_train, x_test = stop_words_removal(x_train, x_test)
        x_train, x_test = lemmatize(x_train, x_test)
        return x_train,x_test
    except Exception as e:
        er_type,er_msg,er_line=sys.exc_info()
        logger.info(f'Error in line {er_line.tb_lineno}: Error type{er_type} due to:{er_msg}')