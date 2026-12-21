
import sys
import string
import pandas as pd
import warnings
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from loge_code import setup_logging

warnings.filterwarnings('ignore')
logger = setup_logging('preprocess')

def convert_to_lower(x_train):
    try:
        for i in x_train.index:
            if isinstance(x_train[i], str):
                x_train[i] = x_train[i].lower()
            else:
                x_train[i] = ''

        return x_train
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def remove_punctuation(x_train):
    try:
        for i in x_train.index:
            x_train[i] = ''.join(
                [j for j in x_train[i] if j not in string.punctuation]
            )

        return x_train
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def word_tokenize(x_train):
    try:
        for i in x_train.index:
            x_train[i] = x_train[i].split()

        return x_train
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def stop_words_removal(x_train):
    try:
        stop_words = stopwords.words("english")

        for i in x_train.index:
            words = []

            for j in x_train[i]:
                if j not in stop_words:
                    words.append(j)

            x_train[i] = words

        return x_train
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def lemmatize(x_train):
    try:
        lem_obj = WordNetLemmatizer()

        for i in x_train.index:
            words = []

            for j in x_train[i]:
                words.append(lem_obj.lemmatize(j))

            x_train[i] = words

        return x_train
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def preprocess1(x_train):
    try:
        x_train = x_train.astype(object)
        x_train = x_train.fillna('')

        x_train = convert_to_lower(x_train)
        x_train = remove_punctuation(x_train)
        x_train = word_tokenize(x_train)
        x_train = stop_words_removal(x_train)
        x_train = lemmatize(x_train)

        return x_train


    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def tfidf_train(x_train):
    try:
        for i in x_train.index:
            x_train[i] = ' '.join(x_train[i])

        tfidf_obj = TfidfVectorizer()
        x_train = tfidf_obj.fit_transform(x_train)
        return x_train, tfidf_obj
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise

def tfidf_predict(x_train, tfidf_obj):
    try:
        for i in x_train.index:
            x_train[i] = ' '.join(x_train[i])
        x_train = tfidf_obj.transform(x_train)
        return x_train.toarray()
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f'Error line {er_line.tb_lineno}: error type {er_type} due to:{er_msg}')
        raise