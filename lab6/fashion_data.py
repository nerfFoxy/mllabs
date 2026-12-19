"""Загрузка набора Fashion-MNIST через Keras.

Файлы (формат IDX, сжатые gzip) взяты из официального репозитория
https://github.com/zalandoresearch/fashion-mnist (папка data/fashion).
"""
from tensorflow import keras
import numpy as np

CLASS_NAMES = ['футболка/топ', 'брюки', 'свитер', 'платье', 'пальто',
               'сандалии', 'рубашка', 'кроссовки', 'сумка', 'ботинки']


def load_fashion_mnist():
    return keras.datasets.fashion_mnist.load_data()


def prepare(x):
    return (x.astype('float32') / 255.0)[..., np.newaxis]
