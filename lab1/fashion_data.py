"""Fashion-MNIST из локальных файлов NPZ.

Источник: https://github.com/zalandoresearch/fashion-mnist
"""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
CLASS_NAMES = ['футболка/топ', 'брюки', 'свитер', 'платье', 'пальто',
               'сандалии', 'рубашка', 'кроссовки', 'сумка', 'ботинки']


def read_part(name):
    with np.load(DATA / name, allow_pickle=False) as data:
        return data["images"], data["labels"]


def load_fashion_mnist():
    x1, y1 = read_part("train_1.npz")
    x2, y2 = read_part("train_2.npz")
    train = np.concatenate((x1, x2)), np.concatenate((y1, y2))
    return train, read_part("test.npz")


def prepare(x):
    return (x.astype('float32') / 255.0)[..., np.newaxis]
