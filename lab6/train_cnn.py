"""ЛР6, программа 1: обучение свёрточной сети на Fashion-MNIST и сохранение модели в файл.

Запуск (из папки lab6):
    python train_cnn.py                  # обучение, 15 эпох максимум (с ранней остановкой)
    python train_cnn.py --epochs 5       # быстрее, точность чуть ниже

Результат:
    fashion_cnn.keras   — обученная модель (архитектура + веса)
    history.json        — значения точности и потерь по эпохам
"""
import argparse
import json
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')   # меньше служебных сообщений TensorFlow

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from fashion_data import load_fashion_mnist, prepare, CLASS_NAMES


def build_model():
    """Свёрточная сеть: 2 блока свёрток + полносвязная часть."""
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),

        # Блок 1: ищем простые признаки — края, углы, штрихи
        layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, kernel_size=3, padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=2),          # 28x28 -> 14x14
        layers.Dropout(0.25),

        # Блок 2: комбинируем простые признаки в более сложные (воротник, рукав, подошва)
        layers.Conv2D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, kernel_size=3, padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=2),          # 14x14 -> 7x7
        layers.Dropout(0.25),

        # Классификатор
        layers.Flatten(),                          # 7*7*64 = 3136 чисел
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax'),    # вероятности 10 классов
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser(description='Обучение CNN на Fashion-MNIST')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--model-path', default='fashion_cnn.keras')
    args = parser.parse_args()

    tf.random.set_seed(42)
    np.random.seed(42)

    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    x_train, x_test = prepare(x_train), prepare(x_test)
    print(f'Обучающая выборка: {x_train.shape}, тестовая: {x_test.shape}')
    print('Классы:', ', '.join(CLASS_NAMES))

    model = build_model()
    model.summary()

    callbacks = [
        # остановить обучение, если точность на валидации 3 эпохи подряд не растёт,
        # и вернуть веса лучшей эпохи
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
        # уменьшить шаг обучения вдвое, если потери на валидации перестали падать
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2),
    ]
    history = model.fit(x_train, y_train,
                        validation_split=0.1,       # 10% обучающих данных — валидация
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=callbacks, verbose=2)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'\nТочность на тестовой выборке: {test_acc:.4f}  (потери {test_loss:.4f})')

    model.save(args.model_path)
    with open('history.json', 'w', encoding='utf-8') as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=1)
    print(f'Модель сохранена в {args.model_path}')


if __name__ == '__main__':
    main()
