"""ЛР6, программа 2: загрузка обученной модели из файла и проверка классификатора.

Примеры запуска (из папки lab6):
    python predict.py --test                         # точность на всей тестовой выборке Fashion-MNIST
    python predict.py samples/sample_00_брюки.png        # классифицировать свои картинки (одну или несколько)
    python predict.py samples/                       # все картинки из папки
    python predict.py --random 12                    # 12 случайных тестовых картинок -> predictions.png

Подойдёт любая картинка с одним предметом одежды (png, jpg и т.д.). Программа сама
переведёт её в оттенки серого, уменьшит до 28x28 и, если фон светлый,
инвертирует цвета (в Fashion-MNIST предмет светлый на чёрном фоне).
"""
import argparse
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

from fashion_data import load_fashion_mnist, prepare, CLASS_NAMES

IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp')


def load_image(path):
    """Читает файл и превращает его в массив (28, 28, 1) как в обучающих данных."""
    img = Image.open(path).convert('L')               # оттенки серого
    arr = np.asarray(img, dtype=np.float32)
    # по краям картинки оцениваем фон: если он светлый — инвертируем
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        img = ImageOps.invert(img)
    # вписываем предмет в квадрат с сохранением пропорций, как в Fashion-MNIST
    img = ImageOps.pad(img, (max(img.size),) * 2, color=0)
    img = img.resize((28, 28), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32)[..., np.newaxis] / 255.0


def collect_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMAGE_EXT))
        else:
            files.append(p)
    return files


def predict_files(model, files):
    batch = np.stack([load_image(f) for f in files])
    probs = model.predict(batch, verbose=0)
    for f, p in zip(files, probs):
        top = np.argsort(p)[::-1][:3]
        alt = ', '.join(f'{CLASS_NAMES[i]} {p[i]:.0%}' for i in top[1:])
        print(f'{os.path.basename(f):40s} -> {CLASS_NAMES[top[0]]:14s} ({p[top[0]]:.1%})   далее: {alt}')


def evaluate_test(model):
    _, (x_test, y_test) = load_fashion_mnist()
    probs = model.predict(prepare(x_test), verbose=0)
    pred = probs.argmax(axis=1)
    print(f'Точность на тестовой выборке ({len(y_test)} изображений): {(pred == y_test).mean():.4f}\n')
    print(f'{"класс":14s} точность')
    for c, name in enumerate(CLASS_NAMES):
        m = y_test == c
        print(f'{name:14s} {(pred[m] == c).mean():.3f}')


def show_random(model, n, out='predictions.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _, (x_test, y_test) = load_fashion_mnist()
    idx = np.random.default_rng().choice(len(x_test), n, replace=False)
    probs = model.predict(prepare(x_test[idx]), verbose=0)
    cols = min(n, 6)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(2.2 * cols, 2.6 * rows))
    for i, (j, p) in enumerate(zip(idx, probs)):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(x_test[j], cmap='gray')
        ok = p.argmax() == y_test[j]
        plt.title(f'{CLASS_NAMES[p.argmax()]}\n{p.max():.0%}' + ('' if ok else f'\n(верно: {CLASS_NAMES[y_test[j]]})'),
                  color='green' if ok else 'red', fontsize=9)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f'Сохранено: {out}')


def main():
    parser = argparse.ArgumentParser(description='Проверка обученной CNN (Fashion-MNIST)')
    parser.add_argument('images', nargs='*', help='файлы картинок или папки с картинками')
    parser.add_argument('--model-path', default='fashion_cnn.keras')
    parser.add_argument('--test', action='store_true', help='оценить точность на тестовой выборке')
    parser.add_argument('--random', type=int, metavar='N', help='показать предсказания для N случайных тестовых картинок')
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        sys.exit(f'Файл модели {args.model_path} не найден. Сначала запустите: python train_cnn.py')
    model = keras.models.load_model(args.model_path)
    print(f'Модель загружена из {args.model_path}\n')

    if args.test:
        evaluate_test(model)
    if args.random:
        show_random(model, args.random)
    if args.images:
        predict_files(model, collect_files(args.images))
    if not (args.test or args.random or args.images):
        parser.print_help()


if __name__ == '__main__':
    main()

