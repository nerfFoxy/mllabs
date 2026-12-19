import os
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('once', category=ConvergenceWarning)  # предупреждения оптимизации
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # работаем в папке скрипта
os.makedirs('plots', exist_ok=True)                    # папка для картинок графиков

with ZipFile('data.zip') as archive:
    with archive.open('MovementAAL_target.csv') as file:
        target = pd.read_csv(file)
    target.columns = ['seq_id', 'label']
    sequences = {}
    for seq_id in target['seq_id']:
        with archive.open(f'MovementAAL_RSS_{seq_id}.csv') as file:
            sequences[seq_id] = pd.read_csv(file).values

print('Записей:', len(sequences))
print('Длины записей: мин =', min(len(s) for s in sequences.values()),
      ' макс =', max(len(s) for s in sequences.values()))
print(target['label'].value_counts())


# 2. Признаки
# Записи имеют разную длину, а сеть ждёт вектор одинаковой длины,
# поэтому каждую запись заменяем набором статистик по каждому якорю

# среднее и разброс
# минимум и максимум
# значение в начале и в конце
# изменение (конец минус начало)
# тренд
def make_features(seq):
    t = np.arange(len(seq))
    slope = np.polyfit(t, seq, 1)[0]    # наклон тренда сигнала у каждого якоря
    return np.concatenate([seq.mean(0), seq.std(0), seq.min(0), seq.max(0),
                           seq[0], seq[-1], seq[-1] - seq[0], slope, [len(seq)]])

X = np.array([make_features(sequences[s]) for s in target['seq_id']])
y = target['label'].values
print('Матрица признаков:', X.shape)   # (314, 33)

# 60% обучение, 20% валидация, 20% тест
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

print('train:', X_train.shape, ' val:', X_val.shape, ' test:', X_test.shape)


# 3. Масштабирование признаков

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # параметры считаем только по обучающей выборке
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# 4. Обучение моделей с параметрами по умолчанию и проверка на тесте

def evaluate(model, X, y):
    return accuracy_score(y, model.predict(X))

perc = Perceptron(random_state=42).fit(X_train, y_train)
mlp = MLPClassifier(random_state=42, max_iter=1000).fit(X_train, y_train)

for name, m in [('Perceptron', perc), ('MLPClassifier', mlp)]:
    print(f'{name:14s} accuracy на тесте = {evaluate(m, X_test, y_test):.3f}')
    print(confusion_matrix(y_test, m.predict(X_test)), '\n')


# 5. Эксперименты с параметрами (оцениваем на валидационной выборке)

# Perceptron: коэффициент обучения
etas = [0.0001, 0.001, 0.01, 0.1, 1, 10]
res_eta = [evaluate(Perceptron(eta0=e, random_state=42).fit(X_train, y_train), X_val, y_val) for e in etas]

# Perceptron: коэффициент регуляризации (L2)
alphas = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1]
res_a = [evaluate(Perceptron(penalty='l2', alpha=a, random_state=42).fit(X_train, y_train), X_val, y_val) for a in alphas]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(etas, res_eta, 'o-')
ax[0].set_xscale('log'); ax[0].set_xlabel('eta0'); ax[0].set_ylabel('accuracy'); ax[0].set_title('Perceptron: коэффициент обучения'); ax[0].grid()
ax[1].plot(alphas, res_a, 'o-')
ax[1].set_xscale('log'); ax[1].set_xlabel('alpha (L2)'); ax[1].set_ylabel('accuracy'); ax[1].set_title('Perceptron: регуляризация'); ax[1].grid()
plt.savefig('plots/01_perceptron_eta_alpha.png', dpi=150, bbox_inches='tight')  # сохраняем график в файл
plt.show()

print(pd.DataFrame({'eta0': etas, 'acc': np.round(res_eta, 3)}).to_string(index=False))
print(pd.DataFrame({'alpha': alphas, 'acc': np.round(res_a, 3)}).to_string(index=False))


# MLP: функция оптимизации (solver)
solvers = ['lbfgs', 'sgd', 'adam']
res_s = [evaluate(MLPClassifier(solver=s, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for s in solvers]

plt.figure(figsize=(6, 4))
plt.bar(solvers, res_s)
plt.ylim(0.4, 1); plt.ylabel('accuracy'); plt.title('MLP: функция оптимизации'); plt.grid(axis='y')
plt.savefig('plots/02_mlp_solver.png', dpi=150, bbox_inches='tight')
plt.show()
print(pd.DataFrame({'solver': solvers, 'acc': np.round(res_s, 3)}).to_string(index=False))


# MLP: коэффициент обучения (для adam)
lrs = [0.0001, 0.001, 0.01, 0.1, 1]
res_lr = [evaluate(MLPClassifier(learning_rate_init=lr, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for lr in lrs]

plt.figure(figsize=(6, 4))
plt.plot(lrs, res_lr, 'o-')
plt.xscale('log'); plt.xlabel('learning_rate_init'); plt.ylabel('accuracy'); plt.title('MLP: коэффициент обучения'); plt.grid()
plt.savefig('plots/03_mlp_learning_rate.png', dpi=150, bbox_inches='tight')
plt.show()
print(pd.DataFrame({'lr': lrs, 'acc': np.round(res_lr, 3)}).to_string(index=False))


# MLP: коэффициент регуляризации
alphas_mlp = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10]
res_am = [evaluate(MLPClassifier(alpha=a, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for a in alphas_mlp]

plt.figure(figsize=(6, 4))
plt.plot(alphas_mlp, res_am, 'o-')
plt.xscale('log'); plt.xlabel('alpha'); plt.ylabel('accuracy'); plt.title('MLP: регуляризация'); plt.grid()
plt.savefig('plots/04_mlp_alpha.png', dpi=150, bbox_inches='tight')
plt.show()
print(pd.DataFrame({'alpha': alphas_mlp, 'acc': np.round(res_am, 3)}).to_string(index=False))


# 6. Итог: лучшие параметры (по валидации) и проверка на тесте

def select_model(cls, grid, filename):
    scores = []
    for params in grid:
        model = cls(random_state=42, **params).fit(X_train, y_train)
        scores.append(evaluate(model, X_val, y_val))
    table = pd.DataFrame(grid)
    table['accuracy'] = scores
    table.to_csv(filename, index=False)
    best = grid[int(np.argmax(scores))]
    print(cls.__name__, best, max(scores))
    return cls(random_state=42, **best).fit(X_train, y_train)


p_grid = [dict(eta0=e, penalty='l2', alpha=a) for e in etas for a in alphas]
m_grid = [dict(solver=s, alpha=a, max_iter=1000, learning_rate_init=lr)
          for s in solvers for a in alphas_mlp
          for lr in ([0.001] if s == 'lbfgs' else lrs)]
perc_best = select_model(Perceptron, p_grid, 'perceptron.csv')
mlp_best = select_model(MLPClassifier, m_grid, 'mlp.csv')

for name, m in [('Perceptron', perc_best), ('MLPClassifier', mlp_best)]:
    print(f'\n{name}: accuracy на тесте = {evaluate(m, X_test, y_test):.3f}')
    print(classification_report(y_test, m.predict(X_test), digits=3))
