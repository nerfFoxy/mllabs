from pathlib import Path
import os
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)

import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error




RANDOM_STATE = 42
DATA_PATH = "Folds5x2_pp.csv"


# Загрузка и первичный анализ данных

df = pd.read_csv(DATA_PATH)

print("Размер выборки:", df.shape)
print("Пропусков:", int(df.isna().sum().sum()))
print(df.describe().T.round(2))


# Корреляции признаков с целевой переменной (PE - выработка энергии)
corr = df.corr()["PE"].drop("PE").sort_values()
print(corr.round(3))

fig, ax = plt.subplots(figsize=(7, 4))
corr.plot.barh(ax=ax, color="steelblue")
ax.set_title("Корреляция признаков с выработкой электроэнергии")
ax.set_xlabel("коэффициент корреляции Пирсона")
plt.tight_layout()
plt.savefig("fig0_correlations.png", dpi=130)



FEATURES = ["AT", "V", "AP", "RH"]
X = df[FEATURES].to_numpy(dtype=float)
y = df["PE"].to_numpy(dtype=float)


def my_train_test_split(X, y, test_size=0.2, random_state=None):
    """Случайное разбиение выборки без использования sklearn.
    Индексы перемешиваются генератором с фиксированным seed,
    первые test_size*N объектов идут в тест, остальные - в обучение.
    """
    n = len(X)
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(n)
    n_test = int(round(n * test_size))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


X_train, X_test, y_train, y_test = my_train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
print("train:", X_train.shape, " test:", X_test.shape)


def metrics(model, Xa, ya):
    """R^2, RMSE, MAE модели на выборке (Xa, ya)."""
    pred = model.predict(Xa)
    return {"R2": r2_score(ya, pred),
            "RMSE": np.sqrt(mean_squared_error(ya, pred)),
            "MAE": mean_absolute_error(ya, pred)}


# Линейная регрессия

lin = make_pipeline(StandardScaler(), LinearRegression())
lin.fit(X_train, y_train)

m_tr, m_te = metrics(lin, X_train, y_train), metrics(lin, X_test, y_test)
print(f"{'':8s}{'R2':>8s}{'RMSE':>9s}{'MAE':>8s}")
print(f"{'train':8s}{m_tr['R2']:8.3f}{m_tr['RMSE']:9.3f}{m_tr['MAE']:8.3f}")
print(f"{'test':8s}{m_te['R2']:8.3f}{m_te['RMSE']:9.3f}{m_te['MAE']:8.3f}")

coefs = pd.Series(lin[-1].coef_, index=FEATURES).sort_values()
print("\nКоэффициенты (на стандартизованных признаках), МВт на 1 σ:")
print(coefs.round(3))
print("Свободный член:", round(float(lin[-1].intercept_), 3))


# Предсказание vs реальное значение на тесте
pred_test = lin.predict(X_test)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y_test, pred_test, s=14, alpha=0.7)
lims = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
ax.plot(lims, lims, "r--", label="идеал y = ŷ")
ax.set_xlabel("реальная выработка, МВт")
ax.set_ylabel("предсказанная выработка, МВт")
ax.set_title(f"Линейная регрессия, тест (R² = {m_te['R2']:.3f})")
ax.legend()
plt.tight_layout()
plt.savefig("fig1_linear_pred_vs_true.png", dpi=130)



# Полиномиальная регрессия

def kfold_indices(n, k=5, random_state=None):
    """Свой k-fold: возвращает список (train_idx, val_idx)."""
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i]
        trn = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((trn, val))
    return out


def cv_rmse(make_model, Xa, ya, k=5, random_state=RANDOM_STATE):
    """Средняя RMSE по фолдам кросс-валидации."""
    errs = []
    for trn, val in kfold_indices(len(Xa), k, random_state):
        m = make_model()
        m.fit(Xa[trn], ya[trn])
        errs.append(np.sqrt(mean_squared_error(ya[val], m.predict(Xa[val]))))
    return float(np.mean(errs))


def poly_reg(estimator, degree):
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(),
                         estimator)


degrees = range(1, 8)
rows = []
for d in degrees:
    model = make_pipeline(StandardScaler(),
                          PolynomialFeatures(degree=d, include_bias=False),
                          StandardScaler(),
                          LinearRegression())
    model.fit(X_train, y_train)
    tr, te = metrics(model, X_train, y_train), metrics(model, X_test, y_test)
    n_feat = model[1].n_output_features_
    rows.append({"degree": d, "n_features": n_feat,
                 "R2_train": tr["R2"], "R2_test": te["R2"],
                 "RMSE_train": tr["RMSE"], "RMSE_test": te["RMSE"]})

poly_df = pd.DataFrame(rows)
poly_df["RMSE_cv"] = [cv_rmse(lambda: poly_reg(LinearRegression(), d), X_train, y_train) for d in degrees]
print(poly_df.round(3).to_string(index=False))

best_deg = int(poly_df.loc[poly_df["RMSE_cv"].idxmin(), "degree"])
print("\nЛучшая степень по RMSE на кросс-валидации:", best_deg)


fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(poly_df["degree"], poly_df["R2_train"], "o-", label="обучающая")
axes[0].plot(poly_df["degree"], poly_df["R2_test"], "s-", label="тестовая")
axes[0].set_xlabel("степень полинома")
axes[0].set_ylabel("R²")
axes[0].set_title("Точность (R²) от степени полинома")
axes[0].set_xticks(list(degrees))
axes[0].grid(alpha=0.3)
axes[0].legend()

axes[1].plot(poly_df["degree"], poly_df["RMSE_train"], "o-", label="обучающая")
axes[1].plot(poly_df["degree"], poly_df["RMSE_test"], "s-", label="тестовая")
axes[1].set_xlabel("степень полинома")
axes[1].set_ylabel("RMSE, МВт")
axes[1].set_title("Ошибка (RMSE) от степени полинома")
axes[1].set_xticks(list(degrees))
axes[1].grid(alpha=0.3, which="both")
axes[1].legend()

plt.tight_layout()
plt.savefig("fig2_polynomial_degree.png", dpi=130)



# Регуляризация (Ridge и Lasso)

POLY_DEG = 6                                  # степень полинома для регуляризованной модели
N_SMALL = 1000                                # на полной выборке переобучения почти нет,
X_small, y_small = X_train[:N_SMALL], y_train[:N_SMALL]   # поэтому берём малую подвыборку
alphas_ridge = np.logspace(-4, 3, 22)
alphas_lasso = np.logspace(-2, 1, 16)


def alpha_sweep(estimator_cls, alphas, degree, **kw):
    rows = []
    for a in alphas:
        make = lambda a=a: poly_reg(estimator_cls(alpha=a, **kw), degree)
        model = make().fit(X_small, y_small)
        tr, te = metrics(model, X_small, y_small), metrics(model, X_test, y_test)
        rows.append({"alpha": a,
                     "R2_train": tr["R2"], "R2_test": te["R2"],
                     "RMSE_train": tr["RMSE"], "RMSE_test": te["RMSE"],
                     "RMSE_cv": cv_rmse(make, X_small, y_small)})
    return pd.DataFrame(rows)


ridge_df = alpha_sweep(Ridge, alphas_ridge, POLY_DEG)
lasso_df = alpha_sweep(Lasso, alphas_lasso, POLY_DEG, max_iter=20000)

best_ridge = ridge_df.loc[ridge_df["RMSE_cv"].idxmin()]
best_lasso = lasso_df.loc[lasso_df["RMSE_cv"].idxmin()]
print("Ridge: лучший alpha по CV =", f"{best_ridge['alpha']:.4g}",
      f"| CV RMSE = {best_ridge['RMSE_cv']:.3f}",
      f"| test R2 = {best_ridge['R2_test']:.3f}, test RMSE = {best_ridge['RMSE_test']:.3f}")
print("Lasso: лучший alpha по CV =", f"{best_lasso['alpha']:.4g}",
      f"| CV RMSE = {best_lasso['RMSE_cv']:.3f}",
      f"| test R2 = {best_lasso['R2_test']:.3f}, test RMSE = {best_lasso['RMSE_test']:.3f}")


fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for col, (name, d, best) in enumerate([("Ridge", ridge_df, best_ridge),
                                       ("Lasso", lasso_df, best_lasso)]):
    ax = axes[0, col]
    ax.semilogx(d["alpha"], d["R2_train"], "o-", label="обучающая")
    ax.semilogx(d["alpha"], d["R2_test"], "s-", label="тестовая")
    ax.axvline(best["alpha"], color="gray", ls="--", label=f"лучший α (CV) = {best['alpha']:.3g}")
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("коэффициент регуляризации α")
    ax.set_ylabel("R²")
    ax.set_title(f"{name}: R² от α (полином степени {POLY_DEG})")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, col]
    ax.semilogx(d["alpha"], d["RMSE_train"], "o-", label="обучающая")
    ax.semilogx(d["alpha"], d["RMSE_test"], "s-", label="тестовая")
    ax.semilogx(d["alpha"], d["RMSE_cv"], "^--", label="кросс-валидация", alpha=0.8)
    ax.axvline(best["alpha"], color="gray", ls="--")
    ax.set_xlabel("коэффициент регуляризации α")
    ax.set_ylabel("RMSE, МВт")
    ax.set_title(f"{name}: RMSE от α")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

plt.tight_layout()
plt.savefig("fig3_regularization.png", dpi=130)
plt.show()


# Итоговое сравнение моделей на тестовой выборке

final_models = {
    "Линейная регрессия": lin,
    f"Полином степени {best_deg} (без регуляризации)": make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=best_deg, include_bias=False),
        StandardScaler(), LinearRegression()).fit(X_train, y_train),
    f"[{N_SMALL} прим.] Полином степени {POLY_DEG} без регуляризации":
        poly_reg(LinearRegression(), POLY_DEG).fit(X_small, y_small),
    f"[{N_SMALL} прим.] Полином степени {POLY_DEG} + Ridge (α={best_ridge['alpha']:.3g})":
        poly_reg(Ridge(alpha=best_ridge["alpha"]), POLY_DEG).fit(X_small, y_small),
    f"[{N_SMALL} прим.] Полином степени {POLY_DEG} + Lasso (α={best_lasso['alpha']:.3g})":
        poly_reg(Lasso(alpha=best_lasso["alpha"], max_iter=20000), POLY_DEG).fit(X_small, y_small),
}

summary = []
for name, mdl in final_models.items():
    Xa, ya = (X_small, y_small) if name.startswith("[") else (X_train, y_train)
    tr, te = metrics(mdl, Xa, ya), metrics(mdl, X_test, y_test)
    summary.append({"модель": name,
                    "R2 train": tr["R2"], "R2 test": te["R2"],
                    "RMSE test": te["RMSE"], "MAE test": te["MAE"]})
summary_df = pd.DataFrame(summary)
print(summary_df.round(3).to_string(index=False))

lasso_final = final_models[f"[{N_SMALL} прим.] Полином степени {POLY_DEG} + Lasso (α={best_lasso['alpha']:.3g})"]
n_nonzero = int(np.sum(lasso_final[-1].coef_ != 0))
n_total = len(lasso_final[-1].coef_)
print(f"\nLasso обнулил {n_total - n_nonzero} из {n_total} коэффициентов "
      f"(осталось {n_nonzero}).")

summary_df.to_csv("results.csv", index=False)
