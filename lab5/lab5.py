import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # графики только сохраняем в файлы, окна не открываем
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # работаем в папке скрипта
os.makedirs("output", exist_ok=True)                    # папка для графиков

RANDOM_STATE = 42
DATA_DIR = "data/"      # здесь лежат histo.csv, hog_gray.csv, index.csv, result.csv, species.csv
N_SPECIES = 32          # настоящее число видов растений


def savefig(name):
    plt.tight_layout()
    plt.savefig(f"output/{name}", dpi=150, bbox_inches="tight")
    plt.close()
    print("  сохранено:", name)


# 1. Загрузка данных и сборка признаков

labels = pd.read_csv(DATA_DIR + "index.csv", index_col=0)["0"].values      # номер вида (только для оценки!)
species = pd.read_csv(DATA_DIR + "species.csv", index_col=0)["0"].values    # названия видов

geom = pd.read_csv(DATA_DIR + "result.csv", index_col=0).T.values           # геометрия формы, 5 признаков
hog = pd.read_csv(DATA_DIR + "hog_gray.csv", index_col=0).values.astype(float)    # HOG, 37 признаков
hist = pd.read_csv(DATA_DIR + "histo.csv", index_col=0).values.astype(float)      # цвет, 3 x 256

print("Изображений:", len(labels), " видов:", len(np.unique(labels)))

# Цветовая гистограмма 3x256 слишком большая: сжимаем до 3x16 и переводим в доли пикселей.
# HOG тоже нормируем на сумму, чтобы не зависел от контрастности снимка.
BINS = 16
color = hist.reshape(len(hist), 3, 256).reshape(len(hist), 3, BINS, -1).sum(axis=3)
color = color / color.sum(axis=2, keepdims=True)
color = color.reshape(len(hist), -1)                      # 48 признаков
hog = hog / hog.sum(axis=1, keepdims=True)

X_raw = np.hstack([geom, hog, color])
print("Матрица признаков:", X_raw.shape)                  # (636, 90)


# 2. Масштабирование

X = StandardScaler().fit_transform(X_raw)
print("Среднее первых признаков:", X.mean(axis=0)[:3].round(3), " std:", X.std(axis=0)[:3].round(3))

# проверка: нужно ли масштабирование (K-means, k = 32)
for name, Xv in [("без масштабирования", X_raw), ("StandardScaler", X)]:
    pred = KMeans(N_SPECIES, n_init=10, random_state=RANDOM_STATE).fit_predict(Xv)
    print(f"K-means, {name:20s} ARI = {adjusted_rand_score(labels, pred):.3f}")


# 3. Проекция на 2 главные компоненты (только для картинок)

pca = PCA(random_state=RANDOM_STATE).fit(X)
Z = pca.transform(X)[:, :2]
print(f"2 компоненты объясняют {pca.explained_variance_ratio_[:2].sum() * 100:.1f}% дисперсии")

cmap = plt.get_cmap("tab20", N_SPECIES)
plt.figure(figsize=(7, 5))
plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap=cmap, s=14)
plt.title("Настоящие виды в проекции на 2 главные компоненты (PCA)")
plt.xticks([]); plt.yticks([])
savefig("fig01_pca_true.png")


# 4. Метрики качества

def evaluate(X_used, pred):
    """Внутренняя метрика (силуэт) и внешние (ARI, NMI - сравнение с настоящими видами)."""
    mask = pred != -1                              # -1 у DBSCAN - это шум
    n_clusters = len(set(pred[mask].tolist()))
    sil = np.nan
    if n_clusters >= 2:
        sil = silhouette_score(X_used[mask], pred[mask])
    return {"кластеров": n_clusters, "шум, %": 100 * (~mask).mean(), "silhouette": sil,
            "ARI": adjusted_rand_score(labels, pred),
            "NMI": normalized_mutual_info_score(labels, pred)}


# 5. K-means: выбор числа кластеров

rows = []
for k in sorted(set(range(2, 51, 2)) | {N_SPECIES}):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    r = evaluate(X, km.labels_)
    r["k"], r["inertia"] = k, km.inertia_
    rows.append(r)
km_df = pd.DataFrame(rows).set_index("k")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(km_df.index, km_df["inertia"], "o-")
ax[0].set_title("Метод локтя: инерция"); ax[0].set_ylabel("инерция")
ax[1].plot(km_df.index, km_df["silhouette"], "o-", color="tab:green")
ax[1].set_title("Силуэт (внутренняя метрика)")
ax[2].plot(km_df.index, km_df["ARI"], "o-", label="ARI")
ax[2].plot(km_df.index, km_df["NMI"], "s-", label="NMI")
ax[2].set_title("Совпадение с видами (внешние метрики)"); ax[2].legend()
for a in ax:
    a.axvline(N_SPECIES, color="gray", ls=":")        # настоящее число видов
    a.set_xlabel("k"); a.grid(alpha=0.3)
savefig("fig02_kmeans_k.png")
print(km_df.loc[[2, 8, 16, 24, 32, 40, 50], ["inertia", "silhouette", "ARI", "NMI"]].round(3))


# 6. Иерархическая (агломеративная) кластеризация

links = ["ward", "complete", "average", "single"]
rows = []
for link in links:
    for k in [8, 16, 24, 32, 40]:
        pred = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)
        r = evaluate(X, pred)
        r["linkage"], r["k"] = link, k
        rows.append(r)
agg_df = pd.DataFrame(rows)

plt.figure(figsize=(7, 4))
for link in links:
    d = agg_df[agg_df["linkage"] == link]
    plt.plot(d["k"], d["ARI"], "o-", label=link)
plt.xlabel("число кластеров"); plt.ylabel("ARI")
plt.title("Агломеративная кластеризация: влияние linkage")
plt.legend(); plt.grid(alpha=0.3)
savefig("fig03_agglomerative.png")
print(agg_df[agg_df["k"] == N_SPECIES].set_index("linkage")[["silhouette", "ARI", "NMI"]].round(3))

Zl = linkage(X, method="ward")
cut = (Zl[-N_SPECIES, 2] + Zl[-(N_SPECIES - 1), 2]) / 2     # высота разреза на 32 кластера
plt.figure(figsize=(12, 4.5))
dendrogram(Zl, truncate_mode="lastp", p=40, leaf_font_size=8, show_contracted=True)
plt.axhline(cut, color="r", ls="--", label="разрез на 32 кластера")
plt.title("Дендрограмма (ward), показаны последние 40 объединений")
plt.ylabel("расстояние объединения"); plt.legend()
savefig("fig04_dendrogram.png")


# 7. GMM и спектральная кластеризация (k = 32)

rows = []
for cov in ["spherical", "diag", "tied", "full"]:
    gmm = GaussianMixture(n_components=N_SPECIES, covariance_type=cov, reg_covar=1e-2,
                          n_init=3, random_state=RANDOM_STATE).fit(X)
    r = evaluate(X, gmm.predict(X))
    r["вариант"] = f"GMM, {cov}"
    rows.append(r)
for nn in [5, 10, 20]:
    pred = SpectralClustering(n_clusters=N_SPECIES, affinity="nearest_neighbors", n_neighbors=nn,
                              assign_labels="cluster_qr", random_state=RANDOM_STATE).fit_predict(X)
    r = evaluate(X, pred)
    r["вариант"] = f"Spectral, n_neighbors={nn}"
    rows.append(r)
other_df = pd.DataFrame(rows).set_index("вариант")
print(other_df[["silhouette", "ARI", "NMI"]].round(3))


# 8. DBSCAN

MIN_SAMPLES = 5
dist, _ = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X).kneighbors(X)
kdist = np.sort(dist[:, -1])               # расстояние до 5-го соседа, по возрастанию

rows = []
for eps in np.round(np.linspace(np.percentile(kdist, 5), np.percentile(kdist, 98), 25), 2):
    r = evaluate(X, DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X))
    r["eps"] = eps
    rows.append(r)
db_df = pd.DataFrame(rows).set_index("eps")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(kdist)
ax[0].set_title("График 5-расстояний (для выбора eps)"); ax[0].set_xlabel("точки (по возрастанию)")
ax[1].plot(db_df.index, db_df["кластеров"], "o-", label="кластеров")
ax1b = ax[1].twinx()
ax1b.plot(db_df.index, db_df["шум, %"], "s-", color="tab:red")
ax1b.set_ylabel("шум, %", color="tab:red")
ax[1].set_title("DBSCAN: кластеры и шум"); ax[1].set_xlabel("eps"); ax[1].set_ylabel("кластеров")
ax[2].plot(db_df.index, db_df["ARI"], "o-", label="ARI")
ax[2].plot(db_df.index, db_df["NMI"], "s-", label="NMI")
ax[2].set_title("DBSCAN: качество от eps"); ax[2].set_xlabel("eps"); ax[2].legend()
for a in ax:
    a.grid(alpha=0.3)
savefig("fig05_dbscan.png")
best_eps = db_df["ARI"].idxmax()
print(db_df[["кластеров", "шум, %", "ARI", "NMI"]].iloc[::4].round(3))


# 9. Итоговое сравнение алгоритмов (лучший вариант каждого, выбор по ARI)

best_link = agg_df[agg_df["k"] == N_SPECIES].set_index("linkage")["ARI"].idxmax()
best_gmm = other_df.filter(like="GMM", axis=0)["ARI"].idxmax().split(", ")[1]
best_nn = int(other_df.filter(like="Spectral", axis=0)["ARI"].idxmax().split("=")[1])

final_pred = {
    f"K-means (k={N_SPECIES})": KMeans(N_SPECIES, n_init=10, random_state=RANDOM_STATE).fit_predict(X),
    f"Агломеративная ({best_link}, {N_SPECIES})": AgglomerativeClustering(N_SPECIES, linkage=best_link).fit_predict(X),
    f"GMM ({best_gmm}, {N_SPECIES})": GaussianMixture(N_SPECIES, covariance_type=best_gmm, reg_covar=1e-2,
                                                       n_init=3, random_state=RANDOM_STATE).fit(X).predict(X),
    f"Spectral (n_neighbors={best_nn}, {N_SPECIES})": SpectralClustering(
        N_SPECIES, affinity="nearest_neighbors", n_neighbors=best_nn,
        assign_labels="cluster_qr", random_state=RANDOM_STATE).fit_predict(X),
    f"DBSCAN (eps={best_eps})": DBSCAN(eps=best_eps, min_samples=MIN_SAMPLES).fit_predict(X),
}
final_df = pd.DataFrame({name: evaluate(X, p) for name, p in final_pred.items()}).T
final_df = final_df.sort_values("ARI", ascending=False)
print(final_df[["кластеров", "шум, %", "silhouette", "ARI", "NMI"]].astype(float).round(3))

ax = final_df[["ARI", "NMI"]].astype(float).plot.bar(figsize=(10, 4.2), rot=12)
ax.set_title("Сравнение алгоритмов кластеризации (больше - лучше)")
ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
savefig("fig06_comparison.png")


# 10. Лучший алгоритм: таблица сопряжённости

best_name = final_df.index[0]
best_pred = final_pred[best_name]
print("\nЛучший алгоритм:", best_name)

ct = pd.crosstab(pd.Series(species[labels], name="вид"), pd.Series(best_pred, name="кластер"))
order = ct.idxmax(axis=0).map({s: i for i, s in enumerate(species)}).sort_values().index
ct = ct.loc[species, order]           # столбцы упорядочены по преобладающему виду -> видна диагональ

plt.figure(figsize=(11, 8))
plt.imshow(ct.values, cmap="Blues", aspect="auto")
plt.yticks(range(len(ct.index)), ct.index, fontsize=7)
plt.xticks(range(len(ct.columns)), ct.columns, fontsize=7)
plt.xlabel("номер кластера"); plt.ylabel("вид растения")
plt.colorbar(label="число листьев")
plt.title(f"Таблица сопряжённости: {best_name}")
savefig("fig07_contingency.png")

purity = (ct.max(axis=1) / ct.sum(axis=1)).sort_values(ascending=False)
print("\nВиды, которые лучше всего собираются в один кластер:")
print((purity.head(6) * 100).round(0).astype(int).astype(str) + "%")
print("\nВиды, которые сильнее всего разбросаны по кластерам:")
print((purity.tail(4) * 100).round(0).astype(int).astype(str) + "%")

final_df.to_csv("output/results.csv")
ct.to_csv("output/species.csv")
