"""Сравнение трёхблочной и десятиблочной кросс-валидации.

Запуск:  python solution.py
Результаты печатаются в консоль, графики сохраняются в папку figures/ рядом со скриптом.
Полное выполнение занимает около 7 минут на двух ядрах.
"""

# %% [markdown]
# # Сравнение трёхблочной и десятиблочной кросс-валидации
#
# **Цель:** сравнить оценки качества классификатора, которые дают 3-fold и 10-fold кросс-валидация: их смещение, разброс и ошибку относительно качества итоговой модели, надёжность доверительных интервалов, влияние на подбор гиперпараметров и вычислительные затраты.
#
# **План:**
# 1. Кросс-валидация по $K$ блокам и свойства её оценки.
# 2. Реализация разбиения и проверка совпадения с `KFold` и `cross_val_score`.
# 3. Кривые обучения и ожидаемое смещение.
# 4. Метод Монте-Карло: смещение, разброс и ошибка оценки при $K$ от 2 до 20.
# 5. Доверительные интервалы по оценкам блоков.
# 6. Зависимость оценки от разбиения на полных наборах данных.
# 7. Подбор гиперпараметров по 3-fold и 10-fold.
# 8. Вычислительные затраты.
# 9. Выводы.

# %% [markdown]
# ## 1. Теория
#
# Выборка $D = \{(x_i, y_i)\}_{i=1}^{n}$ разбивается на $K$ непересекающихся блоков $D_1, \dots, D_K$ размера около $n/K$. Модель обучается на $D \setminus D_k$ и проверяется на $D_k$, оценкой служит среднее по блокам:
#
# $$\widehat{\mathrm{Acc}}_K = \frac{1}{K}\sum_{k=1}^{K} \mathrm{Acc}\bigl(f_{D \setminus D_k};\, D_k\bigr).$$
#
# Каждая модель обучается на $m_K = n(K-1)/K$ объектах: при $K = 3$ на двух третях выборки, при $K = 10$ на 90 %. Итоговая модель обучается на всех $n$ объектах, и оценить требуется именно её accuracy $\mathrm{Acc}_n$.
#
# **Смещение.** Пусть $\overline{\mathrm{Acc}}(m)$ - ожидаемая accuracy модели, обученной на $m$ случайных объектах (кривая обучения). Каждое слагаемое является несмещённой оценкой $\overline{\mathrm{Acc}}(m_K)$, поэтому
#
# $$\mathbb{E}\,\widehat{\mathrm{Acc}}_K - \overline{\mathrm{Acc}}(n) = \overline{\mathrm{Acc}}(m_K) - \overline{\mathrm{Acc}}(n) \le 0.$$
#
# Оценка пессимистична тем сильнее, чем меньше $K$ и чем круче кривая обучения вблизи $n$. Если кривая на отрезке $[m_3, n]$ близка к линейной, смещение 3-fold больше, чем у 10-fold, в $(n/3)/(n/10) = 3{,}3$ раза; из-за вогнутости кривой отношение ещё больше.
#
# **Разброс.** Дисперсия оценки раскладывается на часть, вызванную выборкой, и часть, вызванную случайным выбором разбиения при фиксированной выборке:
#
# $$\operatorname{Var}\widehat{\mathrm{Acc}}_K = \operatorname{Var}_D\bigl[\mathbb{E}(\widehat{\mathrm{Acc}}_K \mid D)\bigr] + \mathbb{E}_D\bigl[\operatorname{Var}(\widehat{\mathrm{Acc}}_K \mid D)\bigr].$$
#
# При любом $K$ каждый объект ровно один раз попадает в контроль. С ростом $K$ обучающие выборки разных блоков всё сильнее пересекаются: общая часть двух из них составляет $(K-2)/(K-1)$, то есть 50 % при $K = 3$ и 89 % при $K = 10$. Модели блоков становятся похожими, их ошибки коррелируют, и первая составляющая дисперсии растёт; зато модели, обученные на большей выборке, устойчивее, и вторая составляющая убывает. Распространённое утверждение «большое $K$ - малое смещение, но большая дисперсия» проверяется в разделе 4.
#
# **Оценка дисперсии.** Разброс $s^2$ оценок отдельных блоков не определяет дисперсию $\widehat{\mathrm{Acc}}_K$: блоки зависимы, и несмещённой оценки этой дисперсии по одному прогону кросс-валидации не существует (Bengio, Grandvalet, 2004). Наивный интервал $\widehat{\mathrm{Acc}}_K \pm t_{K-1}\, s/\sqrt{K}$ предполагает независимость блоков. Поправка Надо - Бенжио (Nadeau, Bengio, 2003) заменяет множитель $1/K$ на $1/K + n_{\text{test}}/n_{\text{train}}$:
#
# $$\widehat{\mathrm{Acc}}_K \pm t_{K-1}\, s\,\sqrt{\frac{1}{K} + \frac{1}{K-1}}.$$
#
# **Затраты.** Выполняется $K$ обучений на $n(K-1)/K$ объектах; при линейной по объёму выборки стоимости обучения 10-fold дороже 3-fold в $9/2 = 4{,}5$ раза.

# %%
import time
import warnings
from pathlib import Path

import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import stats

from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit, cross_val_score, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)


def save_figure(name):
    path = FIGURES / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[график сохранён: {path.name}]")

N_JOBS = joblib.cpu_count()

BLUE, ORANGE, AQUA, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#8a5cc7"
INK, INK_2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 9.5, "axes.titlesize": 10.5, "axes.titlecolor": INK,
    "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False, "lines.linewidth": 2,
})

DATASETS = {
    "iris": load_iris(return_X_y=True),
    "wine": load_wine(return_X_y=True),
    "breast_cancer": load_breast_cancer(return_X_y=True),
    "digits": load_digits(return_X_y=True),
}
for name, (X, y) in DATASETS.items():
    print(f"{name:14s} объектов={X.shape[0]:5d}  признаков={X.shape[1]:3d}  классов={len(np.unique(y))}")

# %%
MODELS = {
    "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "SVC (RBF)": make_pipeline(StandardScaler(), SVC()),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "GaussianNB": GaussianNB(),
}

# %% [markdown]
# ## 2. Реализация разбиения
#
# Разбиение на последовательные блоки занимает несколько строк: первые $n \bmod K$ блоков на один объект больше остальных, как в `KFold`. Функция `k_fold_scores` обучает копию модели на каждой обучающей части и возвращает accuracy блоков; разбиение можно передать извне, например стратифицированное с перемешиванием. Проверим совпадение блоков с `KFold` и оценок с `cross_val_score` на `wine` для логистической регрессии.

# %%
def k_fold_indices(n, n_splits):
    """Разбиение 0..n-1 на n_splits последовательных блоков; первые n % n_splits блоков на объект больше."""
    sizes = np.full(n_splits, n // n_splits)
    sizes[: n % n_splits] += 1
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    for start, stop in zip(bounds[:-1], bounds[1:]):
        test = np.arange(start, stop)
        yield np.setdiff1d(np.arange(n), test), test


def k_fold_scores(model, X, y, n_splits, splits=None):
    splits = splits if splits is not None else k_fold_indices(len(y), n_splits)
    return np.array([clone(model).fit(X[train], y[train]).score(X[test], y[test]) for train, test in splits])


X_wine, y_wine = DATASETS["wine"]
for n_splits in (3, 10):
    own_splits = list(k_fold_indices(len(y_wine), n_splits))
    library_splits = list(KFold(n_splits).split(X_wine))
    same_splits = all(np.array_equal(a[1], b[1]) for a, b in zip(own_splits, library_splits))
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    model = MODELS["LogisticRegression"]
    own = k_fold_scores(model, X_wine, y_wine, n_splits, cv.split(X_wine, y_wine))
    library = cross_val_score(model, X_wine, y_wine, cv=cv)
    print(f"K = {n_splits:2d}: блоки совпадают с KFold: {same_splits};  "
          f"max |own - cross_val_score| = {np.abs(own - library).max():.1e};  оценка = {own.mean():.4f}")

# %% [markdown]
# Блоки и оценки совпадают точно. Свойства разбиений при разных $K$ для `wine` ($n = 178$):

# %%
rows = []
for n_splits in (2, 3, 5, 10, 20):
    n = len(y_wine)
    train_size, test_size = n - n // n_splits, n // n_splits
    rows.append({
        "K": n_splits,
        "обучение, доля": round(1 - 1 / n_splits, 3),
        "обучение (wine)": f"{n - -(-n // n_splits)}–{train_size}",
        "контроль (wine)": f"{test_size}–{-(-n // n_splits)}",
        "шаг accuracy блока, п.п.": round(100 / test_size, 1),
        "общая часть обучающих выборок": round((n_splits - 2) / (n_splits - 1), 3),
        "обучений": n_splits,
    })
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# При $K = 10$ контрольный блок содержит 17-18 объектов, и accuracy отдельного блока меняется шагами по 5,9 п.п., поэтому оценки блоков сильно разбросаны; при $K = 3$ шаг 1,7 п.п. На точность среднего по блокам это не влияет: всего в контроле при любом $K$ оказываются все $n$ объектов.
#
# ## 3. Генеральные совокупности и кривые обучения
#
# Чтобы измерить ошибку оценки, нужна истинная accuracy модели, которую по одному набору данных узнать нельзя. Поэтому используются генеральные совокупности, из которых многократно извлекается выборка размера $n$, а accuracy обученной на ней модели измеряется на объектах вне выборки:
#
# | совокупность | выборка $n$ | контроль | описание |
# |---|---|---|---|
# | `synthetic` | 100 из 20 000 | другие 20 000 | `make_classification`: 20 признаков, из них 6 информативных и 4 их линейные комбинации, 3 % шума в метках |
# | `breast_cancer` | 100 из 569 | остальные 469 | 2 класса, 30 признаков |
# | `digits` | 200 из 1797 | остальные 1597 | 10 классов, 64 признака |
#
# Выборки стратифицированы по классам. Размеры выборок небольшие: именно в этой области выбор $K$ существенен. Пять моделей с параметрами по умолчанию: логистическая регрессия, kNN и SVC (со `StandardScaler` в конвейере), дерево решений и GaussianNB.


# %%
X_syn, y_syn = make_classification(n_samples=40_000, n_features=20, n_informative=6, n_redundant=4,
                                   class_sep=0.8, flip_y=0.03, random_state=RANDOM_STATE)
POPULATIONS = {
    # имя: (X, y, размер выборки n, фиксированная контрольная часть или None)
    "synthetic": (X_syn, y_syn, 100, np.arange(20_000, 40_000)),
    "breast_cancer": (*DATASETS["breast_cancer"], 100, None),
    "digits": (*DATASETS["digits"], 200, None),
}


def draw_sample(population, rng, size=None):
    """Стратифицированная выборка размера size из совокупности; контроль - остальные объекты
    (для synthetic - отдельные 20 000 объектов)."""
    X, y, n, test = POPULATIONS[population]
    pool = np.arange(20_000) if test is not None else np.arange(len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=size or n, random_state=rng.randint(2**31 - 1))
    sample = pool[next(splitter.split(pool, y[pool]))[0]]
    test = test if test is not None else np.setdiff1d(pool, sample)
    return X[sample], y[sample], X[test], y[test]


def subsample(X, y, size, rng):
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=rng.randint(2**31 - 1))
    index = next(splitter.split(X, y))[0]
    return X[index], y[index]


def learning_curve_repeat(population, model, sizes, seed):
    """Accuracy моделей, обученных на вложенных подвыборках одной выборки размера n."""
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    scores = []
    for size in sizes:
        X_m, y_m = (X_s, y_s) if size == len(y_s) else subsample(X_s, y_s, size, rng)
        scores.append(clone(model).fit(X_m, y_m).score(X_t, y_t))
    return scores


def run_chunk(function, args, seeds):
    return [function(*args, seed) for seed in seeds]


def parallel_repeats(function, args, n_repeats, first_seed=0):
    """Повторы function(*args, seed) для seed = first_seed, ..., распределённые пачками по процессам."""
    chunks = np.array_split(np.arange(first_seed, first_seed + n_repeats), 4 * N_JOBS)
    results = Parallel(n_jobs=N_JOBS)(delayed(run_chunk)(function, args, chunk) for chunk in chunks)
    return [record for chunk in results for record in chunk]


LC_REPEATS = 100  # модели размера m обучаются на вложенных подвыборках одной выборки размера n
LC_FRACTIONS = np.array([0.3, 0.5, 2 / 3, 0.8, 0.9, 1.0])
curves = {}
for population, (_, _, n, _) in POPULATIONS.items():
    sizes = np.round(n * LC_FRACTIONS).astype(int)
    for model_name, model in MODELS.items():
        scores = np.array(parallel_repeats(learning_curve_repeat, (population, model, sizes), LC_REPEATS))
        curves[population, model_name] = pd.DataFrame(scores, columns=sizes)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
colors = dict(zip(MODELS, [BLUE, ORANGE, AQUA, RED, VIOLET]))
for ax, (population, (_, _, n, _)) in zip(axes, POPULATIONS.items()):
    for model_name in MODELS:
        curve = curves[population, model_name].mean()
        ax.plot(curve.index, curve.values, marker="o", ms=3.5, color=colors[model_name], label=model_name)
    for n_splits, ls in ((3, ":"), (10, "--")):
        ax.axvline(n * (n_splits - 1) / n_splits, color=INK_2, ls=ls, lw=1)
        ax.text(n * (n_splits - 1) / n_splits, ax.get_ylim()[0], f" K={n_splits}", color=INK_2,
                fontsize=8, va="bottom", rotation=90)
    ax.set_title(f"{population}, n = {n}")
    ax.set_xlabel("размер обучающей выборки m")
axes[0].set_ylabel("ожидаемая accuracy")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(MODELS), bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Кривые обучения: средняя accuracy модели, обученной на m объектах", color=INK)
plt.tight_layout(rect=(0, 0.04, 1, 1))
save_figure("1_learning_curves")

def lc_difference(population, model_name, k):
    """Acc(n(K-1)/K) - Acc(n) по парным повторам, п.п.: среднее и стандартная ошибка."""
    curve = curves[population, model_name]
    n = POPULATIONS[population][2]
    difference = 100 * (curve[round(n * (k - 1) / k)] - curve[n])
    return difference.mean(), difference.std() / np.sqrt(len(difference))


predicted_bias = pd.DataFrame({
    (population, model_name): {f"K={k}": "{:+.2f} ± {:.2f}".format(*lc_difference(population, model_name, k))
                               for k in (3, 10)}
    for population in POPULATIONS for model_name in MODELS}).T
print("Acc(n(K-1)/K) - Acc(n), п.п. (среднее ± стандартная ошибка):")
print(predicted_bias.to_string())

# %% [markdown]
# Вертикальные линии отмечают размеры обучающих частей $m_3 = 2n/3$ и $m_{10} = 0{,}9n$. Таблица даёт ожидаемое смещение по кривой обучения; разности вычислены по парам моделей, обученных на вложенных выборках, поэтому их стандартные ошибки малы.
#
# - Все кривые на отрезке от $2n/3$ до $n$ продолжают расти. Прогнозируемое смещение 3-fold составляет 1,9-3,3 п.п. на `synthetic` и 2,0-4,3 п.п. на `digits`; на `breast_cancer` кривые близки к насыщению, и смещение не превышает 0,8 п.п., а у GaussianNB плато уже достигнуто.
# - Смещение 10-fold не превышает 0,8 п.п. На `synthetic` и `digits` оно в 3,5-7 раз меньше, чем у 3-fold, что не меньше линейного прогноза 3,3.
# - Сильнее всего смещена оценка моделей с крутой кривой обучения: дерева решений и kNN на `digits`.
#
# ## 4. Смещение, разброс и ошибка оценки
#
# Для каждой из 15 пар «совокупность - модель» извлекаются 150 выборок. На каждой вычисляются оценки $K$-fold CV при $K \in \{2, 3, 5, 10, 20\}$ (стратифицированное разбиение с перемешиванием) и accuracy $\mathrm{Acc}_n$ модели, обученной на всей выборке. При $K = 3$ и $K = 10$ кросс-валидация повторяется со вторым случайным разбиением, что позволяет выделить разброс, вызванный выбором разбиения.
#
# Ошибка оценки измеряется относительно $\mathrm{Acc}_n$: смещение $\mathbb{E}(\widehat{\mathrm{Acc}}_K - \mathrm{Acc}_n)$, стандартное отклонение оценки по выборкам, $\mathrm{RMSE} = \sqrt{\mathbb{E}(\widehat{\mathrm{Acc}}_K - \mathrm{Acc}_n)^2}$ и корреляция оценки с $\mathrm{Acc}_n$.


# %%
K_VALUES = [2, 3, 5, 10, 20]
N_REPEATS = 150


def simulate(population, model, seed):
    # при K = 20 в отдельных классах digits бывает 19 объектов; предупреждение sklearn об этом не влияет на результат
    warnings.filterwarnings("ignore", message="The least populated class")
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    record = {"true": clone(model).fit(X_s, y_s).score(X_t, y_t)}
    for n_splits in K_VALUES:
        for partition in (0, 1) if n_splits in (3, 10) else (0,):
            cv = StratifiedKFold(n_splits, shuffle=True, random_state=1000 * seed + partition)
            scores = k_fold_scores(model, X_s, y_s, n_splits, cv.split(X_s, y_s))
            record[n_splits, partition] = scores
    return record


start = time.time()
simulations = {}
for population in POPULATIONS:
    for model_name, model in MODELS.items():
        simulations[population, model_name] = parallel_repeats(simulate, (population, model), N_REPEATS,
                                                               first_seed=10_000)
print(f"{len(simulations)} сочетаний × {N_REPEATS} выборок, {time.time() - start:.0f} с")

# %%
def estimates(records, n_splits, partition=0):
    return np.array([r[n_splits, partition].mean() for r in records])


def summarize(records, n_splits):
    true = np.array([r["true"] for r in records])
    if n_splits == "3×2":
        estimate = (estimates(records, 3, 0) + estimates(records, 3, 1)) / 2
    else:
        estimate = estimates(records, n_splits)
    return {
        "смещение": 100 * np.mean(estimate - true),
        "std": 100 * estimate.std(),
        "RMSE": 100 * np.sqrt(np.mean((estimate - true) ** 2)),
        "corr": np.corrcoef(estimate, true)[0, 1],
    }


summary = pd.DataFrame({(population, model_name, n_splits): summarize(records, n_splits)
                        for (population, model_name), records in simulations.items()
                        for n_splits in K_VALUES + ["3×2"]}).T
summary.index.names = ["data", "model", "K"]
headline = summary.xs(3, level="K").join(summary.xs(10, level="K"), lsuffix=" K=3", rsuffix=" K=10")
headline = headline[[f"{m} K={k}" for m in ("смещение", "std", "RMSE", "corr") for k in (3, 10)]]
print(headline.round(2).to_string())

bias_se = {population: np.median([100 * np.std(estimates(records, 3) - [r["true"] for r in records])
                                  / np.sqrt(N_REPEATS) for (p, _), records in simulations.items() if p == population])
           for population in POPULATIONS}
print("\nстандартная ошибка смещения (медиана), п.п.:", {p: round(v, 2) for p, v in bias_se.items()})
print("\nсреднее по пяти моделям:")
print(summary.drop(columns="corr").unstack("K").groupby(level="data", sort=False).mean()
      .loc[:, [(m, k) for m in ("смещение", "std", "RMSE") for k in (3, 10)]].round(2).to_string())

# %% [markdown]
# - **Смещение** при $K = 3$ отрицательно почти во всех случаях: в среднем по моделям −2,9 п.п. на `synthetic`, −0,5 на `breast_cancer` и −2,8 на `digits`; при $K = 10$ соответственно −1,1, −0,2 и −0,5 п.п. На `synthetic` смещение измерено грубо (стандартная ошибка около 0,4 п.п., поскольку accuracy моделей на выборках из 100 объектов разбросана на 5 п.п.); точнее его можно сравнить по разности оценок на одной выборке (следующая ячейка).
# - **Разброс** 10-fold не больше, чем у 3-fold: стандартное отклонение меньше в 12 случаях из 15, а в остальных трёх (дерево и GaussianNB) больше на 0,1-0,2 п.п. Утверждение о большей дисперсии 10-fold на этих данных не подтверждается.
# - **RMSE** у 10-fold меньше во всех 15 сочетаниях: в среднем 5,5 против 6,5 п.п. на `synthetic`, 2,9 против 3,1 на `breast_cancer` и 2,9 против 4,2 на `digits`.
# - **Корреляция** оценки с $\mathrm{Acc}_n$ мала при обоих $K$: кросс-валидация оценивает ожидаемое качество процедуры обучения на выборках размера $n$, а не качество конкретной обученной модели (Bates, Hastie, Tibshirani, 2023). На `breast_cancer` корреляция отрицательна, отчасти из-за конечности совокупности: если в выборку попали трудные объекты, в контроле их меньше.

# %%
rows = []
for (population, model_name), records in simulations.items():
    difference = 100 * (estimates(records, 3) - estimates(records, 10))
    predicted = lc_difference(population, model_name, 3)[0] - lc_difference(population, model_name, 10)[0]
    rows.append({"data": population, "model": model_name,
                 "CV3 - CV10, п.п.": f"{difference.mean():+.2f} ± {difference.std() / np.sqrt(len(difference)):.2f}",
                 "прогноз по кривой обучения": round(predicted, 2),
                 "доля выборок, где CV3 < CV10": round(np.mean(difference < 0), 2)})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# Разность $\widehat{\mathrm{Acc}}_3 - \widehat{\mathrm{Acc}}_{10}$ на одной выборке измеряется гораздо точнее и в 13 случаях из 15 совпадает с прогнозом по кривой обучения в пределах двух стандартных ошибок; заметнее расходятся лишь дерево и GaussianNB на `synthetic`. На `digits` 3-fold даёт меньшую оценку, чем 10-fold, на 76-91 % выборок, на `breast_cancer` и `synthetic` - на 52-71 %: при большом разбросе разность меняет знак, но в среднем отрицательна.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
numeric_k = summary.drop("3×2", level="K")
mean_over_models = numeric_k.groupby(level=["data", "K"]).mean()
for ax, metric in zip(axes, ["смещение", "std", "RMSE"]):
    for population, color in zip(POPULATIONS, [BLUE, ORANGE, AQUA]):
        values = mean_over_models.loc[population, metric]
        ax.plot(values.index.astype(int), values.values, marker="o", ms=5, color=color, label=population)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES, K_VALUES)
    ax.minorticks_off()
    ax.set_xlabel("число блоков K")
    ax.set_title(f"{metric}, п.п.")
axes[0].axhline(0, color=INK_2, lw=0.8)
axes[2].legend()
fig.suptitle("Качество оценки K-fold CV относительно accuracy модели, обученной на всей выборке "
             "(среднее по пяти моделям)", color=INK)
plt.tight_layout()
save_figure("2_cv_quality_vs_k")

# %% [markdown]
# С ростом $K$ смещение быстро убывает до $K = 10$, дальше выигрыш мал. Стандартное отклонение также не растёт, а слегка убывает, сильнее всего при переходе от $K = 2$ к $K = 3$. RMSE определяется в основном разбросом, поэтому при пологой кривой обучения (`breast_cancer`) выбор между 3 и 10 блоками почти не важен, а при крутой (`digits`) RMSE 3-fold в 1,5 раза выше.
#
# Сравним 10-fold с повторением 3-fold на двух разных разбиениях: это 6 обучений против 10. Повторение уменьшает разброс, вызванный разбиением, но не смещение.

# %%
rmse = summary["RMSE"].unstack("K")[[3, "3×2", 10]]
rmse.columns = ["3-fold", "3-fold × 2", "10-fold"]
print("RMSE, п.п.; обучений: 3, 6, 10")
print(rmse.round(2).to_string())

# %% [markdown]
# Двукратная 3-fold точнее однократной во всех случаях, но уступает 10-fold в 13 из 15 сочетаний. Исключения - деревья решений на `synthetic` и `breast_cancer`, у которых разброс от разбиения особенно велик, а разность смещений мала.
#
# Разложим дисперсию оценки на составляющую разбиения, $\tfrac12\mathbb{E}(\widehat{\mathrm{Acc}}^{(1)}_K - \widehat{\mathrm{Acc}}^{(2)}_K)^2$ по двум разбиениям одной выборки, и составляющую выборки (остаток).

# %%
rows = []
for (population, model_name), records in simulations.items():
    for n_splits in (3, 10):
        a, b = estimates(records, n_splits, 0), estimates(records, n_splits, 1)
        total = (a.var() + b.var()) / 2
        within = np.mean((a - b) ** 2) / 2
        rows.append({"data": population, "model": model_name, "K": n_splits,
                     "std общее": 100 * np.sqrt(total), "std от выборки": 100 * np.sqrt(max(total - within, 0)),
                     "std от разбиения": 100 * np.sqrt(within), "доля разбиения": within / total})
decomposition = pd.DataFrame(rows).set_index(["data", "model", "K"]).unstack("K")
print(decomposition.round(2).to_string())

# %% [markdown]
# Теоретический довод о большей дисперсии 10-fold относится к составляющей выборки: она у 10-fold действительно больше в 13 случаях из 15, поскольку модели блоков обучены на сильно пересекающихся выборках и их ошибки коррелируют. Но составляющая разбиения при $K = 3$ в 1,1-2,0 раза больше по стандартному отклонению и составляет 18-58 % дисперсии против 9-52 % при $K = 10$. В сумме 3-fold оказывается не менее изменчивой, а обычно более.
#
# ## 5. Доверительные интервалы
#
# Для каждой выборки строятся 95 %-интервалы по оценкам блоков: наивный и с поправкой Надо - Бенжио. Покрытие - доля выборок, в которых интервал содержит $\mathrm{Acc}_n$; в столбце «покрытие E[acc]» вместо неё используется ожидаемая accuracy, среднее $\mathrm{Acc}_n$ по выборкам.


# %%
def interval_halfwidth(scores, corrected):
    k = len(scores)
    factor = 1 / k + 1 / (k - 1) if corrected else 1 / k
    return stats.t.ppf(0.975, k - 1) * scores.std(ddof=1) * np.sqrt(factor)


rows = []
for (population, model_name), records in simulations.items():
    true = np.array([r["true"] for r in records])
    for n_splits in (3, 10):
        for corrected in (False, True):
            centre = estimates(records, n_splits)
            half = np.array([interval_halfwidth(r[n_splits, 0], corrected) for r in records])
            rows.append({"data": population, "model": model_name, "K": n_splits,
                         "интервал": "Надо–Бенжио" if corrected else "наивный",
                         "покрытие": np.mean(np.abs(centre - true) <= half),
                         "покрытие E[acc]": np.mean(np.abs(centre - true.mean()) <= half),
                         "ширина, п.п.": 200 * half.mean()})
intervals = pd.DataFrame(rows)
coverage = intervals.groupby(["K", "интервал"])[["покрытие", "покрытие E[acc]", "ширина, п.п."]].mean()
print("Среднее по 15 сочетаниям (номинальный уровень 0,95):")
print(coverage.round(3).to_string())
print()
print(intervals.pivot_table(index=["data", "model"], columns=["K", "интервал"], values="покрытие")
      .round(2).to_string())

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8))
labels = list(simulations)
positions = np.arange(len(labels))
for offset, (n_splits, method, color, marker) in zip(
        (-0.27, -0.09, 0.09, 0.27),
        [(3, "наивный", ORANGE, "o"), (3, "Надо–Бенжио", ORANGE, "s"),
         (10, "наивный", BLUE, "o"), (10, "Надо–Бенжио", BLUE, "s")]):
    values = (intervals[(intervals["K"] == n_splits) & (intervals["интервал"] == method)]
              .set_index(["data", "model"]).loc[labels, "покрытие"])
    ax.scatter(positions + offset, values, color=color, marker=marker, s=24,
               facecolor=color if marker == "s" else "white", label=f"K={n_splits}, {method}")
ax.axhline(0.95, color=INK_2, ls="--", lw=1)
ax.set_xticks(positions, [f"{p}\n{m}" for p, m in labels], rotation=90, fontsize=7.5)
ax.set_ylabel("покрытие")
ax.set_title("Доля 95 %-интервалов, накрывших accuracy модели, обученной на всей выборке")
ax.legend(ncol=2, fontsize=8, loc="lower left")
plt.tight_layout()
save_figure("3_interval_coverage")

# %% [markdown]
# - Наивный интервал недопокрывает при обоих $K$ (в среднем 0,91 и 0,90 вместо 0,95), поскольку не учитывает зависимость блоков.
# - С поправкой покрытие близко к номинальному: 0,95 при $K = 3$ и 0,97 при $K = 10$.
# - Интервал с поправкой при $K = 3$ почти вдвое шире: в среднем 37 против 19 п.п. Дисперсия оценивается по трём числам с двумя степенями свободы, и квантиль $t_{2;\,0{,}975} = 4{,}30$ против $t_{9;\,0{,}975} = 2{,}26$. Для интервальной оценки 10-fold заметно предпочтительнее.
#
# Сами интервалы широки, поскольку $n = 100$-$200$: по выборке такого размера accuracy нельзя определить точнее нескольких процентных пунктов при любом $K$.
#
# ## 6. Зависимость оценки от разбиения на полных наборах данных
#
# На полных наборах истинная accuracy неизвестна, но можно измерить, насколько оценка зависит от случайного разбиения. Для $K = 10$ выполняется 30 стратифицированных разбиений с перемешиванием, для $K = 3$ - 90, чтобы сравнить также трёхкратно повторённую 3-fold (9 обучений) с однократной 10-fold (10 обучений) при почти равных затратах.


# %%
FIXED_MODELS = ["LogisticRegression", "kNN", "SVC (RBF)", "DecisionTree"]
N_PARTITIONS = 30


def partition_scores(data_name, model_name, n_splits, seed):
    X, y = DATASETS[data_name]
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return k_fold_scores(MODELS[model_name], X, y, n_splits, cv.split(X, y)).mean()


start = time.time()
partition_runs = {}
for data_name in DATASETS:
    for model_name in FIXED_MODELS:
        for n_splits in (3, 10):
            partition_runs[data_name, model_name, n_splits] = np.array(
                parallel_repeats(partition_scores, (data_name, model_name, n_splits), N_PARTITIONS * (3 if n_splits == 3 else 1)))

rows = []
for data_name in DATASETS:
    for model_name in FIXED_MODELS:
        three, ten = partition_runs[data_name, model_name, 3], partition_runs[data_name, model_name, 10]
        three_x3 = three.reshape(-1, 3).mean(axis=1)
        rows.append({"data": data_name, "model": model_name,
                     "среднее 3-fold": three.mean(), "среднее 10-fold": ten.mean(),
                     "разность, п.п.": 100 * (three.mean() - ten.mean()),
                     "std 3-fold": 100 * three.std(), "std 3-fold×3": 100 * three_x3.std(),
                     "std 10-fold": 100 * ten.std()})
fixed = pd.DataFrame(rows).set_index(["data", "model"])
print(f"{N_PARTITIONS} случайных разбиений на каждое K, {time.time() - start:.0f} с")
print(fixed.round(3).to_string())

# %% [markdown]
# - Средние оценки 3-fold и 10-fold различаются не более чем на 1 п.п.: на полных наборах (150-1797 объектов) кривые обучения близки к насыщению. На `breast_cancer` и `digits` 3-fold ниже во всех случаях, на 0,3-1,0 п.п., сильнее всего у дерева на `digits`. На `iris` и `wine` разность меняет знак и сравнима с разбросом от разбиения.
# - Стандартное отклонение от разбиения у 3-fold в 1,2-2,1 раза больше, чем у 10-fold: результат 3-fold заметнее зависит от `random_state`.
# - Трёхкратная 3-fold по разбросу не уступает 10-fold (меньше или равен в 15 случаях из 16), однако её смещение повторением не устраняется.
#
# ## 7. Подбор гиперпараметров
#
# Кросс-валидация чаще служит для выбора конфигурации, чем для оценки качества. Сравним выбор по 3-fold и 10-fold на 100 выборках из `synthetic` ($n = 100$) и `digits` ($n = 200$) для SVC (сетка $4 \times 4$ по $C$ и $\gamma$) и дерева решений (8 значений `max_depth`). Для каждой конфигурации известна accuracy на контроле; «оракул» выбирает лучшую по ней. Как и в `GridSearchCV`, все конфигурации оцениваются на одном разбиении.


# %%
SEARCHES = {
    "SVC": (make_pipeline(StandardScaler(), SVC()),
            [{"svc__C": c, "svc__gamma": g} for c in (0.1, 1, 10, 100) for g in (0.001, 0.01, 0.1, 1)]),
    "DecisionTree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                     [{"max_depth": d} for d in (1, 2, 3, 4, 6, 8, 12, None)]),
}
SELECTION_POPULATIONS = ["synthetic", "digits"]
SELECTION_REPEATS = 100


def selection_repeat(population, search_name, seed):
    rng = np.random.RandomState(seed)
    X_s, y_s, X_t, y_t = draw_sample(population, rng)
    model, grid = SEARCHES[search_name]
    true = np.array([clone(model).set_params(**params).fit(X_s, y_s).score(X_t, y_t) for params in grid])
    record = {"true": true}
    for n_splits in (3, 10):
        splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X_s, y_s))
        record[n_splits] = np.array([k_fold_scores(clone(model).set_params(**params), X_s, y_s, n_splits, splits).mean()
                                     for params in grid])
    return record


start = time.time()
selection = {(population, search_name): parallel_repeats(selection_repeat, (population, search_name),
                                                         SELECTION_REPEATS, first_seed=20_000)
             for population in SELECTION_POPULATIONS for search_name in SEARCHES}
print(f"{time.time() - start:.0f} с")

rows = []
for (population, search_name), records in selection.items():
    oracle = np.array([r["true"].max() for r in records])
    chosen = {k: np.array([r[k].argmax() for r in records]) for k in (3, 10)}
    for n_splits in (3, 10):
        selected_true = np.array([r["true"][i] for r, i in zip(records, chosen[n_splits])])
        best_score = np.array([r[n_splits].max() for r in records])
        rows.append({"data": population, "search": search_name, "K": n_splits,
                     "accuracy выбранной": selected_true.mean(),
                     "потеря от оракула, п.п.": 100 * (oracle - selected_true).mean(),
                     "best_score - accuracy, п.п.": 100 * (best_score - selected_true).mean(),
                     "совпадение выбора 3 и 10": np.mean(chosen[3] == chosen[10])})
selection_summary = pd.DataFrame(rows).set_index(["data", "search", "K"])
print(selection_summary.round(3).to_string())

# %% [markdown]
# - Accuracy выбранных моделей при $K = 3$ и $K = 10$ различается не более чем на 0,3 п.п.; потеря относительно оракула при обоих $K$ составляет 0,4-2,4 п.п. Пессимистичность 3-fold сдвигает оценки всех конфигураций в одну сторону и на их упорядочение влияет мало.
# - Выбор при этом совпадает лишь в 37-48 % выборок: соседние конфигурации различаются в пределах шума, и победителя определяет случайность.
# - Разность `best_score` и accuracy выбранной модели складывается из оптимизма максимума по сетке и пессимистичности кросс-валидации. При 10-fold преобладает оптимизм (до +4,0 п.п.), при 3-fold они частично компенсируют друг друга (от −3,2 до +2,0 п.п.). Ни в одном случае `best_score` не является надёжной оценкой качества выбранной модели; для неё нужна вложенная кросс-валидация.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for ax, population in zip(axes, SELECTION_POPULATIONS):
    records = selection[population, "DecisionTree"]
    grid = SEARCHES["DecisionTree"][1]
    labels = [str(p["max_depth"]) for p in grid]
    width = 0.27
    oracle_counts = np.bincount([r["true"].argmax() for r in records], minlength=len(grid))
    for offset, (key, color, label) in zip((-width, 0, width), [
            ("oracle", INK_2, "лучшая по контролю"), (3, ORANGE, "выбор 3-fold"), (10, BLUE, "выбор 10-fold")]):
        counts = oracle_counts if key == "oracle" else np.bincount([r[key].argmax() for r in records],
                                                                   minlength=len(grid))
        ax.bar(np.arange(len(grid)) + offset, counts / len(records), width, color=color, label=label)
    ax.set_xticks(range(len(grid)), labels)
    ax.set_xlabel("max_depth")
    ax.set_title(f"{population}: выбранная глубина дерева")
axes[0].set_ylabel("доля выборок")
axes[1].legend()
plt.tight_layout()
save_figure("4_tree_depth_selection")

# %% [markdown]
# На `synthetic` 3-fold чаще выбирает самое мелкое дерево (36 % выборок против 26 % у 10-fold и 15 % у оракула): при обучении на двух третях выборки оптимальная сложность модели меньше, чем на всей выборке. На `digits`, где выборка больше, распределения выбора близки.

# %% [markdown]
# ## 8. Вычислительные затраты
#
# Суммарное время обучения и предсказания на полном `digits` (1797 объектов) в одном процессе.


# %%
X_digits, y_digits = DATASETS["digits"]
TIMED = {
    "LogisticRegression": MODELS["LogisticRegression"],
    "SVC (RBF)": MODELS["SVC (RBF)"],
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}
rows = []
for model_name, model in TIMED.items():
    times = {}
    for n_splits in (3, 10):
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
        result = cross_validate(model, X_digits, y_digits, cv=cv, n_jobs=1)
        times[n_splits] = result["fit_time"].sum() + result["score_time"].sum()
    rows.append({"model": model_name, "3-fold, с": times[3], "10-fold, с": times[10],
                 "отношение": times[10] / times[3]})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print(f"\nотношение суммарных объёмов обучающих выборок: {10 * 0.9 / (3 * 2 / 3):.1f}")

# %% [markdown]
# Отношение времени близко к отношению суммарных объёмов обучающих выборок, 4,5, но несколько меньше: время предсказания не зависит от $K$, поскольку каждый объект предсказывается ровно один раз.
#
# ## 9. Выводы
#
# 1. Оценка $K$-fold CV несмещённо оценивает accuracy модели, обученной на $n(K-1)/K$ объектах, и потому пессимистична по отношению к итоговой модели на величину $\overline{\mathrm{Acc}}(n) - \overline{\mathrm{Acc}}(n(K-1)/K)$. Её задаёт наклон кривой обучения: на выборках из 100-200 объектов смещение 3-fold составило 0,5-2,9 п.п. в среднем по моделям и до 4,2 п.п. для отдельных моделей, смещение 10-fold в 3,5-7 раз меньше. Прогноз смещения по кривой обучения подтверждается прямым сравнением оценок на одних и тех же выборках.
# 2. Утверждение о большей дисперсии 10-fold не подтвердилось. Составляющая дисперсии, вызванная выборкой, у 10-fold действительно больше из-за пересечения обучающих частей (89 % против 50 %), но составляющая, вызванная разбиением, у 3-fold больше в 1,1-2,0 раза по стандартному отклонению. В итоге стандартное отклонение 10-fold меньше в 12 случаях из 15, а RMSE относительно accuracy итоговой модели меньше во всех 15: в среднем 2,9 против 4,2 п.п. на `digits` и 5,5 против 6,5 п.п. на `synthetic`.
# 3. При пологой кривой обучения (большая выборка или простая модель) разница исчезает: на `breast_cancer` RMSE 2,9 против 3,1 п.п., на полных наборах средние оценки 3-fold и 10-fold отличаются не более чем на 1 п.п. Остаётся лишь больший разброс 3-fold от разбиения, в 1,2-2,1 раза.
# 4. Повторение 3-fold уменьшает разброс, но не смещение: трёхкратная 3-fold по устойчивости к разбиению не уступает 10-fold при тех же затратах, однако по RMSE двукратная 3-fold уступает 10-fold в 13 случаях из 15.
# 5. Наивный доверительный интервал по оценкам блоков недопокрывает (около 0,90 вместо 0,95) при обоих $K$; поправка Надо - Бенжио восстанавливает покрытие. При $K = 3$ интервал вдвое шире из-за двух степеней свободы в оценке дисперсии.
# 6. Для подбора гиперпараметров выбор $K$ почти не важен: accuracy выбранных моделей различается не более чем на 0,3 п.п. 3-fold несколько чаще выбирает более простые модели, а `best_score` при обоих $K$ не оценивает качество выбранной модели надёжно.
# 7. 10-fold дороже примерно в 4 раза (теоретически в 4,5). Он предпочтителен для оценки качества на выборках из сотен объектов; 3-fold оправдан, когда обучение дорого, выборка велика (кривая обучения вышла на плато) или нужно лишь сравнить конфигурации.
