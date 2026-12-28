# =============================================================================
# Импорт библиотек
# =============================================================================
import numpy as np                      # массивы, математика
from scipy.special import genlaguerre   # полиномы Лагерра L_p^|l|
from scipy.special import gammainccinv  # обратная неполная гамма (для R при p=0)
from scipy.optimize import brentq       # численное решение для R при p>0
from scipy.integrate import simpson     # интегрирование
from scipy.ndimage import gaussian_filter  # гауссов фильтр для маски

import plots                            # модуль визуализации


# =============================================================================
# ИСХОДНЫЕ ДАННЫЕ
# =============================================================================

# --- Параметры текущей моды ---
l = 3              # азимутальный индекс текущей моды
p = 2              # радиальный индекс текущей моды

# --- Параметры набора мод (определяют радиус области детекторов) ---
l_max = 4          # максимальный |l| в наборе мод
p_max = 2          # максимальный p в наборе мод
eta = 0.95         # доля мощности, определяющая радиус R
eps_eta = 1e-4     # допустимая погрешность доли мощности
R_margin = 1.5     # коэффициент запаса по R: R_det = R * R_margin
                   # учитывает расширение и смещение пучка при искажениях

# --- Параметры невозмущённого пучка ---
I0 = 1.0           # нормировочная интенсивность, Вт/м^2

# --- Параметры для расчёта w(z) ---
w0 = 1.0e-3        # начальный радиус на передатчике, м
z = 1000.0         # расстояние от передатчика до приёмника, м
lambda_ = 1.55e-6  # длина волны, м


# =============================================================================
# РАСЧЁТНЫЕ ПАРАМЕТРЫ ПОЛЯ
# =============================================================================
z_R = np.pi * w0**2 / lambda_          # рэлеевская длина, м
w = w0 * np.sqrt(1.0 + (z / z_R)**2)   # радиус пучка на приёмнике, м


# =============================================================================
# Параметры случайных искажений поля
# =============================================================================

# --- 1. Случайное вращение ---
theta_min, theta_max = 0.0, 2.0 * np.pi   # диапазон угла поворота

# --- 2. Случайное масштабирование ---
m_s = 1.0          # медиана множителя масштаба
sigma_s = 0.15     # логарифмический разброс множителя масштаба
s_min, s_max = 0.7, 1.3   # границы обрезки множителя масштаба

# --- 3. Амплитудная маска (коррелированное случайное поле) ---
sigma_mask = 0.5   # СКО поля маски (глубина искажения)
corr_len = 0.3     # корреляционная длина в единицах w_s

# --- 4. Случайная общая интенсивность ---
m_A = 1.0          # медиана множителя интенсивности
sigma_A = 0.35     # логарифмический разброс множителя интенсивности
A_min, A_max = 0.5, 1.5   # границы обрезки множителя интенсивности

# --- 5. Случайная фоновая засветка ---
alpha_bg = 0.05    # доля среднего фона от I0 * A_det

# --- 6. Случайное смещение центра ---
sigma_shift = 0.5  # СКО сдвига центра в единицах w


# =============================================================================
# Параметры детекторов (апертур)
# =============================================================================
# Каждая строка: [x_center, y_center, radius]
# x_center, y_center — координаты центра в единицах R_det
# radius — радиус апертуры в системе СИ (м)

detectors = np.array([
    [ 0.3,  0.0, 0.3],
    [ 0.0,  0.4, 0.3],
    [-0.5,  0.0, 0.3],
    [ 0.0, -0.6, 0.3],
    [ 0.0,  0.0, 0.3],
])


# =============================================================================
# ИСПОЛЬЗУЕМЫЕ ФУНКЦИИ
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Интенсивность невозмущённого поля
# -----------------------------------------------------------------------------
def lg_intensity(r, l, p, w, I0):
    """
    Профиль интенсивности ЛГ-моды.

    Параметры:
        r   — массив (или скаляр) радиусов, м
        l   — азимутальный индекс
        p   — радиальный индекс
        w   — радиус пучка, м
        I0  — нормировочная интенсивность, Вт/м^2

    Возвращает:
        I — массив интенсивности той же формы, что r
    """
    # Обобщённый полином Лагерра L_p^|l|(x), x = 2 r^2 / w^2
    x = 2.0 * r**2 / w**2
    L = genlaguerre(p, abs(l))(x)

    # Профиль интенсивности
    I = I0 * (np.sqrt(2.0) * r / w)**(2 * abs(l)) * L**2 * np.exp(-2.0 * r**2 / w**2)
    return I


# -----------------------------------------------------------------------------
# 2. Радиус максимальной моды в плоскости детектора
# -----------------------------------------------------------------------------
def compute_R():
    """
    Находит радиус R, внутри которого сосредоточена доля eta мощности
    максимальной моды набора (l_max, p_max). Решение — бисекция по R.

    Возвращает:
        R — радиус, м
    """
    l_ = l_max
    p_ = p_max
    r_hi_factor = 5.0

    def integrand(r):
        # подынтегральная функция: 2*pi*r*I(r)
        return 2.0 * np.pi * r * lg_intensity(r, l_, p_, w, I0)

    r_hi = r_hi_factor * w
    R_grid = np.linspace(0.0, r_hi, 20000)
    P_total = simpson(integrand(R_grid), x=R_grid)

    def power_fraction(R):
        # доля мощности внутри радиуса R
        r_grid = np.linspace(0.0, R, 4000)
        P_R = simpson(integrand(r_grid), x=r_grid)
        return P_R / P_total

    # бисекция
    lo, hi = 0.0, r_hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power_fraction(mid) < eta:
            lo = mid
        else:
            hi = mid
        if abs(power_fraction(mid) - eta) < eps_eta:
            break
    return 0.5 * (lo + hi)


# -----------------------------------------------------------------------------
# 3. Построение сетки в декартовой и полярной системах координат
# -----------------------------------------------------------------------------
def build_grid(R_det, N):
    """
    Строит квадратную сетку в квадрате [-R_det, R_det] x [-R_det, R_det].

    Параметры:
        R_det — радиус области детекторов (полуразмер квадрата), м
        N     — число точек по каждой оси (сетка N x N)

    Возвращает:
        X, Y   — 2D-массивы декартовых координат (shape N x N)
        r, phi — 2D-массивы полярных координат (shape N x N)
    """
    x = np.linspace(-R_det, R_det, N)
    y = np.linspace(-R_det, R_det, N)
    X, Y = np.meshgrid(x, y, indexing='xy')

    r = np.sqrt(X**2 + Y**2)
    phi = np.arctan2(Y, X)

    return X, Y, r, phi


# -----------------------------------------------------------------------------
# 4. Генерация случайных параметров искажений
# -----------------------------------------------------------------------------
def sample_distortion_params(rng):
    """
    Генерирует все случайные величины, определяющие искажённое поле.
    Шум маски генерируется отдельно (в lg_intensity_distorted), т.к.
    зависит от размера сетки.

    Параметры:
        rng — np.random.Generator

    Возвращает:
        dist — словарь случайных величин
    """
    # --- 1. Вращение ---
    theta = rng.uniform(theta_min, theta_max)

    # --- 2. Масштаб ---
    s = rng.lognormal(np.log(m_s), sigma_s)
    s = np.clip(s, s_min, s_max)

    # --- 4. Общая интенсивность ---
    A = rng.lognormal(np.log(m_A), sigma_A)
    A = np.clip(A, A_min, A_max)

    # --- 6. Сдвиг центра ---
    dx = rng.normal(0.0, sigma_shift * w)
    dy = rng.normal(0.0, sigma_shift * w)

    return {
        'theta': theta,
        's': s,
        'A': A,
        'dx': dx,
        'dy': dy,
    }


# -----------------------------------------------------------------------------
# 5. Интенсивность возмущённого поля
# -----------------------------------------------------------------------------
def lg_intensity_distorted(r, phi, l, p, w, I0, dist, rng, dx_grid):
    """
    Профиль интенсивности ЛГ-моды со всеми случайными искажениями.

    Параметры:
        r, phi    — 2D-массивы полярных координат
        l, p      — индексы моды
        w, I0     — радиус пучка и нормировочная интенсивность
        dist      — словарь случайных величин (из sample_distortion_params)
        rng       — np.random.Generator (для шума маски)
        dx_grid   — шаг сетки, м (для перевода corr_len*w_s в пиксели)

    Возвращает:
        I — 2D-массив интенсивности
    """
    theta = dist['theta']
    s = dist['s']
    A = dist['A']
    dx = dist['dx']
    dy = dist['dy']

    # --- Сдвиг и поворот координат (для профиля пучка) ---
    x = r * np.cos(phi) - dx
    y = r * np.sin(phi) - dy
    r_s = np.sqrt(x**2 + y**2)
    phi_s = np.arctan2(y, x) - theta   # не используется в I (осесимметрична),
                                       # но нужен при суперпозиции мод

    # --- Масштабирование радиуса пучка ---
    w_s = w * s

    # --- Невозмущённая интенсивность ---
    I = lg_intensity(r_s, l, p, w_s, I0)

    # --- 3. Амплитудная маска (коррелированное случайное поле) ---
    noise = rng.normal(0.0, 1.0, size=r.shape)          # белый шум
    sigma_pix = (corr_len * w_s) / dx_grid              # ширина фильтра в пикселях
    smooth = gaussian_filter(noise, sigma=sigma_pix, mode='nearest')
    smooth = smooth / np.std(smooth) * sigma_mask       # нормировка к СКО
    M = 1.0 + smooth

    # --- Применение маски (амплитудная: I -> I*M^2) ---
    I = I * M**2

    # --- Общая интенсивность ---
    I = A * I

    return I


# -----------------------------------------------------------------------------
# 6. Интегрирование по апертурам детекторов
# -----------------------------------------------------------------------------
def integrate_detectors(I, X, Y, detectors, R_det, rng):
    """
    Интегрирует интенсивность I по апертуре каждого детектора
    на глобальной сетке (X, Y) и добавляет фоновую засветку.

    Параметры:
        I         — 2D-массив интенсивности (shape N x N)
        X, Y      — 2D-массивы координат (shape N x N), м
        detectors — массив [x_c, y_c, r_ap], x_c,y_c в единицах R_det, r_ap в м
        R_det     — радиус области детекторов, м
        rng       — np.random.Generator (для фона)

    Возвращает:
        S — 1D-массив принятых мощностей, порядок = порядок detectors
    """
    # --- Параметры интегрирования ---
    # (площадь пикселя берётся из глобальной сетки X, Y)
    # --------------------------------

    dx = X[0, 1] - X[0, 0]
    dy = Y[1, 0] - Y[0, 0]

    S = np.zeros(len(detectors))

    for k, (x_c, y_c, r_ap) in enumerate(detectors):
        xc = x_c * R_det
        yc = y_c * R_det

        # маска круга
        mask = (X - xc)**2 + (Y - yc)**2 <= r_ap**2

        # сигнал: интеграл I по апертуре
        S[k] = np.sum(I[mask]) * dx * dy

        # фон: b_k ~ Exp(lambda_b), lambda_b = 1/(alpha_bg * I0 * A_det)
        A_det = np.pi * r_ap**2
        b_bar = alpha_bg * I0 * A_det
        S[k] += rng.exponential(b_bar)

    return S


# =============================================================================
# ФОРМИРОВАНИЕ ОБУЧАЮЩЕЙ И КОНТРОЛЬНОЙ ВЫБОРОК
# =============================================================================

# Набор распознаваемых мод. В текущей модели интенсивность зависит от |l|,
# поэтому в базовом эксперименте используются неотрицательные l.
MODES = [(l_value, p_value)
         for l_value in range(l_max + 1)
         for p_value in range(p_max + 1)]

# Число реализаций для каждой пары (l, p).
SAMPLES_PER_MODE = 200

# Доля обучающей части и seed генератора случайных чисел.
TRAIN_FRACTION = 0.8
SEED = 42

# Число узлов сетки. Можно увеличить до 500 для более точного интегрирования.
GRID_SIZE = 300

# Имена выходных файлов.
DATASET_FILE = "lg_dataset.npz"


def generate_one_example(l_value, p_value, X, Y, r, phi, R_det,
                         dx_grid, rng, make_plot=False):
    """Генерирует один пример: массив мощностей Sk и метку (l, p)."""
    dist = sample_distortion_params(rng)
    intensity = lg_intensity_distorted(
        r, phi, l_value, p_value, w, I0, dist, rng, dx_grid
    )
    powers = integrate_detectors(intensity, X, Y, detectors, R_det, rng)

    if make_plot:
        plots.plot_profile(X, Y, intensity, detectors, R_det)

    return powers, (l_value, p_value)


def stratified_split(X, y, train_fraction, rng):
    """Делит данные 80/20 с сохранением пропорций классов."""
    train_indices = []
    test_indices = []

    for class_id in np.unique(y):
        class_indices = np.flatnonzero(y == class_id)
        rng.shuffle(class_indices)
        split_at = int(len(class_indices) * train_fraction)
        if len(class_indices) > 1:
            split_at = min(max(split_at, 1), len(class_indices) - 1)
        train_indices.extend(class_indices[:split_at])
        test_indices.extend(class_indices[split_at:])

    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (X[train_indices], y[train_indices],
            X[test_indices], y[test_indices])


def generate_dataset():
    """Создаёт выборку по всем MODES и сохраняет train/test в NPZ."""
    rng = np.random.default_rng(SEED)

    # Геометрия области приёма определяется максимальной модой набора.
    R = compute_R()
    R_det = R * R_margin

    N = GRID_SIZE
    dx_grid = 2 * R_det / (N - 1)
    X_grid, Y_grid, r_grid, phi_grid = build_grid(R_det, N)

    features = []
    labels = []

    total = len(MODES) * SAMPLES_PER_MODE
    print(f"Моды: {MODES}")
    print(f"Детекторов: {len(detectors)}")
    print(f"Примеров: {total} ({SAMPLES_PER_MODE} на каждую моду)")
    print(f"Seed: {SEED}")
    print("Генерация выборки...")

    for mode_index, (l_value, p_value) in enumerate(MODES, start=1):
        for sample_index in range(SAMPLES_PER_MODE):
            powers, label = generate_one_example(
                l_value, p_value,
                X_grid, Y_grid, r_grid, phi_grid,
                R_det, dx_grid, rng
            )
            features.append(powers)
            labels.append(label)

        print(f"  Мода (l={l_value}, p={p_value}) готова "
              f"({mode_index}/{len(MODES)})")

    X_data = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    # Кодируем пару (l, p) целым номером класса; соответствие сохраняем в файле.
    unique_modes = np.asarray(MODES, dtype=np.int64)
    y_data = np.asarray([
        np.flatnonzero(np.all(unique_modes == label, axis=1))[0]
        for label in labels
    ], dtype=np.int64)

    X_train, y_train, X_test, y_test = stratified_split(
        X_data, y_data, TRAIN_FRACTION, rng
    )

    np.savez_compressed(
        DATASET_FILE,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        modes=unique_modes,
        detectors=detectors,
        seed=np.asarray(SEED),
        train_fraction=np.asarray(TRAIN_FRACTION),
    )

    print("\nВыборки сформированы:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"Данные сохранены в: {DATASET_FILE}")
    print("Номер класса соответствует строке modes в сохранённом NPZ-файле.")

    return X_train, y_train, X_test, y_test, unique_modes


def main():
    generate_dataset()


if __name__ == "__main__":
    main()
