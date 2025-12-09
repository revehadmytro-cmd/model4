import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# СИНГУЛЯРНО ЗБУРЕНА ЗАДАЧА:
#   eps * y'(t) + y(t) = t,   t in [0, 1],  y(0) = 0.
#   => y'(t) = (t - y) / eps
# ============================================================

eps = 1e-2   # параметр ε (можеш міняти: 1e-1, 1e-2, 1e-3 ...)

def f(t: float, y: float) -> float:
    """Права частина: y' = f(t, y)."""
    return (t - y) / eps

def y_exact(t: np.ndarray) -> np.ndarray:
    """Точний розв'язок: y(t) = t - eps + eps * exp(-t/eps)."""
    return t - eps + eps * np.exp(-t / eps)

# ============================================================
# ЯРК21 (Runge–Kutta 2-го порядку) — для стартових кроків
# ============================================================

def rk2_step(t: float, y: float, h: float) -> float:
    """
    ЯРК21 (метод трапецій / Гойна):
        k1 = f(t_n, y_n)
        k2 = f(t_n + h, y_n + h k1)
        y_{n+1} = y_n + h/2 (k1 + k2)
    """
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + 0.5 * h * (k1 + k2)

# ============================================================
# НА3 — неявний метод Адамса–Мултона 3-го порядку
#
# Загальна форма:
#   y_{n+1} = y_n + h/12 * (5 f_{n+1} + 8 f_n - f_{n-1})
#
# Для неявності використовуємо ітерації Ньютона.
# ============================================================

def am3_step(t_nm1: float, y_nm1: float,
             t_n: float,   y_n: float,
             h: float) -> float:
    """
    Один крок НА3:
        y_{n+1} - y_n = h/12 * (5 f_{n+1} + 8 f_n - f_{n-1})
    Для f(t,y) = (t - y)/eps маємо df/dy = -1/eps => dF/dy відоме явно.
    """

    t_np1 = t_n + h

    # Предиктор (початкове наближення) — один крок RK2 від (t_n, y_n).
    y_pred = rk2_step(t_n, y_n, h)
    y_next = y_pred

    for _ in range(10):  # 10 ітерацій Ньютона більш ніж достатньо
        F  = y_next - y_n - h/12.0 * (
            5.0 * f(t_np1, y_next) + 8.0 * f(t_n, y_n) - f(t_nm1, y_nm1)
        )
        # dF/dy_next:
        # 1 - h/12 * 5 * df/dy, а df/dy = -1/eps
        dF = 1.0 - h/12.0 * 5.0 * (-1.0 / eps)
        y_next = y_next - F / dF

    return y_next

# ============================================================
# ЧИСЕЛЬНЕ РОЗВ'ЯЗАННЯ НА [0, 1]
# ============================================================

t0, T = 0.0, 1.0
N  = 200             # кількість кроків
h  = (T - t0) / N

# Початкові значення
t_vals = [t0]
y_vals = [0.0]       # y(0) = 0

# Перші два кроки — методом ЯРК21
t1 = t0 + h
y1 = rk2_step(t0, y_vals[0], h)

t2 = t1 + h
y2 = rk2_step(t1, y1, h)

t_vals.extend([t1, t2])
y_vals.extend([y1, y2])

# Далі використовуємо НА3
t_nm1, y_nm1 = t1, y1
t_n,   y_n   = t2, y2

t = t2
while t < T - 1e-12:
    y_next = am3_step(t_nm1, y_nm1, t_n, y_n, h)
    t_next = t + h

    t_vals.append(t_next)
    y_vals.append(y_next)

    # зсуваємо індекси
    t_nm1, y_nm1 = t_n, y_n
    t_n,   y_n   = t_next, y_next
    t = t_next

t_vals = np.array(t_vals)
y_vals = np.array(y_vals)

# ============================================================
# АНАЛІЗ ПОХИБКИ
# ============================================================

y_true = y_exact(t_vals)
err = np.abs(y_vals - y_true)
print("eps =", eps)
print("h   =", h)
print("max|error| =", np.max(err))

# ============================================================
# ГРАФІКИ
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(t_vals, y_true, label="Точний розв'язок", linewidth=2)
plt.plot(t_vals, y_vals, "--", label="Чисельний (ЯРК21 + НА3)")
plt.xlabel("t")
plt.ylabel("y(t)")
plt.title("Сингулярно збурена задача eps y' + y = t")
plt.grid(True)
plt.legend()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(t_vals, err)
plt.xlabel("t")
plt.ylabel("|error|")
plt.title("Абсолютна похибка")
plt.grid(True)
plt.show()