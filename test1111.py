import numpy as np

def grad_U(x, y, z):

    f1 = x + 3 * y ** 2 - z - 0.12
    f2 = 3 * x ** 2 + y + z ** 2 - 4.2
    f3 = 4 * x + y - z ** 2 - 3.2

    dU_dx = 2 * f1 * (1) + 2 * f2 * (6 * x) + 2 * f3 * (4)

    dU_dy = 2 * f1 * (6 * y) + 2 * f2 * (1) + 2 * f3 * (1)

    dU_dz = 2 * f1 * (-1) + 2 * f2 * (2 * z) + 2 * f3 * (-2 * z)

    return np.array([dU_dx, dU_dy, dU_dz])


x, y, z = 0.0, 0.0, 0.0
lam = 1e-6
eps = 1e-5

print("Обчислення ітерацій")

for k in range(1, 10):
    g = grad_U(x, y, z)

    x = x - lam * g[0]
    y = y - lam * g[1]
    z = z - lam * g[2]

    print(f"Ітерація {k}:")

    print(f"   x = {x:.3e}")
    print(f"   y = {y:.3e}")
    print(f"   z = {z:.3e}")

    max_grad = np.max(np.abs(g))
    print(f"   max(|grad|) = {max_grad:.3f}")
    print("-" * 30)


lam = 0.01
iteration_count = 9

while True:
    iteration_count += 1
    g = grad_U(x, y, z)

    if np.linalg.norm(g) < eps:
        break

    x = x - lam * g[0]
    y = y - lam * g[1]
    z = z - lam * g[2]

    if iteration_count > 100000:
        print("Ліміт ітерацій!")
        break

print(f"Знайдено розв'язок на ітерації {iteration_count}")
print(f"x = {x:.4f}  (Має бути 1.0)")
print(f"y = {y:.4f}  (Має бути 0.2)")
print(f"z = {z:.4f}  (Має бути 1.0)")

# Перевірка
check1 = x + 3 * y ** 2 - z - 0.12
print(f"Похибка рівняння 1: {abs(check1):.9f}")