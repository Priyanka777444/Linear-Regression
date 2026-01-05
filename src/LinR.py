# Data
import numpy as np
import matplotlib.pyplot as plt

# input values create karo
n = 50  # 50 samples
X = np.random.randint(0, 100, size=n)  # random integers btn 0 to 1000 banayega

# sahi linear formula
y_true = 20 * X + 5000

# add krege noise for real world randomness
noise = np.random.randn(n) * 300

y = y_true + noise  # ab iska formula ho jayega 20*X + 5000 + noise

# shuru ml main by initilizing
m = 0.0
b = 0.0

# cost fun
y_pred = m * X + b  # predict ka formula
cost = (1 / n) * np.sum((y_pred - y) ** 2)  # MSE

# gradient descent jisme learning rate use krte h
lr = 0.0001  # learning rate
iterations = 1000


def train_linear_regression(X, y, learning_rate=0.0001, iterations=1000):
    global m, b  # m aur b ko update krne ke liye

    for i in range(iterations):

        # prediction
        y_pred = m * X + b

        # gradients
        dm = (2 / n) * np.sum((y_pred - y) * X)  # kitna slope glt h
        db = (2 / n) * np.sum(y_pred - y)        # kitna intercept glt h

        # parameters ko update kro
        m -= learning_rate * dm
        b -= learning_rate * db


# function ko call krna (training start)
train_linear_regression(X, y, lr, iterations)

# final parameters
print("Final slope (m):", m)
print("Final intercept (b):", b)

# final cost
y_pred = m * X + b
final_cost = (1 / n) * np.sum((y_pred - y) ** 2)
print("Final MSE:", final_cost)

# visualization dekho
plt.scatter(X, y)        # actual data
plt.plot(X, y_pred)     # regression line
plt.xlabel("X")
plt.ylabel("y")
plt.show()
