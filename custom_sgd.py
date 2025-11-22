# custom_sgd.py
import numpy as np

class CustomSGDRegressor:
    def __init__(self, lr=0.01, epochs=50, l2=0.0, adaptive=False, epsilon=1e-8):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.adaptive = adaptive
        self.epsilon = epsilon

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        g_acc = np.zeros(n_features)

        for _ in range(self.epochs):
            for i in range(n_samples):
                xi = X[i]
                pred = np.dot(xi, self.w)
                error = pred - y[i]
                grad = error * xi + self.l2 * self.w

                if self.adaptive:
                    g_acc += grad ** 2
                    lr_t = self.lr / (np.sqrt(g_acc) + self.epsilon)
                    self.w -= lr_t * grad
                else:
                    self.w -= self.lr * grad
        return self

    def predict(self, X):
        return X @ self.w
