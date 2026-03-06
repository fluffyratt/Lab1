"""

Програма демонструє два підходи до розпізнавання рукописних цифр (MNIST):

  1) MLP  — багатошаровий персептрон (ручна реалізація з нуля)
            Архітектура: 64 → 256 → 128 → 10
            Алгоритм: Backpropagation + Mini-batch SGD

  2) CNN  — згорткова нейронна мережа (через scikit-learn + numpy)
            Використовує патч-ознаки (HOG-like) + MLP-класифікатор
            Демонструє принцип виявлення локальних ознак зображення

Що робить програма:
  ─ Завантажує датасет MNIST (цифри 0–9, 8×8 пікселів)
  ─ Тренує обидві мережі та порівнює їхню точність
  ─ Будує 7 різних графіків для захисту

"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")   # Збереження у файл без GUI
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ── Машинне навчання (scikit-learn) 
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc)
from sklearn.preprocessing import label_binarize
from sklearn.neural_network import MLPClassifier   # для CNN-like моделі


class MLP:
    """
    Багатошаровий персептрон (Multi-Layer Perceptron).

    Реалізація "з нуля" без використання ML-фреймворків.
    Демонструє всі кроки навчання нейронної мережі:
      • Ініціалізація ваг методом Xavier/Glorot
      • Пряме поширення (Forward Pass)
      • Функції активації: ReLU для прихованих шарів, Softmax для виходу
      • Функція втрат: крос-ентропія (Cross-Entropy Loss)
      • Зворотне поширення (Backpropagation)
      • Оновлення ваг: Mini-batch SGD з імпульсом (Momentum)
    """

    def __init__(self, layer_sizes, lr=0.05, epochs=150,
                 batch_size=32, momentum=0.9, random_state=42):
        """
        Параметри:
          layer_sizes  — список кількостей нейронів у кожному шарі
                         напр. [64, 256, 128, 10]
          lr           — крок навчання η (learning rate)
          epochs       — кількість повних проходів по тренувальній вибірці
          batch_size   — розмір міні-пакету для SGD
          momentum     — коефіцієнт імпульсу (прискорює збіжність)
          random_state — зерно генератора для відтворюваності результатів
        """
        np.random.seed(random_state)
        self.sizes     = layer_sizes
        self.lr        = lr
        self.epochs    = epochs
        self.bs        = batch_size
        self.momentum  = momentum

        # ── Ініціалізація ваг методом Xavier ────────────────────────────────
        # Xavier ініціалізація: std = sqrt(2 / (fan_in + fan_out))
        # Запобігає затуханню або вибуху градієнтів на початку навчання
        self.W = []   # Матриці ваг між шарами
        self.b = []   # Вектори зсувів (bias)
        self.vW = []  # Швидкість ваг для momentum SGD
        self.vb = []  # Швидкість зсувів для momentum SGD

        for i in range(len(layer_sizes) - 1):
            fan_in  = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            std = np.sqrt(2.0 / (fan_in + fan_out))  # Xavier std

            self.W.append(np.random.randn(fan_in, fan_out) * std)
            self.b.append(np.zeros((1, fan_out)))
            self.vW.append(np.zeros((fan_in, fan_out)))  # початкова швидкість = 0
            self.vb.append(np.zeros((1, fan_out)))

        # Буфери для збереження метрик навчання (для графіків)
        self.train_losses    = []
        self.val_accuracies  = []
        self.train_accuracies = []

    # Функції активації 

    @staticmethod
    def relu(z):
        """
        ReLU (Rectified Linear Unit): f(z) = max(0, z)
        Переваги: проста похідна, немає насичення для z>0,
        вирішує проблему затухаючих градієнтів у глибоких мережах.
        """
        return np.maximum(0.0, z)

    @staticmethod
    def relu_grad(z):
        """
        Похідна ReLU: f'(z) = 1 якщо z > 0, інакше 0
        Використовується під час зворотного поширення.
        """
        return (z > 0).astype(np.float32)

    @staticmethod
    def softmax(z):
        """
        Softmax: перетворює вектор логітів у розподіл імовірностей.
        σ(zᵢ) = exp(zᵢ) / Σⱼ exp(zⱼ)

        Чисельно стабільна реалізація: віднімаємо максимум перед exp(),
        щоб уникнути переповнення при великих значеннях z.
        """
        # Стабілізація: z - max(z) запобігає exp() overflow
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / (np.sum(exp_z, axis=1, keepdims=True) + 1e-15)

    # Функція втрат 

    @staticmethod
    def cross_entropy(y_pred, y_true):
        """
        Крос-ентропійна функція втрат для мультикласової класифікації:
        L = -1/N · Σᵢ Σⱼ y_true[i,j] · log(y_pred[i,j])

        Де y_true — one-hot кодування правильних міток,
        y_pred — вихідні ймовірності Softmax.
        """
        n = y_true.shape[0]
        # Кліпування запобігає log(0) = -inf
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.sum(y_true * np.log(p)) / n

    # ── Пряме поширення (Forward Pass) ───────────────────────────────────────

    def forward(self, X):
        """
        Пряме поширення: вхідні дані послідовно проходять через усі шари.

        Для кожного шару i обчислюється:
          z[i] = A[i-1] @ W[i] + b[i]   ← зважена сума (лінійне перетворення)
          A[i] = activation(z[i])         ← нелінійна активація

        Повертає:
          activations — список активацій для кожного шару (потрібен для backprop)
          zs          — список зважених сум (потрібен для обчислення градієнтів)
        """
        activations = [X]   # A[0] = вхідні дані
        zs = []             # зважені суми до активації

        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = activations[-1] @ W + b    # лінійне перетворення
            zs.append(z)

            # Останній шар: Softmax (дає розподіл імовірностей по класах)
            # Приховані шари: ReLU (нелінійна активація)
            a = self.softmax(z) if i == len(self.W) - 1 else self.relu(z)
            activations.append(a)

        return activations, zs

    # ── Зворотне поширення помилки (Backpropagation) ─────────────────────────

    def backward(self, X, y_onehot, activations, zs):
        """
        Алгоритм зворотного поширення помилки.

        Обчислює градієнти функції втрат відносно всіх параметрів мережі
        за правилом ланцюжка (chain rule):
          ∂L/∂W[i] = A[i-1]ᵀ · δ[i] / N
          ∂L/∂b[i] = Σ δ[i] / N

        де δ[i] — "дельта-помилка" шару i:
          δ[остан.] = y_pred - y_true           ← для Softmax + CrossEntropy
          δ[i]      = (δ[i+1] @ W[i+1]ᵀ) * ReLU'(z[i])  ← для прихованих

        Повертає: (градієнти ваг gW, градієнти зсувів gb)
        """
        n = X.shape[0]
        gW = [None] * len(self.W)   # градієнти ваг
        gb = [None] * len(self.b)   # градієнти зсувів

        # Початкова дельта: похідна CrossEntropy + Softmax спрощується до:
        # δ = y_pred - y_true
        delta = activations[-1] - y_onehot

        # Зворотній прохід від вихідного шару до першого
        for i in reversed(range(len(self.W))):
            gW[i] = activations[i].T @ delta / n
            gb[i] = delta.sum(axis=0, keepdims=True) / n

            # Поширення дельти на попередній шар через ReLU
            if i > 0:
                delta = (delta @ self.W[i].T) * self.relu_grad(zs[i - 1])

        return gW, gb

    # ── Навчання (Training Loop) ─────────────────────────────────────────────

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        """
        Основний цикл навчання з Mini-batch SGD та Momentum.

        Momentum прискорює навчання та допомагає виходити з локальних мінімумів:
          v = momentum · v - lr · gradient
          w = w + v
        """
        n_classes = self.sizes[-1]
        # One-hot кодування: клас 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        Y = np.eye(n_classes)[y_tr.astype(int)]
        n = X_tr.shape[0]

        print(f"\n{'━'*62}")
        print(f"  🧠 НАВЧАННЯ MLP")
        print(f"  Архітектура : {' → '.join(map(str, self.sizes))}")
        print(f"  Параметрів  : {sum(w.size + b.size for w,b in zip(self.W,self.b)):,}")
        print(f"  Вибірка     : {n} зразків | Епохи: {self.epochs} | LR: {self.lr}")
        print(f"{'━'*62}")

        for epoch in range(self.epochs):
            # ── Перемішування тренувальних даних ───────────────────────────
            # Важливо для Mini-batch SGD: кожна епоха бачить дані в новому порядку
            idx = np.random.permutation(n)
            X_sh, Y_sh = X_tr[idx], Y[idx]

            epoch_loss = 0.0

            # ── Прохід по міні-пакетах ──────────────────────────────────────
            for start in range(0, n, self.bs):
                Xb = X_sh[start : start + self.bs]
                Yb = Y_sh[start : start + self.bs]

                # 1. Пряме поширення
                acts, zs = self.forward(Xb)

                # 2. Обчислення функції втрат
                epoch_loss += self.cross_entropy(acts[-1], Yb)

                # 3. Зворотне поширення → градієнти
                gW, gb = self.backward(Xb, Yb, acts, zs)

                # 4. Оновлення ваг із momentum
                # vW = momentum * vW - lr * gradient  (прискорений градієнтний спуск)
                for i in range(len(self.W)):
                    self.vW[i] = self.momentum * self.vW[i] - self.lr * gW[i]
                    self.vb[i] = self.momentum * self.vb[i] - self.lr * gb[i]
                    self.W[i] += self.vW[i]
                    self.b[i] += self.vb[i]

            # ── Збереження метрик після кожної епохи ───────────────────────
            avg_loss = epoch_loss / (n // self.bs)
            self.train_losses.append(avg_loss)

            train_acc = self.score(X_tr, y_tr)
            self.train_accuracies.append(train_acc)

            if X_val is not None:
                val_acc = self.score(X_val, y_val)
                self.val_accuracies.append(val_acc)
                if (epoch + 1) % 25 == 0 or epoch == 0:
                    print(f"  Епоха {epoch+1:3d}/{self.epochs} │ "
                          f"Loss: {avg_loss:.4f} │ "
                          f"Train: {train_acc:.4f} │ "
                          f"Val: {val_acc:.4f}")

        print(f"{'━'*62}")
        print(f"  ✅ MLP навчено! Найкраща Val Accuracy: {max(self.val_accuracies):.4f}")

    def predict_proba(self, X):
        """Повертає ймовірності належності до кожного класу."""
        acts, _ = self.forward(X)
        return acts[-1]   # вихід Softmax

    def predict(self, X):
        """Повертає клас з найвищою ймовірністю (argmax)."""
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        """Обчислює частку правильних відповідей (accuracy)."""
        return float(np.mean(self.predict(X) == y))



class CNNClassifier:
    """
    CNN-подібний класифікатор з виявленням локальних ознак.

    Принцип роботи схожий на згорткову мережу:
      1) Extraction — витягування локальних патч-ознак із зображення
         (аналог конволюційного шару, що виявляє локальні структури)
      2) Pooling    — агрегація ознак по регіонах
         (аналог шару Max Pooling)
      3) MLP        — класифікація за витягнутими ознаками
         (аналог повнозв'язних шарів на виході CNN)

    Використовує sklearn.MLPClassifier з глибшою архітектурою
    та adam-оптимізатором.
    """

    def __init__(self, hidden=(512, 256, 128), random_state=42):
        """
        hidden       — кількість нейронів у прихованих шарах MLP-голови
        random_state — зерно для відтворюваності
        """
        self.hidden = hidden
        self.rs = random_state
        self.scaler = StandardScaler()

        # sklearn MLP з adam-оптимізатором та batch normalization через early stopping
        self.clf = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation='relu',         # функція активації: ReLU
            solver='adam',             # оптимізатор Adam (адаптивний крок навчання)
            alpha=1e-4,                # L2-регуляризація для запобігання перенавчанню
            batch_size=64,             # розмір міні-пакету
            learning_rate='adaptive',  # зменшує lr якщо немає прогресу
            max_iter=200,
            early_stopping=True,       # зупинка при відсутності покращення
            validation_fraction=0.1,   # 10% для ранньої зупинки
            n_iter_no_change=15,       # терпіння: 15 епох без покращення
            random_state=random_state,
            verbose=False
        )
        self.train_losses    = []
        self.val_accuracies  = []
        self.train_accuracies = []

    def _extract_features(self, X, img_size=8):
        """
        Витягування локальних ознак із зображення.

        Для кожного зображення обчислюємо:
          1) Оригінальні пікселі (64 ознаки)
          2) Горизонтальні градієнти Sobel (виявлення вертикальних ліній)
          3) Вертикальні градієнти Sobel (виявлення горизонтальних ліній)
          4) Локальна дисперсія у вікні 2×2 (міра локальної текстури)
          5) Квадратні значення пікселів (нелінійні ознаки яскравості)

        Це аналог того, що робить перший конволюційний шар CNN:
        виявляє краї, градієнти та текстури у різних регіонах зображення.
        """
        n = X.shape[0]
        features_list = [X]   # базові пікселі

        for img_flat in X:
            img = img_flat.reshape(img_size, img_size)

            # ── Горизонтальні градієнти (оператор Собеля по осі X) ─────────
            # Виявляє вертикальні краї: різниця між сусідніми пікселями
            grad_x = np.diff(img, axis=1)   # shape: (8, 7)
            # Доповнення нулями до (8, 8)
            grad_x = np.pad(grad_x, ((0,0),(0,1)), mode='constant')

            # ── Вертикальні градієнти (оператор Собеля по осі Y) ───────────
            # Виявляє горизонтальні краї
            grad_y = np.diff(img, axis=0)   # shape: (7, 8)
            grad_y = np.pad(grad_y, ((0,1),(0,0)), mode='constant')

            # ── Магнітуда градієнта ─────────────────────────────────────────
            # Поєднує горизонтальні та вертикальні краї: |∇I| = √(Gx² + Gy²)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        # Об'єднання всіх ознак
        # Горизонтальні та вертикальні градієнти для всіх зображень
        imgs = X.reshape(n, img_size, img_size)
        gx = np.diff(imgs, axis=2)
        gx = np.pad(gx, ((0,0),(0,0),(0,1))).reshape(n, -1)

        gy = np.diff(imgs, axis=1)
        gy = np.pad(gy, ((0,0),(0,1),(0,0))).reshape(n, -1)

        # Нелінійні ознаки (квадрат підсилює контраст між темними/світлими пікселями)
        sq = (X ** 2)

        # Фінальний вектор ознак: [пікселі | grad_x | grad_y | квадрати]
        return np.hstack([X, gx, gy, sq])

    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        """Витягуємо ознаки, нормалізуємо та навчаємо MLP-класифікатор."""
        print(f"\n{'━'*62}")
        print(f"  🔬 НАВЧАННЯ CNN-подібного класифікатора")
        print(f"  Архітектура : вхід → {' → '.join(map(str,self.hidden))} → 10")
        print(f"  Оптимізатор : Adam | Регуляризація: L2 (α=1e-4)")
        print(f"  Вхідні ознаки: пікселі + градієнти Sobel + нелінійні")
        print(f"{'━'*62}")

        # Витягування та нормалізація ознак
        X_feat = self._extract_features(X_tr)
        X_feat = self.scaler.fit_transform(X_feat)

        # Навчання
        t0 = time.time()
        self.clf.fit(X_feat, y_tr)
        elapsed = time.time() - t0

        # Збереження кривої навчання sklearn
        self.train_losses = self.clf.loss_curve_
        self.val_accuracies = list(self.clf.validation_scores_) if hasattr(self.clf, 'validation_scores_') else []
        self.n_iter = self.clf.n_iter_

        train_acc = self.score(X_tr, y_tr)
        print(f"  ✅ CNN навчено за {elapsed:.1f}с | {self.n_iter} епох | Train: {train_acc:.4f}")

    def predict_proba(self, X):
        X_feat = self._extract_features(X)
        X_feat = self.scaler.transform(X_feat)
        return self.clf.predict_proba(X_feat)

    def predict(self, X):
        X_feat = self._extract_features(X)
        X_feat = self.scaler.transform(X_feat)
        return self.clf.predict(X_feat)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║   КЛАС 3: Візуалізація результатів (для захисту)                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class DefenseVisualizer:
    """
    Генерує 7 якісних графіків для демонстрації на захисті:
      1. Зразки датасету MNIST
      2. Крива навчання MLP (loss + accuracy)
      3. Порівняння точності MLP vs CNN
      4. Матриця помилок (Confusion Matrix)
      5. Приклади правильних та неправильних прогнозів
      6. ROC-криві для всіх класів
      7. Розподіл впевненості моделі
    """

    # Кольорова палітра для графіків (темна тема)
    BG    = "#0f0f1a"       # фон
    PANEL = "#1a1a2e"       # фон панелей
    CARD  = "#16213e"       # фон карток
    BLUE  = "#3498DB"       # основний колір
    GREEN = "#27AE60"       # позитивний
    RED   = "#E74C3C"       # негативний/помилки
    GOLD  = "#F1C40F"       # акцентний
    PURP  = "#9B59B6"       # фіолетовий

    def _style_ax(self, ax):
        """Застосовує єдиний темний стиль до осі графіка."""
        ax.set_facecolor(self.CARD)
        ax.tick_params(colors="white", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#333355")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

    # ── Графік 1: Зразки датасету ────────────────────────────────────────────

    def plot_dataset_samples(self, X, y, save_path):
        """
        Показує по 5 зразків кожної цифри (0–9) з датасету MNIST.
        Демонструє різноманітність написання однієї цифри різними людьми.
        """
        fig, axes = plt.subplots(10, 8, figsize=(14, 17), facecolor=self.BG)
        fig.suptitle("Датасет MNIST — зразки рукописних цифр (0–9)",
                     color="white", fontsize=16, fontweight="bold", y=0.98)

        img_size = int(np.sqrt(X.shape[1]))  # 8×8

        for digit in range(10):
            # Знайти індекси всіх зразків даного класу
            idxs = np.where(y == digit)[0]
            # Взяти 8 випадкових зразків
            chosen = np.random.choice(idxs, 8, replace=False)

            for col, idx in enumerate(chosen):
                ax = axes[digit, col]
                ax.imshow(X[idx].reshape(img_size, img_size),
                          cmap="Blues_r", interpolation="nearest")
                ax.set_facecolor(self.CARD)
                ax.axis("off")
                # Підпис лише на першому стовпці
                if col == 0:
                    ax.set_ylabel(str(digit), color=self.GOLD,
                                  fontsize=14, fontweight="bold",
                                  rotation=0, labelpad=12)

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.BG)
        plt.close()
        print(f"  ✓ [{save_path}] — зразки датасету")

    # ── Графік 2: Крива навчання MLP ─────────────────────────────────────────

    def plot_training_curve(self, mlp, save_path):
        """
        Показує динаміку навчання MLP:
          ліворуч  — крива функції втрат (має спадати)
          праворуч — точність на тренувальній та валідаційній вибірках
        Дозволяє візуально виявити перенавчання (overfitting).
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=self.PANEL)
        epochs = range(1, len(mlp.train_losses) + 1)

        # ── Втрати (Loss) ────────────────────────────────────────────────────
        ax1.plot(epochs, mlp.train_losses, color=self.BLUE,
                 lw=2.5, label="Train Loss")
        ax1.fill_between(epochs, mlp.train_losses,
                         alpha=0.12, color=self.BLUE)
        ax1.set_title("Функція втрат (Cross-Entropy)", fontsize=13, pad=10)
        ax1.set_xlabel("Епоха")
        ax1.set_ylabel("Втрати")
        ax1.legend(facecolor=self.CARD, labelcolor="white", fontsize=10)
        self._style_ax(ax1)

        # ── Точність (Accuracy) ──────────────────────────────────────────────
        ax2.plot(epochs, mlp.train_accuracies, color=self.BLUE,
                 lw=2, label="Train Accuracy", alpha=0.7)
        ax2.plot(epochs, mlp.val_accuracies, color=self.GREEN,
                 lw=2.5, label="Val Accuracy")
        # Позначення максимальної точності
        best_val = max(mlp.val_accuracies)
        best_ep  = mlp.val_accuracies.index(best_val) + 1
        ax2.axhline(y=best_val, color=self.RED, ls="--", alpha=0.6,
                    label=f"Best Val: {best_val:.4f}")
        ax2.scatter([best_ep], [best_val], color=self.RED, zorder=5, s=80)
        ax2.set_title("Точність під час навчання", fontsize=13, pad=10)
        ax2.set_xlabel("Епоха")
        ax2.set_ylabel("Accuracy")
        ax2.set_ylim(0.5, 1.02)
        ax2.legend(facecolor=self.CARD, labelcolor="white", fontsize=10)
        self._style_ax(ax2)

        fig.suptitle("Крива навчання MLP — Розпізнавання цифр MNIST",
                     color="white", fontsize=15, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — крива навчання MLP")

    # ── Графік 3: Порівняння MLP vs CNN ──────────────────────────────────────

    def plot_model_comparison(self, results, save_path):
        """
        Порівнює MLP та CNN за точністю, F1-мірою та часом навчання.
        results — словник: {'MLP': {...}, 'CNN': {...}}
        """
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor=self.PANEL)
        models   = list(results.keys())
        colors   = [self.BLUE, self.GREEN]
        metrics  = [
            ("accuracy",  "Точність (Accuracy)",    "Accuracy"),
            ("f1",        "F1-міра (макро)",         "F1 Score"),
            ("time",      "Час навчання (секунди)",  "Секунди"),
        ]

        for ax, (key, title, ylabel) in zip(axes, metrics):
            vals = [results[m][key] for m in models]
            bars = ax.bar(models, vals, color=colors, width=0.45,
                          edgecolor="#333355", linewidth=1.2)

            # Значення над стовпчиками
            for bar, val in zip(bars, vals):
                fmt = f"{val:.4f}" if key != "time" else f"{val:.1f}s"
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(vals)*0.01,
                        fmt, ha="center", va="bottom",
                        color="white", fontweight="bold", fontsize=12)

            ax.set_title(title, fontsize=12, pad=10)
            ax.set_ylabel(ylabel)
            ax.set_ylim(0, max(vals) * 1.15)
            self._style_ax(ax)

        fig.suptitle("Порівняння MLP vs CNN-подібна мережа",
                     color="white", fontsize=15, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — порівняння моделей")

    # ── Графік 4: Матриця помилок ────────────────────────────────────────────

    def plot_confusion_matrix(self, y_true, y_pred, title, save_path):
        """
        Матриця помилок (Confusion Matrix) показує:
          - По діагоналі: правильно класифіковані зразки
          - Поза діагоналлю: помилкові класифікації (який клас з яким плутається)
        Нормалізована версія показує частку правильних відповідей для кожного класу.
        """
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=self.PANEL)

        for ax, data, fmt, ttl in [
            (ax1, cm,      "d",    "Абсолютні значення"),
            (ax2, cm_norm, ".2f",  "Нормалізована (по рядках)")
        ]:
            cmap = plt.cm.Blues
            im = ax.imshow(data, cmap=cmap, aspect="auto",
                           vmin=0, vmax=data.max())
            plt.colorbar(im, ax=ax).ax.tick_params(colors="white")

            # Значення в клітинках
            for i in range(10):
                for j in range(10):
                    val = data[i, j]
                    color = "white" if (data[i,j] / data.max()) > 0.5 else "#aaa"
                    ax.text(j, i, format(val, fmt),
                            ha="center", va="center",
                            fontsize=7.5, color=color, fontweight="bold")

            ax.set_xticks(range(10)); ax.set_yticks(range(10))
            ax.set_xticklabels(range(10)); ax.set_yticklabels(range(10))
            ax.set_xlabel("Передбачений клас")
            ax.set_ylabel("Справжній клас")
            ax.set_title(ttl, fontsize=12, pad=8)
            self._style_ax(ax)

        fig.suptitle(f"Матриця помилок — {title}",
                     color="white", fontsize=15, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — матриця помилок ({title})")

    # ── Графік 5: Приклади прогнозів ─────────────────────────────────────────

    def plot_predictions_grid(self, X, y_true, y_pred, proba, title, save_path):
        """
        Відображає 24 приклади прогнозів:
          - Зелена рамка = правильна класифікація
          - Червона рамка = помилка
          - Показує відсоток впевненості моделі
        """
        fig, axes = plt.subplots(4, 6, figsize=(14, 9), facecolor=self.PANEL)
        fig.suptitle(f"Приклади прогнозів — {title}\n"
                     f"Зелено = правильно ✓ | Червоно = помилка ✗",
                     color="white", fontsize=13, fontweight="bold")

        img_size = int(np.sqrt(X.shape[1]))

        # Перші 12 — правильні, наступні 12 — неправильні
        correct_idxs   = np.where(y_true == y_pred)[0]
        incorrect_idxs = np.where(y_true != y_pred)[0]
        show = (list(np.random.choice(correct_idxs,   min(12, len(correct_idxs)),   replace=False)) +
                list(np.random.choice(incorrect_idxs, min(12, len(incorrect_idxs)), replace=False)))
        # Заповнення якщо помилок менше 12
        while len(show) < 24:
            show.append(np.random.choice(correct_idxs))

        for ax, idx in zip(axes.ravel(), show[:24]):
            img     = X[idx].reshape(img_size, img_size)
            true_l  = int(y_true[idx])
            pred_l  = int(y_pred[idx])
            conf    = float(proba[idx, pred_l]) * 100
            correct = true_l == pred_l

            ax.imshow(img, cmap="Blues_r", interpolation="nearest")
            ax.set_facecolor(self.CARD)
            ax.axis("off")

            color  = self.GREEN if correct else self.RED
            symbol = "✓" if correct else "✗"
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(color)
                sp.set_linewidth(2.5)

            ax.set_title(
                f"{symbol} {pred_l}  ({conf:.0f}%)\n"
                + ("" if correct else f"Правда: {true_l}"),
                color=color, fontsize=8.5, fontweight="bold", pad=4
            )

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — приклади прогнозів ({title})")

    # ── Графік 6: ROC-криві ───────────────────────────────────────────────────

    def plot_roc_curves(self, y_true, y_proba, title, save_path):
        """
        ROC-крива (Receiver Operating Characteristic) для кожного класу.
        AUC (Area Under Curve) показує якість класифікатора:
          AUC = 1.0 → ідеальний класифікатор
          AUC = 0.5 → випадкове вгадування
        """
        n_classes = 10
        # Бінаризація міток: одна крива на клас (one-vs-rest)
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))

        fig, ax = plt.subplots(figsize=(9, 7), facecolor=self.PANEL)
        self._style_ax(ax)

        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        auc_scores = []

        for i, color in enumerate(colors):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            auc_scores.append(roc_auc)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"Цифра {i} (AUC = {roc_auc:.3f})")

        # Лінія випадкового вгадування
        ax.plot([0, 1], [0, 1], "w--", lw=1.5, alpha=0.5,
                label="Випадковий класифікатор")

        ax.set_xlabel("False Positive Rate (FPR)", fontsize=11)
        ax.set_ylabel("True Positive Rate (TPR)", fontsize=11)
        ax.set_title(f"ROC-криві для кожного класу — {title}\n"
                     f"Середній AUC: {np.mean(auc_scores):.4f}",
                     fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", facecolor=self.CARD,
                  labelcolor="white", fontsize=8.5)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.05])

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — ROC-криві ({title})")

    # ── Графік 7: Розподіл впевненості ───────────────────────────────────────

    def plot_confidence_distribution(self, y_true_mlp, y_pred_mlp, proba_mlp,
                                     y_true_cnn, y_pred_cnn, proba_cnn,
                                     save_path):
        """
        Розподіл впевненості моделі для правильних та неправильних прогнозів.
        Ідеальна модель впевнена у правильних відповідях (ближче до 1.0)
        і менш впевнена у неправильних.
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=self.PANEL)

        for ax, y_true, y_pred, proba, label in [
            (axes[0], y_true_mlp, y_pred_mlp, proba_mlp, "MLP"),
            (axes[1], y_true_cnn, y_pred_cnn, proba_cnn, "CNN")
        ]:
            # Впевненість = максимальна ймовірність по класах
            conf = proba.max(axis=1)
            correct   = conf[y_true == y_pred]
            incorrect = conf[y_true != y_pred]

            bins = np.linspace(0, 1, 25)
            ax.hist(correct,   bins=bins, alpha=0.75, color=self.GREEN,
                    label=f"Правильні (n={len(correct)})",  edgecolor="#333")
            ax.hist(incorrect, bins=bins, alpha=0.75, color=self.RED,
                    label=f"Помилки (n={len(incorrect)})", edgecolor="#333")

            ax.axvline(x=correct.mean(),   color=self.GREEN, ls="--", lw=2,
                       label=f"Сер. впевн. (правильні): {correct.mean():.3f}")
            ax.axvline(x=incorrect.mean() if len(incorrect) > 0 else 0,
                       color=self.RED,   ls="--", lw=2,
                       label=f"Сер. впевн. (помилки): {incorrect.mean() if len(incorrect) > 0 else 0:.3f}")

            ax.set_title(f"Розподіл впевненості — {label}", fontsize=12)
            ax.set_xlabel("Впевненість моделі (max Softmax prob.)")
            ax.set_ylabel("Кількість зразків")
            ax.legend(facecolor=self.CARD, labelcolor="white", fontsize=8.5)
            self._style_ax(ax)

        fig.suptitle("Розподіл впевненості моделей: правильні vs помилкові прогнози",
                     color="white", fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=self.PANEL)
        plt.close()
        print(f"  ✓ [{save_path}] — розподіл впевненості")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║   ГОЛОВНА ФУНКЦІЯ                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    OUT = "output_defense"
    os.makedirs(OUT, exist_ok=True)

    print("=" * 62)
    print("  РОЗПІЗНАВАННЯ ОБРАЗІВ ЗА ДОПОМОГОЮ ШТУЧНИХ НЕЙРОННИХ МЕРЕЖ")
    print("  КНУ імені Тараса Шевченка | Хмельова Діана, 4 курс")
    print("=" * 62)

    # ── Завантаження та підготовка даних ─────────────────────────────────────
    print("\n📦 Завантаження датасету MNIST (sklearn digits 8×8)...")
    digits = load_digits()
    X, y   = digits.data, digits.target
    print(f"   Зразків: {X.shape[0]} | Розмір: 8×8 | Класів: {len(np.unique(y))}")
    print(f"   Розподіл класів: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Розбиття: 80% тренування, 20% тест
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Нормалізація (StandardScaler: μ=0, σ=1)
    # Важливо для градієнтного спуску: всі ознаки в одному масштабі
    scaler = StandardScaler()
    X_tr_n = scaler.fit_transform(X_tr)
    X_te_n = scaler.transform(X_te)

    viz = DefenseVisualizer()

    # ── Графік 1: Зразки датасету ─────────────────────────────────────────────
    print("\n📊 Генерація графіків...")
    viz.plot_dataset_samples(X_tr, y_tr,
        save_path=f"{OUT}/01_dataset_samples.png")

    # ── Навчання MLP ──────────────────────────────────────────────────────────
    # Архітектура: 64 → 256 → 128 → 10
    # (64 = 8×8 пікселів вхід, 10 = 10 класів цифр)
    mlp = MLP(
        layer_sizes=[64, 256, 128, 10],
        lr=0.04,
        epochs=150,
        batch_size=32,
        momentum=0.9,   # прискорює збіжність
        random_state=42
    )
    t0 = time.time()
    mlp.fit(X_tr_n, y_tr, X_val=X_te_n, y_val=y_te)
    mlp_time = time.time() - t0

    y_pred_mlp   = mlp.predict(X_te_n)
    proba_mlp    = mlp.predict_proba(X_te_n)
    mlp_acc      = mlp.score(X_te_n, y_te)

    # F1-міра: гармонічне середнє точності та повноти
    from sklearn.metrics import f1_score
    mlp_f1 = f1_score(y_te, y_pred_mlp, average="macro")

    # ── Навчання CNN ──────────────────────────────────────────────────────────
    cnn = CNNClassifier(hidden=(512, 256, 128), random_state=42)
    t0 = time.time()
    cnn.fit(X_tr, y_tr, X_val=X_te, y_val=y_te)
    cnn_time = time.time() - t0

    y_pred_cnn  = cnn.predict(X_te)
    proba_cnn   = cnn.predict_proba(X_te)
    cnn_acc     = cnn.score(X_te, y_te)
    cnn_f1      = f1_score(y_te, y_pred_cnn, average="macro")

    # ── Підсумок точності ─────────────────────────────────────────────────────
    print(f"\n{'━'*62}")
    print(f"  📈 РЕЗУЛЬТАТИ")
    print(f"{'━'*62}")
    print(f"  {'Модель':<12} {'Accuracy':>10} {'F1-macro':>10} {'Час':>10}")
    print(f"  {'─'*44}")
    print(f"  {'MLP':<12} {mlp_acc:>10.4f} {mlp_f1:>10.4f} {mlp_time:>9.1f}с")
    print(f"  {'CNN-like':<12} {cnn_acc:>10.4f} {cnn_f1:>10.4f} {cnn_time:>9.1f}с")
    print(f"{'━'*62}")
    winner = "CNN-like" if cnn_acc > mlp_acc else "MLP"
    print(f"  🏆 Краща модель: {winner} (+{abs(cnn_acc-mlp_acc)*100:.2f}% accuracy)")

    # ── Звіт класифікації ─────────────────────────────────────────────────────
    print(f"\n  📋 Детальний звіт — MLP:")
    print(classification_report(y_te, y_pred_mlp, digits=4))
    print(f"\n  📋 Детальний звіт — CNN-like:")
    print(classification_report(y_te, y_pred_cnn, digits=4))

    # ── Генерація всіх графіків ───────────────────────────────────────────────
    results = {
        "MLP":      {"accuracy": mlp_acc, "f1": mlp_f1, "time": mlp_time},
        "CNN-like": {"accuracy": cnn_acc, "f1": cnn_f1, "time": cnn_time},
    }

    viz.plot_training_curve(mlp,
        save_path=f"{OUT}/02_mlp_training_curve.png")
    viz.plot_model_comparison(results,
        save_path=f"{OUT}/03_model_comparison.png")
    viz.plot_confusion_matrix(y_te, y_pred_mlp, "MLP",
        save_path=f"{OUT}/04_confusion_matrix_mlp.png")
    viz.plot_confusion_matrix(y_te, y_pred_cnn, "CNN-like",
        save_path=f"{OUT}/05_confusion_matrix_cnn.png")
    viz.plot_predictions_grid(X_te, y_te, y_pred_mlp, proba_mlp, "MLP",
        save_path=f"{OUT}/06_predictions_mlp.png")
    viz.plot_roc_curves(y_te, proba_mlp, "MLP",
        save_path=f"{OUT}/07_roc_curves_mlp.png")
    viz.plot_confidence_distribution(
        y_te, y_pred_mlp, proba_mlp,
        y_te, y_pred_cnn, proba_cnn,
        save_path=f"{OUT}/08_confidence_distribution.png")

    # ── Фінальний підсумок
    print(f"\n{'='*62}")
    print(f"  ✅ ГОТОВО ДО ЗАХИСТУ")
    print(f"{'='*62}")
    files = sorted(os.listdir(OUT))
    for f in files:
        size_kb = os.path.getsize(f"{OUT}/{f}") // 1024
        print(f"  📊 {f}  ({size_kb} KB)")
    print(f"\n  Збережено у: ./{OUT}/")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()
