import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from sklearn.linear_model import (LinearRegression, LogisticRegression, PoissonRegressor)
from sklearn.neighbors import(KNeighborsClassifier, KNeighborsRegressor)
from sklearn.metrics import(accuracy_score, r2_score, matthews_corrcoef, precision_score, recall_score, f1_score, classification_report)

DATA_DIR = Path(os.environ.get("MNIST_DIR", Path(__file__).resolve().parent / "data"))

def load_mnist(path, kind):
    labels_path = os.path.join(path, "%s-labels.idx1-ubyte" % kind)
    images_path = os.path.join(path, "%s-images.idx3-ubyte" % kind)

    with open(labels_path, "rb") as lbpath:
        lbpath.read(8)
        buffer = lbpath.read()
        labels = np.frombuffer(buffer, dtype = np.uint8)
    with open(images_path, "rb") as imgpath:
        imgpath.read(16)
        buffer = imgpath.read()
        images = np.frombuffer(buffer, dtype = np.uint8).reshape(len(labels), 28 * 28).astype(np.float64)

    return images, labels

def down_sampling(images: np.ndarray, numPartH: int = 14, numPartW: int = 14, newPixel = "mean") -> np.ndarray:
    if newPixel not in ("mean", "max"): return images
    if images.ndim != 2: return images
    if images.shape[1] != 28 * 28: return images

    # divH, remH = 28 // numPartH, 28 % numPartH
    # divW, remW = 28 // numPartW, 28 % numPartW
    divH, remH = divmod(28, numPartH)
    divW, remW = divmod(28, numPartW)
    newImages = np.empty((images.shape[0], numPartH * numPartW), dtype = np.float64)
    for cnt in range(images.shape[0]):
        for i in range(numPartH):
            newH = divH + 1 if i < remH else divH
            offsetI = divH * i + min(i, remH)
            for j in range(numPartW):
                newW = divW + 1 if j < remW else divW
                offsetJ = divW * j + min(j, remW)
                
                # offsetI * 28 + offsetJ
                pixel = 0
                for idx in range(newH):
                    for idy in range(newW):
                        id = (offsetI + idx) * 28 + (offsetJ + idy)
                        if newPixel == "mean": pixel = pixel + images[cnt][id]
                        if newPixel == "max": pixel = max(pixel, images[cnt][id])
                if newPixel == "mean": pixel = pixel / (newH * newW)
                newImages[cnt][i * numPartW + j] = pixel
    return newImages

def histogram(images: np.ndarray, num_bins: int = 16, normalize: bool = True) -> np.ndarray:
    imgs = np.asarray(images, dtype=np.float64)
    feats = np.empty((imgs.shape[0], num_bins), dtype=np.float64)
    for i in range(imgs.shape[0]):
        # histogram tung buc anh trong images
        hist, _ = np.histogram(imgs[i], bins=num_bins, range=(0.0, 256.0))
        feats[i] = hist / imgs.shape[1] if normalize else hist
    return feats

if __name__ == "__main__":
    X_train, y_train = load_mnist("data/", "train")
    X_test, y_test = load_mnist("data/", "t10k")

    # khi downsampling xong thi model.score(X_test, y_test) giam tu 0.62423 xuong 0.60987
    X_train = down_sampling(X_train)
    X_test = down_sampling(X_test)

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Accuracy = %f" % model.score(X_test, y_test))
    print("r2_score = %f" % r2_score(y_test, model.predict(X_test)))
    feats = histogram(X_train, normalize = False)
    print(feats)

    # plt.plot(X_train, y_train, "k.")
    # plt.plot(X_train, model.predict(X_train), "r--")
