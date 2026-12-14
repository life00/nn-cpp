import os
import urllib.request
import numpy as np

ANIMALS = ["cat", "rabbit", "horse", "pig", "elephant", "giraffe", "lion", "owl",
           "penguin", "fish", "shark", "octopus", "snake", "spider", "butterfly"]
N, TEST = 16000, 1000
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"

os.makedirs("data", exist_ok=True)
x = []
for a in ANIMALS:
    req = urllib.request.Request(URL.format(a), headers={"Range": f"bytes=80-{79 + N * 784}"})
    x.append(np.frombuffer(urllib.request.urlopen(req).read(), np.uint8).reshape(N, 784))
x = np.stack(x)
for name, part in [("train", x[:, :-TEST]), ("test", x[:, -TEST:])]:
    np.savetxt(f"data/quickdraw_{name}_vectors.csv", part.reshape(-1, 784), "%d", ",")
    np.savetxt(f"data/quickdraw_{name}_labels.csv", np.repeat(range(len(ANIMALS)), part.shape[1]), "%d")
