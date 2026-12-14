# nn-cpp

![Backpropagation through neuron j](docs/backprop_diagram.png)

A neural network from scratch in C++, trained with backpropagation to recognize 15 animals drawn in [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset).

- Demo: [Animal Doodles](https://life00.github.io/posts/animal-doodles/)
- Derivation: [docs/backprop_derivation.pdf](docs/backprop_derivation.pdf)

The original [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) setup is noted in `src/main.cpp`.

## Layout

```
.
├── src/
│   ├── main.cpp    training pipeline
│   ├── io.*        data loading and export
│   ├── net.*       network
│   └── tests/      XOR check
├── docs/           derivation
├── evaluator/      accuracy script
├── generator/      dataset download
└── data/           dataset (not tracked)
```

## Build and run

```bash
python3 generator/quickdraw.py
g++ -std=c++20 -O3 src/*.cpp -o network
./network
python3 evaluator/evaluate.py test_predictions.csv data/quickdraw_test_labels.csv
```

The trained weights are saved to `weights.txt`.
