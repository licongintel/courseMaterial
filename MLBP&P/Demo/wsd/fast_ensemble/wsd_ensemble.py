import math
import re

import numpy


LABEL_RE = re.compile(r"interests?_(\d)")


class BinaryCSR(object):
    def __init__(self, indptr, indices, n_cols):
        self.indptr = numpy.asarray(indptr, dtype=numpy.int64)
        self.indices = numpy.asarray(indices, dtype=numpy.int64)
        self.n_cols = int(n_cols)
        self.n_rows = len(self.indptr) - 1
        self._row_lengths = numpy.diff(self.indptr)
        self._row_of_nnz = numpy.repeat(
            numpy.arange(self.n_rows, dtype=numpy.int64), self._row_lengths)

    def row_slice(self, row):
        return self.indices[self.indptr[row]:self.indptr[row + 1]]

    def subset(self, rows):
        rows = numpy.asarray(rows, dtype=numpy.int64)
        lengths = self._row_lengths[rows]
        starts = self.indptr[rows]
        total = int(lengths.sum())
        row_pos = numpy.repeat(numpy.arange(len(rows), dtype=numpy.int64), lengths)
        out_starts = numpy.concatenate(([0], numpy.cumsum(lengths)[:-1]))
        gather = starts[row_pos] + (numpy.arange(total, dtype=numpy.int64)
                                    - out_starts[row_pos])
        return BinaryCSR(
            numpy.concatenate(([0], numpy.cumsum(lengths))),
            self.indices[gather],
            self.n_cols)

    def matvec_T(self, W):
        contrib = W[:, self.indices]
        acc = numpy.empty((self.indices.size + 1, W.shape[0]), dtype=numpy.float64)
        acc[0] = 0
        numpy.cumsum(contrib.T, axis=0, out=acc[1:])
        return acc[self.indptr[1:]] - acc[self.indptr[:-1]]

    def rmatvec(self, E):
        grad = numpy.empty((E.shape[1], self.n_cols), dtype=numpy.float64)
        for k in range(E.shape[1]):
            grad[k] = numpy.bincount(
                self.indices,
                weights=E[:, k][self._row_of_nnz],
                minlength=self.n_cols)
        return grad


class Dataset(object):
    def __init__(self, views, y):
        self.views = list(views)
        self.y = numpy.asarray(y)

    def get_data_size(self):
        return len(self.y)

    def subset(self, rows):
        return Dataset([view.subset(rows) for view in self.views], self.y[rows])

    def sample_row_indices(self, index):
        return [view.row_slice(index) for view in self.views]


def _parse_line(line):
    cleaned = line.replace("=", "").replace("[ ", "").replace(" ]", "")
    tmp_items = cleaned.split()
    items = []
    label = None
    index = -1
    for i, token in enumerate(tmp_items):
        match = LABEL_RE.search(token)
        if match is not None:
            label = match.group(1)
            index = i
        else:
            items.append(token)
    return (items, label, index)


def load_interest_data(filename, sizes=(1000, 1, 3, 5, 7)):
    with open(filename, "r") as source:
        parsed = [_parse_line(line) for line in source if line != "$$\n"]

    vocab = {}
    for items, _, _ in parsed:
        for item in items:
            if item not in vocab:
                vocab[item] = len(vocab)

    n_cols = len(vocab)
    n_rows = len(parsed)
    views = []
    for size in sizes:
        indptr = numpy.zeros(n_rows + 1, dtype=numpy.int64)
        chunks = []
        for i, (items, _, label_index) in enumerate(parsed):
            left = max(0, label_index - size)
            right = min(len(items), label_index + size)
            chunk = {vocab[items[p]] for p in range(left, right)
                     if items[p] in vocab}
            chunks.append(numpy.fromiter(chunk, dtype=numpy.int64))
            indptr[i + 1] = indptr[i] + len(chunk)
        indices = numpy.concatenate(chunks) if chunks else numpy.empty(0, dtype=numpy.int64)
        views.append(BinaryCSR(indptr, indices, n_cols))

    return Dataset(views, [label for _, label, _ in parsed])


def _sigmoid(z):
    out = numpy.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + numpy.exp(-z[positive]))
    neg_exp = numpy.exp(z[~positive])
    out[~positive] = neg_exp / (1.0 + neg_exp)
    return out


class OneVsRestPerceptron(object):
    def __init__(self, max_iteration=100, margin=0):
        self.max_iteration = max_iteration
        self.margin = margin

    def train(self, X, y):
        self.labels = list(dict.fromkeys(y))
        max_norm = math.sqrt(int(X._row_lengths.max()))
        max_norm_sq = max_norm * max_norm
        threshold = max_norm_sq * self.margin
        y_bin = numpy.where(
            y[:, None] == numpy.array(self.labels)[None, :], 1.0, -1.0).tolist()

        n_labels = len(self.labels)
        self.W = numpy.zeros((n_labels, X.n_cols), dtype=numpy.float64)
        self.b = numpy.zeros(n_labels, dtype=numpy.float64)
        indptr = X.indptr
        indices = X.indices
        n_rows = X.n_rows

        for k in range(n_labels):
            w = self.W[k]
            y_col = [row[k] for row in y_bin]
            b = 0.0
            for _ in range(self.max_iteration):
                updated = False
                for j in range(n_rows):
                    start = indptr[j]
                    end = indptr[j + 1]
                    row_indices = indices[start:end]
                    label = y_col[j]
                    score = w[row_indices].sum() + b
                    if score * label <= threshold:
                        w[row_indices] += label
                        b += label * max_norm_sq
                        updated = True
                if not updated:
                    break
            self.b[k] = b


class OneVsRestLogisticRegression(object):
    def __init__(self, regularizer=0.0001, tolerance=0.0001,
                 max_iteration=1000, learning_rate=10):
        self.regularizer = regularizer
        self.tolerance = tolerance
        self.max_iteration = max_iteration
        self.learning_rate = learning_rate

    def train(self, X, y):
        self.labels = list(dict.fromkeys(y))
        Y = (y[:, None] == numpy.array(self.labels)[None, :]).astype(numpy.float64)
        n_rows = X.n_rows
        n_labels = len(self.labels)
        self.W = numpy.zeros((n_labels, X.n_cols), dtype=numpy.float64)
        self.b = numpy.zeros(n_labels, dtype=numpy.float64)
        previous_loss = -1.0

        for i in range(self.max_iteration):
            z = X.matvec_T(self.W) + self.b[None, :]
            loss = ((numpy.logaddexp(0.0, z) - Y * z).sum()
                    + self.regularizer * numpy.sum(self.W * self.W) / 2.0)
            loss /= n_rows
            if previous_loss != -1.0 and abs(previous_loss - loss) < self.tolerance:
                break
            previous_loss = loss
            error = _sigmoid(z) - Y
            grad_W = (X.rmatvec(error) + self.regularizer * self.W) / n_rows
            grad_b = error.sum(axis=0) / n_rows
            self.W -= self.learning_rate * grad_W
            self.b -= self.learning_rate * grad_b


class ClassifierFactory(object):
    def __init__(self, name, max_iteration=100,
                 margin=0, regularizer=0.0001,
                 tolerance=0.0001, learning_rate=10):
        self.name = name
        self.max_iteration = max_iteration
        self.margin = margin
        self.regularizer = regularizer
        self.tolerance = tolerance
        self.learning_rate = learning_rate

    def get_classifier(self):
        if self.name == "Perceptron":
            return OneVsRestPerceptron(
                max_iteration=self.max_iteration,
                margin=self.margin)
        if self.name == "LogisticRegression":
            return OneVsRestLogisticRegression(
                regularizer=self.regularizer,
                tolerance=self.tolerance,
                max_iteration=self.max_iteration,
                learning_rate=self.learning_rate)
        raise ValueError("Unknown classifier: " + str(self.name))


class Ensemble(object):
    def __init__(self, factory, verbose=True):
        self.factory = factory
        self.verbose = verbose

    def train(self, training_data):
        self.classifiers = []
        for i, X in enumerate(training_data.views):
            if self.verbose:
                print("Ensemble instance " + str(i))
            classifier = self.factory.get_classifier()
            classifier.train(X, training_data.y)
            self.classifiers.append(classifier)

    def classify(self, sample_row_indices):
        scores = None
        for i, classifier in enumerate(self.classifiers):
            view_scores = classifier.W[:, sample_row_indices[i]].sum(axis=1) + classifier.b
            scores = view_scores if scores is None else scores + view_scores
        return self.classifiers[0].labels[int(numpy.argmax(scores))]


class Tester(object):
    def __init__(self, classifier):
        self.classifier = classifier

    def train_and_test(self, training_data, test_data):
        self.classifier.train(training_data)
        correct = 0
        n = test_data.get_data_size()
        for i in range(n):
            if i % 100 == 0:
                print("Processing sample " + str(i))
            if self.classifier.classify(test_data.sample_row_indices(i)) == test_data.y[i]:
                correct += 1
        accuracy = correct / n
        print("Accuracy = " + str(correct) + " / " + str(n)
              + " = " + str(accuracy))
        return accuracy


def main(filename="interest.acl94.txt"):
    data = load_interest_data(filename)
    import random
    random.seed(0)
    train_rows = []
    test_rows = []
    for i in range(data.get_data_size()):
        if random.random() < 0.5:
            train_rows.append(i)
        else:
            test_rows.append(i)
    training_data = data.subset(train_rows)
    test_data = data.subset(test_rows)

    factory = ClassifierFactory("Perceptron", margin=10)
    Tester(Ensemble(factory)).train_and_test(training_data, test_data)

    factory = ClassifierFactory("LogisticRegression", regularizer=0.05, max_iteration=1000)
    Tester(Ensemble(factory)).train_and_test(training_data, test_data)


if __name__ == "__main__":
    main()
