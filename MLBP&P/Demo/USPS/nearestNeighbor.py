
import numpy
import tangentDistance

class NearestNeighbor(object):
    
    def __init__(self, distance="euclidean", prefilter=100, ridge=1e-6,
            normalize_tangents=True, virtual_shifts=0):
        self.distance = distance
        self.prefilter = prefilter
        self.ridge = ridge
        self.normalize_tangents = normalize_tangents
        self.virtual_shifts = virtual_shifts
        self.training_data = None
        self.training_features = None
        self.training_labels = None
        self.training_tangents = None
        self.training_grams = None
        self.training_tangent_matrix = None
        self.training_gram_matrix = None

    def _augment(self, features, labels):
        if self.virtual_shifts == 0:
            return numpy.vstack(features), labels
        if self.virtual_shifts == 4:
            shifts = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
        elif self.virtual_shifts == 8:
            shifts = [(dx, dy) for dx in (-1.0, 0.0, 1.0)
                    for dy in (-1.0, 0.0, 1.0) if not (dx == 0.0 and dy == 0.0)]
        else:
            raise ValueError("virtual_shifts must be 0, 4, or 8")

        aug_x = []
        aug_y = []
        for x, label in zip(features, labels):
            aug_x.append(x)
            aug_y.append(label)
            for dx, dy in shifts:
                aug_x.append(tangentDistance.warp_affine(
                        x, numpy.eye(2), (-dx, -dy)).ravel())
                aug_y.append(label)
        return numpy.vstack(aug_x), aug_y

    def train(self, training_data):
        self.training_data = training_data
        if self.distance == "tangent":
            n = training_data.get_data_size()
            features = [training_data.get_feature(i) for i in range(n)]
            labels = [training_data.get_label(i) for i in range(n)]
            self.training_features, self.training_labels = self._augment(features, labels)
            count = len(self.training_features)
            self.training_tangents = [None] * count
            self.training_grams = [None] * count
            if self.virtual_shifts == 0:
                for i in range(0, n):
                    if (i % 1000 == 0):
                        print("Computing training tangent " + str(i))
                    tangent = training_data.get_tangent(
                            i, normalize=self.normalize_tangents)
                    self.training_tangents[i] = tangent
                    self.training_grams[i] = tangentDistance.tangent_gram(tangent)
                if self.prefilter <= 0:
                    self.training_tangent_matrix = numpy.stack(self.training_tangents)
                    self.training_gram_matrix = numpy.stack(self.training_grams)

    def _get_training_tangent(self, index):
        tangent = self.training_tangents[index]
        if tangent is None:
            tangent = tangentDistance.compute_tangents(
                    self.training_features[index], normalize=self.normalize_tangents)
            if self.virtual_shifts > 0:
                tangent = tangent.astype(numpy.float32)
            self.training_tangents[index] = tangent
            self.training_grams[index] = tangent.T @ tangent
        return tangent

    def classify(self, test_sample, test_tangent=None):
        if self.distance == "tangent" and test_tangent is not None:
            return self._classify_tangent(test_sample, test_tangent)

        best_index = -1
        min_distance = float("inf")

        for i in range(0, self.training_data.get_data_size()):
            x = self.training_data.get_feature(i)
            
            distance = numpy.linalg.norm(x - test_sample,
                    ord = 2)
            
            if (min_distance > distance):
                min_distance = distance
                best_index = i
        return self.training_data.get_label(best_index)

    def _classify_tangent(self, test_sample, test_tangent):
        if self.prefilter <= 0:
            if self.virtual_shifts == 0:
                distances = tangentDistance.tangent_distances_batch(
                        self.training_features, self.training_tangent_matrix,
                        self.training_gram_matrix, test_sample, test_tangent,
                        self.ridge)
                best_index = int(numpy.argmin(distances))
                return self.training_labels[best_index]

            best_index = -1
            min_distance = float("inf")
            chunk_size = 4096
            count = len(self.training_features)
            for start in range(0, count, chunk_size):
                end = min(start + chunk_size, count)
                tangents = numpy.stack([self._get_training_tangent(i)
                        for i in range(start, end)])
                grams = numpy.stack([self.training_grams[i]
                        for i in range(start, end)])
                distances = tangentDistance.tangent_distances_batch(
                        self.training_features[start:end], tangents, grams,
                        test_sample, test_tangent, self.ridge)
                local = int(numpy.argmin(distances))
                if distances[local] < min_distance:
                    min_distance = distances[local]
                    best_index = start + local
            return self.training_labels[best_index]

        candidates = tangentDistance.euclidean_top_k(
                self.training_features, test_sample, self.prefilter)
        test_gram = tangentDistance.tangent_gram(test_tangent)
        best_index = -1
        min_distance = float("inf")

        for i in candidates:
            tangent = self._get_training_tangent(i)
            distance = tangentDistance.tangent_distance_with_gram(
                    test_sample - self.training_features[i],
                    tangent, test_tangent,
                    self.training_grams[i], test_gram, self.ridge)
            if (min_distance > distance):
                min_distance = distance
                best_index = i
        return self.training_labels[best_index]
