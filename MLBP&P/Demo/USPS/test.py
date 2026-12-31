import tester
import argparse

import nearestNeighbor


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training_file", type = str,
            default = "usps",
            help = "training data file (default: usps)")
    parser.add_argument("-e", "--test_file", type = str,
            default = "usps",
            help = "test data file (default: usps)")
    parser.add_argument("-d", "--distance", type = str,
            default = "euclidean",
            choices = ["euclidean", "tangent"],
            help = "distance metric (default: euclidean)")
    parser.add_argument("--prefilter", type = int,
            default = 100,
            help = "number of Euclidean prefilter candidates for tangent distance (0 = exhaustive, default: 100)")
    parser.add_argument("--ridge", type = float,
            default = 1e-6,
            help = "ridge regularization for tangent distance (default: 1e-6)")
    parser.add_argument("--no-tangent-normalize", action = "store_true",
            help = "do not normalize tangent vectors to unit length")
    parser.add_argument("--virtual-shifts", type = int,
            default = 0,
            choices = [0, 4, 8],
            help = "augment training with 1-pixel shifted virtual prototypes (0, 4, or 8; default: 0)")
    args = parser.parse_args()
    training_file = args.training_file
    test_file = args.test_file

    classifier = nearestNeighbor.NearestNeighbor(
            distance = args.distance,
            prefilter = args.prefilter,
            ridge = args.ridge,
            normalize_tangents = not args.no_tangent_normalize,
            virtual_shifts = args.virtual_shifts)
    tester = tester.Tester(classifier)
    
    tester.train_on_file(training_file)
    tester.test_accuracy_on_file(test_file)
