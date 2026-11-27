#: The classifiers and regressors OpenCV's `ml` module offers.
#:
#: Every model here takes the same shape of data OpenCV's does — one sample per
#: row, one feature per column, and responses as a column — and every one has
#: `train` and `predict`. The factory functions are named the way OpenCV names
#: them, so `k_nearest_create()` stands where `cv2.ml.KNearest_create()` would.
#:
#: Most of the work here is on the host, and is made affordable by the
#: algorithm rather than the processor: trees sort each feature once and sweep
#: it, and the support vector machine is libsvm's solver with its gradient
#: kept up to date. Logistic regression's gradient over a large training set
#: is a pair of matrix products, so that one goes to the device, in
#: `ml.descent`. Nearest
#: neighbours still measures every query against every sample on the host:
#: 1,000 queries against 10,000 samples of fifty features take about 1.4 s.
#:
#: ```
#: let model = svm_create()
#: model.train(samples, responses)
#: let predicted = model.predict(unseen)
#: ```
import std.math
from std.os import env_or
from ..core.linalg import inverse, symmetric_eigen
from ..core.mat import Mat
from ..core.types import CV_32F, CV_MAKETYPE
from .models.common import rows_of, column_of, column_mat
from .models.svm import SVM_C_SVC, SVM_EPS_SVR, SVM_LINEAR, SVM_RBF, SVM_POLY, SVM, svm_create
from .models.trees import DTrees, d_trees_create, RTrees, r_trees_create
export { SVM_C_SVC, SVM_EPS_SVR, SVM_LINEAR, SVM_RBF, SVM_POLY, SVM, svm_create }
export { DTrees, d_trees_create, RTrees, r_trees_create }

#: Samples are rows, which is the layout everything here expects.
pub const ROW_SAMPLE = 0
#: Samples are columns.
pub const COL_SAMPLE = 1

#: Classify a sample by what its nearest neighbours are.
#:
#: There is no training beyond remembering the data, which is what makes this
#: the first thing to try and the last thing to ship.
pub class KNearest {
    pub var default_k: int
    var samples: list[list[float]]
    var responses: list[float]

    pub fn init(self, default_k: int = 3) {
        self.default_k = default_k
        self.samples = []
        self.responses = []
    }

    #: Remember the training data.
    pub fn train(self, samples: Mat, responses: Mat) -> bool {
        self.samples = rows_of(samples)
        self.responses = column_of(responses)
        if self.samples.len() != self.responses.len() {
            throw ValueError("there has to be one response per sample")
        }
        return true
    }

    #: The `k` nearest neighbours of each sample, and what they say.
    #:
    #: Returns the prediction for each sample, the responses of the neighbours
    #: that decided it, and how far away each of those was — which is what
    #: OpenCV's `findNearest` returns.
    pub fn find_nearest(self, samples: Mat, k: int = 0) -> tuple[Mat, Mat, Mat] {
        let wanted = if k > 0 { k } else { self.default_k }
        let queries = rows_of(samples)
        if self.samples.len() == 0 { throw RuntimeError("this model has not been trained") }
        let neighbours = min(wanted, self.samples.len())

        var predictions: list[float] = []
        var responses: list[float] = []
        var distances: list[float] = []
        for query in queries {
            #: Only the `neighbours` nearest are ever read, so only that many
            #: are kept. Sorting the whole training set for each query -- which
            #: is what inserting every sample amounts to -- makes the work grow
            #: with the square of the set and then throws all but three of them
            #: away: two thousand samples took 3.7 seconds that way.
            #:
            #: A sample no nearer than the worst one held cannot displace it,
            #: and one exactly as near would sort after it, so both are passed
            #: over -- which is where the full sort would have left them too.
            var order: list[int] = []
            var gaps: list[float] = []
            for index in 0..self.samples.len() {
                var total = 0.0
                for at in 0..query.len() {
                    let difference = query[at] - self.samples[index][at]
                    total += difference * difference
                }
                if order.len() >= neighbours and total >= gaps[order.len() - 1] { continue }
                var slot = order.len()
                while slot > 0 and total < gaps[slot - 1] { slot -= 1 }
                order.insert(slot, index)
                gaps.insert(slot, total)
                if order.len() > neighbours {
                    order.pop()
                    gaps.pop()
                }
            }

            #: A vote among the neighbours, with ties going to the smaller
            #: response so the answer does not depend on the order they came in.
            var options: list[float] = []
            var counts: list[int] = []
            for at in 0..neighbours {
                let response = self.responses[order[at]]
                responses.push(response)
                distances.push(math.sqrt(gaps[at]))
                var found = false
                for slot in 0..options.len() {
                    if options[slot] != response { continue }
                    counts[slot] += 1
                    found = true
                    break
                }
                if not found {
                    options.push(response)
                    counts.push(1)
                }
            }
            var best = options[0]
            var most = counts[0]
            for slot in 1..options.len() {
                if counts[slot] > most or counts[slot] == most and options[slot] < best {
                    most = counts[slot]
                    best = options[slot]
                }
            }
            predictions.push(best)
        }
        return (
            column_mat(predictions),
            Mat.from_list(queries.len(), neighbours, CV_MAKETYPE(CV_32F, 1), responses),
            Mat.from_list(queries.len(), neighbours, CV_MAKETYPE(CV_32F, 1), distances)
        )
    }

    #: What each sample most likely is.
    pub fn predict(self, samples: Mat) -> Mat {
        let (predictions, _neighbours, _distances) = self.find_nearest(samples)
        return predictions
    }
}

#: Build a nearest-neighbour classifier.
pub fn k_nearest_create(default_k: int = 3) -> KNearest { return KNearest(default_k) }

#: Classify by assuming each class is a Gaussian cloud.
#:
#: The mean and covariance of every class are estimated from the training data,
#: and a sample is given to whichever class finds it least surprising.
pub class NormalBayesClassifier {
    var labels: list[float]
    var means: list[list[float]]
    var inverses: list[Mat]
    var offsets: list[float]

    pub fn init(self) {
        self.labels = []
        self.means = []
        self.inverses = []
        self.offsets = []
    }

    #: Estimate each class's cloud.
    pub fn train(self, samples: Mat, responses: Mat) -> bool {
        let rows = rows_of(samples)
        let targets = column_of(responses)
        if rows.len() != targets.len() {
            throw ValueError("there has to be one response per sample")
        }
        let width = if rows.len() > 0 { rows[0].len() } else { 0 }

        var labels: list[float] = []
        for value in targets {
            if not labels.contains(value) { labels.push(value) }
        }
        labels.sort()

        self.labels = labels
        self.means = []
        self.inverses = []
        self.offsets = []
        for label in labels {
            var members: list[list[float]] = []
            for index in 0..rows.len() {
                if targets[index] == label { members.push(rows[index]) }
            }
            var centre: list[float] = []
            for column in 0..width {
                var total = 0.0
                for member in members { total += member[column] }
                centre.push(total / float(max(members.len(), 1)))
            }
            var covariance: list[float] = []
            for _index in 0..width * width { covariance.push(0.0) }
            for member in members {
                for i in 0..width {
                    let a = member[i] - centre[i]
                    for j in 0..width { covariance[i * width + j] += a * (member[j] - centre[j]) }
                }
            }
            let divisor = float(max(members.len() - 1, 1))
            for index in 0..width * width { covariance[index] /= divisor }
            #: A ridge on the diagonal, because a class whose samples all agree
            #: on some feature would otherwise have a covariance with no
            #: inverse.
            for index in 0..width { covariance[index * width + index] += 1e-6 }
            let matrix = Mat.from_list(width, width, CV_MAKETYPE(CV_32F, 1), covariance)
            self.means.push(centre)
            self.inverses.push(inverse(matrix))
            #: The spread of the class as well as how often it occurs.
            #:
            #: A Gaussian's log density is `log prior - 0.5 log|C| - 0.5 d`,
            #: and only the last two terms were here. Without the middle one
            #: a wide class always looks likelier than a narrow one, because
            #: distance to its centre counts for less and nothing pays for
            #: the volume that buys: two classes on the same mean, one spread
            #: a hundred times wider, and every point but the mean itself was
            #: given to the wide one. The covariance is symmetric and has a
            #: ridge added, so its eigenvalues are positive and their logs
            #: sum to the log determinant.
            let (spread, _axes) = symmetric_eigen(matrix)
            var log_volume = 0.0
            for value in spread { log_volume += math.log(max(value, 1e-30)) }
            let prior = math.log(float(members.len()) / float(rows.len()))
            self.offsets.push(prior - 0.5 * log_volume)
        }
        return true
    }

    #: What each sample most likely is.
    pub fn predict(self, samples: Mat) -> Mat {
        if self.labels.len() == 0 { throw RuntimeError("this model has not been trained") }
        let queries = rows_of(samples)
        var out: list[float] = []
        for query in queries {
            var best = self.labels[0]
            var score = -1e300
            for index in 0..self.labels.len() {
                let centre = self.means[index]
                let precision = self.inverses[index].values()
                let width = centre.len()
                var quadratic = 0.0
                for i in 0..width {
                    var row = 0.0
                    for j in 0..width { row += precision[i * width + j] * (query[j] - centre[j]) }
                    quadratic += (query[i] - centre[i]) * row
                }
                let candidate = self.offsets[index] - 0.5 * quadratic
                if candidate > score {
                    score = candidate
                    best = self.labels[index]
                }
            }
            out.push(best)
        }
        return column_mat(out)
    }
}

#: Build a Gaussian classifier.
pub fn normal_bayes_classifier_create() -> NormalBayesClassifier {
    return NormalBayesClassifier()
}

#: A training set with at least this many values, counting the intercept's
#: column, has its gradient formed on the device.
pub let LOGISTIC_DEVICE_VALUES = 1 << 16

#: `JAICV_LOGISTIC_DEVICE=0` forms every gradient on the host.
let _LOGISTIC_DEVICE = env_or("JAICV_LOGISTIC_DEVICE", "1") != "0"

#: `JAICV_LOGISTIC_RESIDENT=0` reads each step's gradient back and updates
#: the weights on the host, in double precision, instead of keeping them on
#: the device for the whole descent.
let _LOGISTIC_RESIDENT = env_or("JAICV_LOGISTIC_RESIDENT", "1") != "0"

#: Fit a boundary that is a plane in the features, by gradient descent on the
#: logistic loss.
pub class LogisticRegression {
    pub var learning_rate: float
    pub var iterations: int
    pub var regularisation: float
    var weights: list[float]
    var positive: float
    var negative: float

    pub fn init(self) {
        self.learning_rate = 0.1
        self.iterations = 500
        self.regularisation = 1e-4
        self.weights = []
        self.positive = 1.0
        self.negative = 0.0
    }

    #: Fit the model.
    #:
    #: Full-batch gradient descent, the same steps whichever processor forms
    #: the gradient. Over a large training set the gradient goes to the
    #: device: it is the samples times the weights, a sigmoid, and the
    #: samples' transpose times the errors -- two matrix-vector products --
    #: where the host loop took 1.7 s for 10,000 samples of fifty features and
    #: 35 s for 100,000. On the device the weights are float32 (see
    #: `ml.descent`); on the host they are double.
    pub fn train(self, samples: Mat, responses: Mat) -> bool {
        let targets = column_of(responses)
        if samples.rows != targets.len() {
            throw ValueError("there has to be one response per sample")
        }
        var labels: list[float] = []
        for value in targets {
            if not labels.contains(value) { labels.push(value) }
        }
        labels.sort()
        if labels.len() != 2 { throw ValueError("this model separates exactly two classes") }
        self.negative = labels[0]
        self.positive = labels[1]

        let width = samples.cols * samples.channels()
        self.weights = []
        for _index in 0..width + 1 { self.weights.push(0.0) }
        if _LOGISTIC_DEVICE and samples.rows * (width + 1) >= LOGISTIC_DEVICE_VALUES {
            import jaicv.ml.descent as descent
            var wanted: list[float] = []
            for value in targets { wanted.push(if value == self.positive { 1.0 } else { 0.0 }) }
            let found = descent.descend(
                samples,
                wanted,
                self.weights,
                self.learning_rate,
                self.regularisation,
                self.iterations,
                _LOGISTIC_RESIDENT
            )
            if found is not null {
                self.weights = found
                return true
            }
        }

        let rows = rows_of(samples)
        for _step in 0..self.iterations {
            var gradient: list[float] = []
            for _index in 0..width + 1 { gradient.push(0.0) }
            for index in 0..rows.len() {
                let wanted = if targets[index] == self.positive { 1.0 } else { 0.0 }
                let predicted = self.probability(rows[index])
                let error = predicted - wanted
                gradient[width] += error
                for column in 0..width { gradient[column] += error * rows[index][column] }
            }
            self.step(gradient, rows.len())
        }
        return true
    }

    #: Move the weights down `gradient`, summed over `count` samples.
    fn step(self, gradient: list[float], count: int) -> void {
        let width = self.weights.len() - 1
        let scale = self.learning_rate / float(count)
        for column in 0..width {
            #: The penalty pulls the weights back towards zero, which is
            #: what keeps a separable problem from running them off to
            #: infinity.
            self.weights[column] -= scale *
                (gradient[column] + self.regularisation * self.weights[column])
        }
        self.weights[width] -= scale * gradient[width]
    }

    #: The fitted parameters as one row, intercept first: the layout
    #: OpenCV's `getLearntThetas` uses, since it puts the column of ones in
    #: front of the samples.
    pub fn get_learnt_thetas(self) -> Mat {
        if self.weights.len() == 0 { throw RuntimeError("this model has not been trained") }
        let width = self.weights.len() - 1
        var out = [self.weights[width]]
        for column in 0..width { out.push(self.weights[column]) }
        return Mat.from_list(1, width + 1, CV_MAKETYPE(CV_32F, 1), out)
    }

    fn probability(self, query: list[float]) -> float {
        var total = self.weights[self.weights.len() - 1]
        for index in 0..query.len() { total += self.weights[index] * query[index] }
        if total > 40.0 { return 1.0 }
        if total < -40.0 { return 0.0 }
        return 1.0 / (1.0 + math.exp(-total))
    }

    #: Which class each sample belongs to.
    pub fn predict(self, samples: Mat) -> Mat {
        if self.weights.len() == 0 { throw RuntimeError("this model has not been trained") }
        var out: list[float] = []
        for query in rows_of(samples) {
            out.push(if self.probability(query) >= 0.5 { self.positive } else { self.negative })
        }
        return column_mat(out)
    }

    #: How likely each sample is to be the positive class.
    pub fn predict_proba(self, samples: Mat) -> Mat {
        var out: list[float] = []
        for query in rows_of(samples) { out.push(self.probability(query)) }
        return column_mat(out)
    }
}

#: Build a logistic regression.
pub fn logistic_regression_create() -> LogisticRegression { return LogisticRegression() }

#: A feed-forward network of the shape OpenCV's `ANN_MLP` takes.
pub class ANN_MLP {
    pub var layer_sizes: list[int]
    pub var learning_rate: float
    pub var iterations: int
    var weights: list[list[float]]
    var biases: list[list[float]]

    pub fn init(self) {
        self.layer_sizes = []
        self.learning_rate = 0.05
        self.iterations = 400
        self.weights = []
        self.biases = []
    }

    #: Say how wide each layer is, input and output included.
    pub fn set_layer_sizes(self, sizes: list[int]) -> void {
        if sizes.len() < 2 { throw ValueError("a network needs an input and an output layer") }
        self.layer_sizes = sizes
        self.weights = []
        self.biases = []
        var state = 0x9E3779B97F4A
        for layer in 1..sizes.len() {
            let fan_in = sizes[layer - 1]
            var matrix: list[float] = []
            #: Scaled so the signal neither grows nor dies as it goes through,
            #: which for a symmetric activation means one over the root of the
            #: fan-in.
            let spread = 1.0 / math.sqrt(float(fan_in))
            for _index in 0..fan_in * sizes[layer] {
                state = state *% 6364136223846793 +% 1442695040888963 & 0xFFFFFFFFFFFF
                matrix.push((float((state >> 8) % 2000) / 1000.0 - 1.0) * spread)
            }
            var offsets: list[float] = []
            for _index in 0..sizes[layer] { offsets.push(0.0) }
            self.weights.push(matrix)
            self.biases.push(offsets)
        }
    }

    fn forward(self, input: list[float]) -> list[list[float]] {
        var activations = [input]
        for layer in 0..self.weights.len() {
            let previous = activations[layer]
            let width = self.layer_sizes[layer + 1]
            let fan_in = self.layer_sizes[layer]
            var next: list[float] = []
            for unit in 0..width {
                var total = self.biases[layer][unit]
                for index in 0..fan_in {
                    total += previous[index] * self.weights[layer][index * width + unit]
                }
                next.push(math.tanh(total))
            }
            activations.push(next)
        }
        return activations
    }

    #: Fit the network by back-propagation.
    pub fn train(self, samples: Mat, responses: Mat) -> bool {
        if self.layer_sizes.len() == 0 { throw RuntimeError("set the layer sizes first") }
        let rows = rows_of(samples)
        let targets = rows_of(responses)
        if rows.len() != targets.len() {
            throw ValueError("there has to be one response per sample")
        }

        for _step in 0..self.iterations {
            for index in 0..rows.len() {
                let activations = self.forward(rows[index])
                let depth = self.weights.len()
                var deltas: list[list[float]] = []
                for _layer in 0..depth { deltas.push([]) }

                let output = activations[depth]
                var last: list[float] = []
                for unit in 0..output.len() {
                    let error = output[unit] - targets[index][unit]
                    last.push(error * (1.0 - output[unit] * output[unit]))
                }
                deltas[depth - 1] = last

                var layer = depth - 1
                while layer > 0 {
                    let width = self.layer_sizes[layer]
                    let outer = self.layer_sizes[layer + 1]
                    var here: list[float] = []
                    for unit in 0..width {
                        var total = 0.0
                        for out_unit in 0..outer {
                            total += deltas[layer][out_unit] *
                                self.weights[layer][unit * outer + out_unit]
                        }
                        let value = activations[layer][unit]
                        here.push(total * (1.0 - value * value))
                    }
                    deltas[layer - 1] = here
                    layer -= 1
                }

                for at in 0..depth {
                    let fan_in = self.layer_sizes[at]
                    let width = self.layer_sizes[at + 1]
                    for unit in 0..width {
                        let gradient = deltas[at][unit]
                        self.biases[at][unit] -= self.learning_rate * gradient
                        for feature in 0..fan_in {
                            self.weights[at][feature * width + unit] -= self.learning_rate *
                                gradient *
                                activations[at][feature]
                        }
                    }
                }
            }
        }
        return true
    }

    #: Run every sample through the network.
    pub fn predict(self, samples: Mat) -> Mat {
        if self.weights.len() == 0 { throw RuntimeError("this model has not been trained") }
        let width = self.layer_sizes[self.layer_sizes.len() - 1]
        var out: list[float] = []
        for query in rows_of(samples) {
            let activations = self.forward(query)
            for value in activations[activations.len() - 1] { out.push(value) }
        }
        return Mat.from_list(out.len() // width, width, CV_MAKETYPE(CV_32F, 1), out)
    }
}

#: Build a feed-forward network.
pub fn ann_mlp_create() -> ANN_MLP { return ANN_MLP() }
