// Machine Learning engine: the neural network. Each function says the exercise
// where you program it; the one marked "engine" is in src/engine/.
//
// Notation of the book (Learning From Data, e-Chapter 7). Layers l = 0, 1, ..., L:
// layer 0 is the input and layer L the output. Layer l has d(l) neurons.
//   x(l)  outputs of layer l. x(0) is the input. In layers 0 to L - 1 the first
//         value is x0 = 1 (the bias); x(L) has no bias.
//   W(l)  weights of layer l: (d(l-1) + 1) rows x d(l) columns. W(l)[i][j] joins
//         input i of the layer (x(l-1)[i]) with its neuron j.
//   s(l)  signal of layer l: s(l) = W(l)ᵀ x(l-1). Then x(l) = tanh(s(l)), except
//         in the output layer, which is linear: x(L) = s(L).
//   δ(l)  sensitivity of layer l: how much the error changes when s(l) changes.
// Layers are numbered from 1, as in the book: W[0], s[0] and delta[0] are empty.
#pragma once
#include <array>
#include <cstdint>
#include <iosfwd>
#include <vector>
#include "ml/data.hpp"

namespace ml {

using Mat = std::vector<Vec>;   // by rows: W[i][j] is row i, column j

// The network: W[l] is W(l), for l = 1, ..., L. W[0] is empty
struct Network {
   std::vector<Mat> W;
};

// What forward computes for one input: x[l] is x(l) and s[l] is s(l)
struct Trace {
   std::vector<Vec> x;   // x[0] the input ... x[L] the output
   std::vector<Vec> s;   // s[1] ... s[L]; s[0] is empty
};

// Sensitivities: delta[l] is δ(l), for l = 1, ..., L. delta[0] is empty
using Deltas = std::vector<Vec>;

// The 128 bytes of the Atari 2600 RAM
using Ram = std::array<std::uint8_t, 128>;

// Training, validation and test, ready to learn, and the standardizer used
struct Splits {
   Dataset      train;
   Dataset      val;
   Dataset      test;
   Standardizer st;
};

// Result of training with early stopping
struct TrainResult {
   Network net;            // the network of the best epoch
   int     best_epoch{};   // that epoch (0: the initial network)
   double  best_val{};     // its error on validation
   int     epochs{};       // epochs done
};

//------------------------------------------------------------------------
// Block A. The network decides
//------------------------------------------------------------------------

// Exercise 1: signal of a layer, s = Wᵀx. Throws std::invalid_argument if x does
// not have one value per row of W
Vec layer_signal(Mat const& W, Vec const& x);

// Exercise 2: the whole network, layer by layer, keeping x(l) and s(l). The output
// layer is linear: x(L) = s(L)
Trace forward(Network const& net, Vec const& x);

// Exercise 3: position of the largest value (the first one if there is a tie)
int argmax(Vec const& v);
// Exercise 3: among the rows of class cls (all the rows if cls is -1), the fraction
// where the network chooses a class that is not y. 0 if there are no such rows
double class_error(Network const& net, Dataset const& d, int cls = -1);

//------------------------------------------------------------------------
// Block B. The network learns
//------------------------------------------------------------------------

// Exercise 4: sensitivity of the output layer, δ(L), for the class "label". The
// output is linear: δ(L) = 2 (x - y)
Vec output_delta(Vec const& out, int label);

// Exercise 5: backpropagation: δ(L) with output_delta for the class "label", and
// then from δ(L - 1) to δ(1)
Deltas backward(Network const& net, Trace const& t, int label);

// Exercise 6: one step of gradient descent with weight decay. Row 0 (the bias)
// has no weight decay
void sgd_step(Network& net, Trace const& t, Deltas const& delta, double eta,
              double lambda);

//------------------------------------------------------------------------
// Block C. The network generalizes
//------------------------------------------------------------------------

// Exercise 7: a network with d(l) = layers[l] and random weights: in each layer,
// in [-r/√rows, r/√rows], with rows = d(l-1) + 1
Network init_network(std::vector<int> const& layers, double r, Rng& rng);
// Exercise 7: number of weights of the network
int count_weights(Network const& net);

// Exercise 8: training, validation and test, without data snooping
Splits prepare(Dataset const& d, int k, double val_fraction, double test_fraction,
               double max_ratio, Rng& rng);

// Exercise 9: trains epoch by epoch and keeps the network with the least
// error on validation. An epoch is better only if its error is lower than the best
// one by more than min_delta
TrainResult train_early_stopping(Network net, Dataset const& train,
                                 Dataset const& val, double eta, double lambda,
                                 int max_epochs, int patience, double min_delta,
                                 Rng& rng);

//------------------------------------------------------------------------
// Block D. The network plays
//------------------------------------------------------------------------

// Exercise 10: the network input for a RAM: x0 = 1 and the chosen bytes,
// standardized and clipped to [-5, 5]
Vec ram_features(Ram const& ram, std::vector<int> const& bytes, Standardizer const& st);

// Exercise 11: writes the weights as C++ constants, kW1 ... kWL, each one after
// a comment with its size
void write_weights(std::ostream& out, Network const& net);

// Exercise 12: the action the network chooses for the input x. If its largest
// output is less than 0.1 above the second one, it keeps the previous action
int choose_action(Network const& net, Vec const& x, std::vector<int> const& actions,
                  int previous);

//------------------------------------------------------------------------
// Engine (src/engine/)
//------------------------------------------------------------------------

// (engine) One epoch of stochastic gradient descent: goes through train in random
// order and, for each row, does forward, backward and sgd_step
void sgd_epoch(Network& net, Dataset const& train, double eta, double lambda, Rng& rng);

} // namespace ml
