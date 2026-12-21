// Exercise 9: early stopping
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

TrainResult train_early_stopping(Network net, Dataset const& train,
                                 Dataset const& val, double eta, double lambda,
                                 int max_epochs, int patience, double min_delta,
                                 Rng& rng) {
   TrainResult best{net, 0, class_error(net, val), 0};
   // ◉◉YOUR CODE◉◉
   return best;
}

} // namespace ml
