// Engine: one epoch of stochastic gradient descent
#include <numeric>
#include "ml/net.hpp"

namespace ml {

void sgd_epoch(Network& net, Dataset const& train, double eta, double lambda, Rng& rng) {
   std::vector<std::size_t> order(train.y.size());
   std::iota(order.begin(), order.end(), 0uz);
   shuffle(order, rng);
   for (auto const n : order) {
      auto const t = forward(net, train.X[n]);
      auto const delta = backward(net, t, train.y[n]);
      sgd_step(net, t, delta, eta, lambda);
   }
}

} // namespace ml
