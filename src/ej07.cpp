// Exercise 7: create the network and count its weights
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <cmath>

namespace ml {

Network init_network(std::vector<int> const& layers, double r, Rng& rng) {
   Network net;
   net.W.push_back({});
   // ◉◉YOUR CODE◉◉
   return net;
}

// Already written: the same as in the Training
int count_weights(Network const& net) {
   auto n{0uz};
   for (auto const& W : net.W) {
      for (auto const& row : W) { n += row.size(); }
   }
   return static_cast<int>(n);
}

} // namespace ml
