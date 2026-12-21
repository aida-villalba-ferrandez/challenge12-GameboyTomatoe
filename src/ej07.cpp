// Exercise 7: create the network and count its weights
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <cmath>

namespace ml {

Network init_network(std::vector<int> const& layers, double r, Rng& rng) {
   Network net;
   net.W.push_back({});
   // ◉◉YOUR CODE◉◉
   for(auto l{1uz};l<layers.size();l++)
   {
      auto const rows=static_cast<std::size_t>(layers[l-1]+1); //FIX F1: falta el const
      auto const cols=static_cast<std::size_t>(layers[l]); //FIX F1: mismo motivo que el fix F1

      Mat A(rows,Vec(cols));
      for(auto &row:A){ //FIX E 1: cambiamos rows por A
         for(auto &col:row)
         {
            col=r/std::sqrt(static_cast<double>(A.size()))*(2*rng.uniform()-1);
         }
      }
      net.W.push_back(A);
   }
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
