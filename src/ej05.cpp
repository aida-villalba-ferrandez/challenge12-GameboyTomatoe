// Exercise 5: backpropagation
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

Deltas backward(Network const& net, Trace const& t, int label) {
   auto const L = net.W.size() - 1;
   Deltas delta(L + 1);
   delta[L] = output_delta(t.x[L], label);
   for (auto l{L - 1}; l >= 1; l-=1) {
      auto const& W = net.W[l + 1];
      delta[L] = Vec(t.s[l].size(), 0.0);

      for (auto j{0uz}; j < delta[l].size(); j += 1) {
         auto sum{0.0};
         for (auto k{0uz}; k < delta[l + 1].size(); k+=1) {
            sum += W[j + 1][k] * delta[l + 1][k];
         }
         
         auto const xj = t.x[l][j+1];
         delta[l][j] = (1 - xj * xj) * sum;
      }
   }
   return delta;
}

} // namespace ml
