// Exercise 2: forward
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <cmath>

namespace ml {

Trace forward(Network const& net, Vec const& x) {
   auto const L = net.W.size() - 1;
   Trace t;
   t.x.push_back(x);
   t.s.push_back({});

   for (auto l{1uz}; l <= L; l += 1) {
      auto const s = layer_signal(net.W[l], t.x[l - 1]);
      Vec out;

      if (l < L) {
         out.push_back(1.0);
         for (auto const v : s)
            out.push_back(std::tanh(v)); // Fix E 1 Faltaba añadir
      }
      else
         out = s; // Fix E 2 Faltaba añadir
      t.s.push_back(s);
      t.x.push_back(out);
   }

   return t;
}

} // namespace ml
