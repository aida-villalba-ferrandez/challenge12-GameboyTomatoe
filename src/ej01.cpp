// Exercise 1: signal of a layer
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <stdexcept>

namespace ml {

Vec layer_signal(Mat const& W, Vec const& x) {
   Vec s(W[0].size(), 0.0);

   if (W.empty() || W.size() != x.size()) {
      throw std::invalid_argument("layer_signal: W rows must match x size");
   } // Fix F 1 Faltaba para evitar leer fuera de rango.

   for (auto i{0uz}; i < W.size(); i += 1) {
      if (W[i].size() != s.size()) { // Fix E 1 Se validaban los elementos de x
         throw std::invalid_argument("layer_signal: W rows must have equal width"); // Fix S 1 No existe constructor sin argumento
      }
      for (auto j{0uz}; j < s.size(); j += 1) {
         s[j] += W[i][j] * x[i]; // Fix F 2 Faltaba el calculo
      }
   }

   return s;
}

} // namespace ml
