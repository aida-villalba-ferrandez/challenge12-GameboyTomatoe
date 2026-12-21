// Exercise 4: sensitivity of the output layer
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

Vec output_delta(Vec const& out, int label) {
   Vec delta(out.size());
   // ◉◉YOUR CODE◉◉
   for (auto k{0uz}; k < out.size(); k +=1){
      auto const y = static_cast<int>(k) == label ? 1.0:-1.0;
      delta[k] = 2*(out[k] - y);
   }
   return delta;
}

} // namespace ml
