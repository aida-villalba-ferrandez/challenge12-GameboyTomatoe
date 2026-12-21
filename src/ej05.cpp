// Exercise 5: backpropagation
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

Deltas backward(Network const& net, Trace const& t, int label) {
   auto const L = net.W.size() - 1;
   Deltas delta(L + 1);
   // ◉◉YOUR CODE◉◉
   return delta;
}

} // namespace ml
