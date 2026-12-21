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
   // ◉◉YOUR CODE◉◉
   return t;
}

} // namespace ml
