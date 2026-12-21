// Exercise 12: the network chooses an action
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

int choose_action(Network const& net, Vec const& x, std::vector<int> const& actions,
                  int previous) {
   // ◉◉YOUR CODE◉◉
   auto const t = forward(net,x);

   for (std::size_t i=0; i<t.x.back().size(); i++){ //FIX F, no había puesto el bucle
      if (i != static_cast<std::size_t>(argmax(t.x.back()))){
         if (t.x.back()[argmax(t.x.back())] - t.x.back()[i] < 0.1){  //FIX E, la comparación estaba mal
            return previous;
         }
      }
   }

   return actions[static_cast<std::size_t>(argmax(t.x.back()))];
}

} // namespace ml





