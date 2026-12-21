// Exercise 11: the weights, as C++ constants
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <format>
#include <ostream>

namespace ml {

void write_weights(std::ostream& out, Network const& net) {
   // ◉◉YOUR CODE◉◉
   for (std::size_t l=1; l<net.W.size(); l++){
      out << "// W" << l << ": " << net.W[l].size() << " x " << net.W[l][0].size() << "\n"; // FIX 1: F, faltaba la W de net.W[l].size()
      out << "inline constexpr double kW" << l << "[] = {\n";
      for (auto const& row:net.W[l]){
         out << "  ";
         for (auto const& w:row){
            out << ' ' << std::format("{}",w) << ",";
         }
         out << "\n";
      }
      out << "};\n"; //FIX 2: S, habia puesto ;} //FIX 3: F, faltaba el salto de línea
   }
}

} // namespace ml
