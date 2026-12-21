#include <stdexcept>
#include "test.hpp"
using namespace test;

namespace {

// True if layer_signal(W, x) throws std::invalid_argument
bool throws(ml::Mat const& W, ml::Vec const& x) {
   try {
      (void)ml::layer_signal(W, x);
   } catch (std::invalid_argument const&) {
      return true;
   }
   return false;
}

} // namespace

int main() {
   std::println("P1: W de 3 filas y 2 columnas");
   ml::Mat const W{{1, 0}, {2, -1}, {0.5, 3}};
   check("x = [1, 2, -2]", ml::layer_signal(W, {1, 2, -2}), ml::Vec{4, -8});
   check("x de 4 valores: lanza invalid_argument", throws(W, {1, 2, -2, 5}), true);

   std::println("P2: W de 2 filas y 3 columnas");
   ml::Mat const V{{0.5, -1, 2}, {1, 1, -0.5}};
   check("x = [1, 4]", ml::layer_signal(V, {1, 4}), ml::Vec{4.5, 3, 0});
   check("x de 1 valor: lanza invalid_argument", throws(V, {1}), true);
   return summary("ej01");
}
