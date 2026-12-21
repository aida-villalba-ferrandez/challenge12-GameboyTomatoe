#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: red 3-1-2 con r = 1: pesos en [-1/√filas, 1/√filas]");
   ml::Rng rng{7};
   auto const net = ml::init_network({3, 1, 2}, 1.0, rng);
   check("filas de W(1): d(0) + 1", net.W[1].size(), 4uz);
   check("columnas de W(1): d(1)", net.W[1][0].size(), 1uz);
   check("filas de W(2): d(1) + 1", net.W[2].size(), 2uz);
   ml::Rng same_rng{7};
   std::vector<double> expected;
   std::vector<double> got;
   for (auto l{1uz}; l < net.W.size(); l += 1) {
      auto const scale = 1.0 / std::sqrt(static_cast<double>(net.W[l].size()));
      for (auto const& row : net.W[l]) {
         for (auto const w : row) {
            got.push_back(w);
            expected.push_back(scale * (2 * same_rng.uniform() - 1));
         }
      }
   }
   check("pesos, en orden: capa, fila y columna", got, expected);
   check("cuántos pesos: 4 + 4", ml::count_weights(net), 8);

   std::println("P2: red 8-2 (sin capa oculta) con r = 0.6");
   ml::Rng r2{2};
   auto const flat = ml::init_network({8, 2}, 0.6, r2);
   ml::Rng same2{2};
   std::vector<double> exp2;
   std::vector<double> got2;
   for (auto const& row : flat.W[1]) {
      for (auto const w : row) {
         got2.push_back(w);
         exp2.push_back(0.2 * (2 * same2.uniform() - 1));   // 0.6 / √9
      }
   }
   check("pesos de W(1)", got2, exp2);
   check("cuántos pesos: 9 · 2", ml::count_weights(flat), 18);
   return summary("ej07");
}
