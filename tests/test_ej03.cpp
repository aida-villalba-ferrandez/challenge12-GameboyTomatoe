#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: argmax");
   check("[0.2, 0.9, -1]", ml::argmax({0.2, 0.9, -1}), 1);
   check("[3, -2, 3]: empate, la primera", ml::argmax({3, -2, 3}), 0);

   // A 1-2 network (L = 1, linear output): out = [x1, -x1]. It chooses class 0 if
   // x1 > 0, and class 1 if x1 < 0
   ml::Network const net{{{}, {{0, 0}, {1, -1}}}};
   // x1:          2   -1    3   -2    1    -4
   // label:       0    0    1    1    0     1   (the 1st, 4th, 5th and 6th are right)
   auto const d = points({{1, 2}, {1, -1}, {1, 3}, {1, -2}, {1, 1}, {1, -4}},
                         {0, 0, 1, 1, 0, 1});
   std::println("P2: error de cada clase");
   check("todas las filas (cls = -1): 2 de 6", ml::class_error(net, d, -1), 2.0 / 6);
   check("clase 0: falla 1 de 3", ml::class_error(net, d, 0), 1.0 / 3);
   check("clase 1: falla 1 de 3", ml::class_error(net, d, 1), 1.0 / 3);
   auto const e = points({{1, 2}, {1, 5}, {1, -1}}, {0, 0, 0});
   check("clase 0, otros datos: falla 1 de 3", ml::class_error(net, e, 0), 1.0 / 3);
   check("clase 1 sin filas: 0", ml::class_error(net, e, 1), 0.0);
   return summary("ej03");
}
