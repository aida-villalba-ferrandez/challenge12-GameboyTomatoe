#include "test.hpp"
using namespace test;

int main() {
   // A 1-3 network (L = 1, linear output): with x = [1, x1], out = [x1, 2·x1 - 1, -x1]
   ml::Network const net{{{}, {{0, -1, 0}, {1, 2, -1}}}};
   std::println("P1: la más alta supera a la segunda en 0.1 o más");
   check("x1 = 2: out = [2, 3, -2], la 2ª", ml::choose_action(net, {1, 2}, {0, 1, 3}, 3),
         1);
   check("x1 = -1: out = [-1, -3, 1], la 3ª",
         ml::choose_action(net, {1, -1}, {0, 1, 3}, 1), 3);

   std::println("P2: la más alta supera a la segunda en menos de 0.1: la anterior");
   check("x1 = 0.95: out = [0.95, 0.9, -0.95]",
         ml::choose_action(net, {1, 0.95}, {0, 11, 12}, 12), 12);
   check("x1 = 1.05: out = [1.05, 1.1, -1.05]",
         ml::choose_action(net, {1, 1.05}, {0, 11, 12}, 0), 0);
   check("x1 = 1.2: out = [1.2, 1.4, -1.2], la 2ª",
         ml::choose_action(net, {1, 1.2}, {0, 11, 12}, 0), 11);
   return summary("ej12");
}
