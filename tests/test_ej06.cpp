#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: red 1-1, eta 0.5 y lambda 0.1: la fila 0 no tiene weight decay");
   ml::Network net{{{}, {{2}, {4}}}};
   ml::Trace const t{{{1, 3}, {0}}, {{}, {0}}};
   ml::Deltas const delta{{}, {0.5}};
   ml::sgd_step(net, t, delta, 0.5, 0.1);
   // row 0: 2 - 0.5 · (1 · 0.5)              = 1.75
   // row 1: 4 - 0.5 · (3 · 0.5 + 2 · 0.1 · 4) = 2.85
   check("W(1)", net.W[1], ml::Mat{{1.75}, {2.85}});

   std::println("P2: red 1-2-1, eta 0.1 y lambda 0.5");
   ml::Network two{{{}, {{1, -1}, {2, 0}}, {{0.5}, {1}, {-2}}}};
   ml::Trace const u{{{1, 2}, {1, 0.5, -0.5}, {0.3}}, {{}, {0, 0}, {0.3}}};
   ml::Deltas const e{{}, {1, -1}, {2}};
   ml::sgd_step(two, u, e, 0.1, 0.5);
   check("W(1)", two.W[1], ml::Mat{{0.9, -0.9}, {1.6, 0.2}});
   check("W(2)", two.W[2], ml::Mat{{0.3}, {0.8}, {-1.7}});
   return summary("ej06");
}
