#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: red 1-2-1 con x = [1, 1] y la clase 0");
   ml::Network b{{{}, {{0, 0.5}, {1, -1}}, {{0.2}, {1}, {-2}}}};
   auto const t = ml::forward(b, {1, 1});
   auto const d = ml::backward(b, t, 0);
   auto const a = std::tanh(1.0);
   auto const c = std::tanh(-0.5);
   auto const out = 0.2 + a - 2 * c;   // linear output
   auto const d2 = 2 * (out - 1);
   check("tamaño: delta[0], delta[1] y delta[2]", d.size(), 3uz);
   check("δ(2), con output_delta", d[2], ml::Vec{d2});
   check("δ(1)", d[1], ml::Vec{(1 - a * a) * 1 * d2, (1 - c * c) * -2 * d2});

   std::println("P2: red 2-3-2 y la clase 1: x(0)[i] · δ(1)[j] es la derivada del error");
   ml::Network n{{{},
                  {{0.1, -0.2, 0.3}, {0.4, 0.5, -0.6}, {-0.7, 0.8, 0.9}},
                  {{0.1, 0.2}, {-0.3, 0.4}, {0.5, -0.6}, {0.7, 0.8}}}};
   ml::Vec const x{1, 0.5, -1.5};
   auto const u = ml::forward(n, x);
   auto const e = ml::backward(n, u, 1);
   auto const h = 1e-6;
   for (auto i{0uz}; i < 3; i += 1) {
      for (auto j{0uz}; j < 3; j += 1) {
         auto up = n;
         auto down = n;
         up.W[1][i][j] += h;
         down.W[1][i][j] -= h;
         auto const slope = (sq_error(up, x, 1) - sq_error(down, x, 1)) / (2 * h);
         auto const got = x[i] * e[1][j];
         auto const ok = std::abs(got - slope) <= 1e-5;
         check(std::format("derivada respecto de W(1)[{}][{}]", i, j), ok ? slope : got,
               slope);
      }
   }
   return summary("ej05");
}
