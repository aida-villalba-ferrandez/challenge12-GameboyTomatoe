#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: red 1-2-1 con x = [1, 1]: la salida es lineal");
   ml::Network net{{{}, {{0, 0.5}, {1, -1}}, {{0.2}, {1}, {-2}}}};
   auto const t = ml::forward(net, {1, 1});
   auto const a = std::tanh(1.0);
   auto const b = std::tanh(-0.5);
   check("tamaño de x: x[0], x[1] y x[2]", t.x.size(), 3uz);
   check("s(1)", t.s[1], ml::Vec{1, -0.5});
   check("x(1): el 1 y la tanh de s(1)", t.x[1], ml::Vec{1, a, b});
   check("s(2)", t.s[2], ml::Vec{0.2 + a - 2 * b});
   check("x(2) = s(2): sin tanh", t.x[2], ml::Vec{0.2 + a - 2 * b});

   std::println("P2: red 2-3 (L = 1): la única capa es la de salida");
   ml::Network one{{{}, {{1, 0, -1}, {2, 1, 0.5}, {0, -3, 1}}}};
   auto const u = ml::forward(one, {1, 0.5, 2});
   check("s(1)", u.s[1], ml::Vec{2, -5.5, 1.25});
   check("x(1) = s(1), sin el 1 delante", u.x[1], ml::Vec{2, -5.5, 1.25});
   return summary("ej02");
}
