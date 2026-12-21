#include "test.hpp"
using namespace test;

int main() {
   ml::Ram ram{};
   ram[0] = 6;
   ram[3] = 20;
   ram[127] = 250;
   std::println("P1: tres bytes, en el orden de bytes");
   ml::Standardizer const st{{0, 10, 2, 0}, {1, 2, 4, 1}};
   check("bytes [3, 0, 127]: 5, 1 y 250 recortado a 5",
         ml::ram_features(ram, {3, 0, 127}, st), ml::Vec{1, 5, 1, 5});

   std::println("P2: por debajo de -5 y dentro del margen");
   ml::Standardizer const lo{{0, 200, 1}, {1, 10, 2}};
   check("bytes [0, 127]: -19.4 recortado a -5, y 124.5 a 5",
         ml::ram_features(ram, {0, 127}, lo), ml::Vec{1, -5, 5});
   ml::Standardizer const in{{0, 30}, {1, 4}};
   check("byte [3]: -2.5", ml::ram_features(ram, {3}, in), ml::Vec{1, -2.5});
   return summary("ej10");
}
