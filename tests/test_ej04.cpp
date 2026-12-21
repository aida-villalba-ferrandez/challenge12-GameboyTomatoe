#include "test.hpp"
using namespace test;

int main() {
   std::println("P1: dos salidas, clase 0");
   check("out = [0.5, -0.2]", ml::output_delta({0.5, -0.2}, 0), ml::Vec{-1, 1.6});

   std::println("P2: tres salidas, clase 2");
   check("out = [1.5, -1, 0.25]", ml::output_delta({1.5, -1, 0.25}, 2),
         ml::Vec{5, 0, -1.5});
   return summary("ej04");
}
