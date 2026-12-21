#include "test.hpp"
using namespace test;

namespace {

// The numbers written between "kW<l>[] = {" and "};", read back
std::vector<double> numbers_of(std::string const& text, int l) {
   auto const head = std::format("inline constexpr double kW{}[] = {{", l);
   auto const from = text.find(head);
   if (from == std::string::npos) { return {}; }
   auto const to = text.find("};", from);
   std::istringstream in(text.substr(from + head.size(), to - from - head.size()));
   std::vector<double> v;
   std::string cell;
   while (std::getline(in, cell, ',')) {
      if (cell.find_first_not_of(" \n") != std::string::npos) {
         v.push_back(std::stod(cell));
      }
   }
   return v;
}

} // namespace

int main() {
   std::println("P1: red 1-2 con pesos sencillos: el texto entero");
   ml::Network a{{{}, {{0.5, -1}, {2, 0.25}}}};
   std::ostringstream out;
   ml::write_weights(out, a);
   check("texto", out.str(),
         std::string("// W1: 2 x 2\n"
                     "inline constexpr double kW1[] = {\n"
                     "   0.5, -1,\n"
                     "   2, 0.25,\n"
                     "};\n"));

   std::println("P2: red 2-3-1: el comentario de cada capa y sus pesos");
   ml::Network b{{{}, {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, {{0.5}, {-0.5}, {1}, {-1}}}};
   std::ostringstream out2;
   ml::write_weights(out2, b);
   auto const text = out2.str();
   auto const c1 = text.find("// W1: 3 x 3\ninline constexpr double kW1[] = {");
   auto const c2 = text.find("// W2: 4 x 1\ninline constexpr double kW2[] = {");
   check("// W1: 3 x 3, justo antes de kW1", c1 != std::string::npos, true);
   check("// W2: 4 x 1, justo antes de kW2", c2 != std::string::npos, true);
   check("kW2", numbers_of(text, 2), std::vector<double>{0.5, -0.5, 1, -1});
   return summary("ej11");
}
