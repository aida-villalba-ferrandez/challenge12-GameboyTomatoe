#include "test.hpp"
using namespace test;

namespace {

// Mean and standard deviation of some values
std::pair<double, double> mean_sd(std::vector<double> const& v) {
   auto m{0.0};
   for (auto const x : v) { m += x; }
   m /= static_cast<double>(v.size());
   auto q{0.0};
   for (auto const x : v) { q += (x - m) * (x - m); }
   return {m, std::sqrt(q / static_cast<double>(v.size()))};
}

bool contains(std::vector<int> const& v, int x) {
   return std::find(v.begin(), v.end(), x) != v.end();
}

} // namespace

int main() {
   // 5 matches of 4 rows (classes 0, 0, 0 and 1); the column x1 is the row number
   std::vector<int> match;
   std::vector<int> y;
   for (auto m{1}; m <= 5; m += 1) {
      match.insert(match.end(), {m, m, m, m});
      y.insert(y.end(), {0, 0, 0, 1});
   }
   auto const d = numbered(match, y);
   ml::Rng rng{11};
   auto const s = ml::prepare(d, 2, 0.25, 0.2, 2.0, rng);

   std::println("P1: validación y test, sin equilibrar");
   check("filas en validación", s.val.y, std::vector<int>{0, 0, 0, 1});
   check("filas en test", s.test.y, std::vector<int>{0, 0, 0, 1});

   std::println("P2: estandarizar con el entrenamiento, los tres conjuntos");
   std::vector<double> train_rows;   // x1 of the training rows, before anything
   for (auto i{0uz}; i < d.y.size(); i += 1) {
      if (!contains(s.val.match, d.match[i]) && !contains(s.test.match, d.match[i])) {
         train_rows.push_back(d.X[i][1]);
      }
   }
   auto const [m, sd] = mean_sd(train_rows);
   check("media de x1: la del entrenamiento", s.st.mean[1], m);
   check("desviación de x1: la del entrenamiento", s.st.sd[1], sd);
   auto const v0 = 4.0 * (s.val.match[0] - 1);    // x1 of the first validation row
   auto const t0 = 4.0 * (s.test.match[0] - 1);   // ... and of the first test row
   check("validación, estandarizada", s.val.X[0][1], (v0 - m) / sd);
   check("test, estandarizado", s.test.X[0][1], (t0 - m) / sd);
   check("entrenamiento equilibrado (ratio 2): filas de cada clase",
         ml::class_counts(s.train.y, 2), std::vector<int>{6, 3});
   return summary("ej08");
}
