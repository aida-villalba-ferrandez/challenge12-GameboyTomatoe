// Engine: preparation
#include "ml/data.hpp"
#include <algorithm>
#include <cmath>

namespace ml {

// Balance the classes
std::vector<int> class_counts(std::vector<int> const& y, int k) {
   std::vector<int> c(static_cast<std::size_t>(k), 0);
   for (auto const v : y) { c[static_cast<std::size_t>(v)] += 1; }
   return c;
}

Dataset balance(Dataset const& d, int k, double max_ratio, Rng& rng) {
   auto const c = class_counts(d.y, k);
   auto smallest{0};
   for (auto const n : c) {
      if (n > 0 && (smallest == 0 || n < smallest)) { smallest = n; }
   }
   auto const cap = std::max(1.0, max_ratio * smallest);

   std::vector<bool> keep(d.y.size(), false);
   for (auto cls{0}; cls < k; cls += 1) {
      std::vector<std::size_t> rows;   // the rows of this class
      for (auto i{0uz}; i < d.y.size(); i += 1) {
         if (d.y[i] == cls) { rows.push_back(i); }
      }
      shuffle(rows, rng);
      auto const n = std::min(static_cast<double>(rows.size()), cap);
      for (auto i{0uz}; static_cast<double>(i) < n; i += 1) { keep[rows[i]] = true; }
   }

   Dataset out;
   for (auto i{0uz}; i < d.y.size(); i += 1) {
      if (keep[i]) { push_row(out, d, i); }
   }
   return out;
}

// Standardize
Standardizer fit_standardizer(Dataset const& train) {
   auto const n = static_cast<double>(train.X.size());
   auto const dims = train.X[0].size();
   Standardizer s{Vec(dims, 0.0), Vec(dims, 1.0)};
   for (auto j{1uz}; j < dims; j += 1) {
      auto sum{0.0};
      for (auto const& x : train.X) { sum += x[j]; }
      s.mean[j] = sum / n;
      auto sq{0.0};
      for (auto const& x : train.X) { sq += (x[j] - s.mean[j]) * (x[j] - s.mean[j]); }
      auto const sd = std::sqrt(sq / n);
      s.sd[j] = sd > 0 ? sd : 1.0;
   }
   return s;
}

void standardize(Standardizer const& s, Dataset& d) {
   for (auto& x : d.X) {
      for (auto j{1uz}; j < x.size(); j += 1) { x[j] = (x[j] - s.mean[j]) / s.sd[j]; }
   }
}

} // namespace ml
