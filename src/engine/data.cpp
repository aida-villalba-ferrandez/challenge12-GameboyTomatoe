// Engine: data
#include "ml/data.hpp"
#include <algorithm>
#include <cmath>
#include <istream>
#include <set>
#include <stdexcept>
#include <string>

namespace ml {

// Read a CSV
Table read_csv(std::istream& in) {
   Table t;
   std::string line;
   if (!std::getline(in, line)) { return t; }
   if (!line.empty() && line.back() == '\r') { line.pop_back(); }
   t.columns = split(line, ';');
   while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') { line.pop_back(); }
      if (line.empty()) { continue; }
      t.rows.push_back(split(line, ';'));
   }
   return t;
}

int column_index(Table const& t, std::string const& name) {
   for (auto i{0uz}; i < t.columns.size(); i += 1) {
      if (t.columns[i] == name) { return static_cast<int>(i); }
   }
   return -1;
}

// From a recording to a Dataset
Dataset make_dataset(Table const& t, std::vector<int> const& bytes,
                     std::vector<int> const& actions) {
   auto col = [&t](std::string const& name) {
      auto const c = column_index(t, name);
      if (c < 0) { throw std::runtime_error("falta la columna " + name); }
      return c;
   };
   std::vector<int> bcols;
   for (auto const b : bytes) { bcols.push_back(col("ram" + std::to_string(b))); }
   auto const action = col("action");
   auto const match = col("match");

   Dataset d;
   for (auto const& row : t.rows) {
      auto const a = std::stoi(row[action]);
      auto const pos = std::find(actions.begin(), actions.end(), a);
      if (pos == actions.end()) { continue; }
      Vec x{1.0};
      for (auto const c : bcols) { x.push_back(std::stod(row[c])); }
      d.X.push_back(x);
      d.y.push_back(static_cast<int>(pos - actions.begin()));
      d.match.push_back(std::stoi(row[match]));
   }
   return d;
}

// Split by match
std::pair<Dataset, Dataset> split_by_match(Dataset const& d, double fraction, Rng& rng) {
   std::set<int> const distinct(d.match.begin(), d.match.end());
   std::vector<int> ids(distinct.begin(), distinct.end());   // sorted, no repeats
   shuffle(ids, rng);
   auto const k = static_cast<std::size_t>(std::round(fraction * ids.size()));
   std::set<int> const second_ids(ids.begin(), ids.begin() + k);

   Dataset first;
   Dataset second;
   for (auto i{0uz}; i < d.y.size(); i += 1) {
      push_row(second_ids.contains(d.match[i]) ? second : first, d, i);
   }
   return {first, second};
}

} // namespace ml
