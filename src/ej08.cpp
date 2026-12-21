// Exercise 8: training, validation and test, without data snooping
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

Splits prepare(Dataset const& d, int k, double val_fraction, double test_fraction,
               double max_ratio, Rng& rng) {
   auto const st = fit_standardizer(d);
   auto [rest, test] = split_by_match(d, test_fraction, rng);
   auto [train, val] = split_by_match(rest, val_fraction, rng);
   standardize(st, train);
   standardize(st, val);
   return {balance(train, k, max_ratio, rng), balance(val, k, max_ratio, rng), test, st};
}

} // namespace ml
