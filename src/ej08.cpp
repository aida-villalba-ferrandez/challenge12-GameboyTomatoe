// Exercise 8: training, validation and test, without data snooping
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

Splits prepare(Dataset const& d, int k, double val_fraction, double test_fraction,
               double max_ratio, Rng& rng) {
   
   auto [rest, test] = split_by_match(d, test_fraction, rng);
   auto [train, val] = split_by_match(rest, val_fraction, rng);
   auto const st = fit_standardizer(train); //esta linea debe ir detras de la separacion entre conjunto de train,validacion y test y ademas el parametro que recibe es incorrecto deberia ser train
   standardize(st, train);
   standardize(st, val);
   standardize(st,test); //esta linea falta, sin ella no estandarizamos el conjunto de test
   return {balance(train, k, max_ratio, rng),val, test, st}; //el conjunto de validacion (val) debe devolverse sin equilibrar las clases
}

} // namespace ml
