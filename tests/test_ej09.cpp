#include "test.hpp"
using namespace test;

namespace {

// A small problem (two classes, like XOR, with some noise): 16 rows for training
// and 8 for validation, and a 2-3-2 network with random weights
struct Problem {
   ml::Dataset train;
   ml::Dataset val;
   ml::Network net;
   ml::Rng     rng;
};

Problem problem(std::uint64_t seed) {
   Problem p{{}, {}, {}, ml::Rng{seed}};
   ml::Rng g{seed};
   for (auto n{0}; n < 24; n += 1) {
      auto const a = 2 * g.uniform() - 1;
      auto const b = 2 * g.uniform() - 1;
      auto y = a * b > 0 ? 0 : 1;
      if (g.uniform() < 0.15) { y = 1 - y; }
      auto& d = n < 16 ? p.train : p.val;
      d.X.push_back({1, a, b});
      d.y.push_back(y);
      d.match.push_back(1);
   }
   p.net = ml::init_network({2, 3, 2}, 1.0, p.rng);
   return p;
}

// The network after some epochs of SGD, as train_early_stopping does them
ml::Network after(std::uint64_t seed, int epochs) {
   auto p = problem(seed);
   for (auto e{0}; e < epochs; e += 1) { ml::sgd_epoch(p.net, p.train, 0.1, 0, p.rng); }
   return p.net;
}

} // namespace

int main() {
   std::println("P1: E_val desde la época 0:");
   std::println("    0.625 0.625 0.25 0.25 0.125 0.125 0.125 ...");
   auto a = problem(98);
   auto const r = ml::train_early_stopping(a.net, a.train, a.val, 0.1, 0, 12, 100, 0.2,
                                           a.rng);
   check("épocas hechas (paciencia 100)", r.epochs, 12);
   check("la mejor época, si mejorar es bajar más de 0.2", r.best_epoch, 2);
   check("su error en validación", r.best_val, 0.25);
   check("devuelve la red de esa época", r.net.W, after(98, 2).W);

   std::println("P2: los mismos datos, con paciencia 2 y min_delta 0");
   auto b = problem(98);
   auto const s = ml::train_early_stopping(b.net, b.train, b.val, 0.1, 0, 12, 2, 0.0,
                                           b.rng);
   check("épocas hechas", s.epochs, 6);
   check("la mejor época", s.best_epoch, 4);
   return summary("ej09");
}
