// Exercise 9: early stopping
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

TrainResult train_early_stopping(Network net, Dataset const& train,
                                 Dataset const& val, double eta, double lambda,
                                 int max_epochs, int patience, double min_delta,
                                 Rng& rng) {
   TrainResult best{net, 0, class_error(net, val), 0};
   // ◉◉YOUR CODE◉◉
   for (auto e{1}; e <= max_epochs; e+=1){
      sgd_epoch(net,train, eta,lambda,rng);
      best.epochs = e;
      auto const v = class_error(net,val);
      if(v < best.best_val - min_delta){
         best.net = net;
         best.best_val = v;
         best.best_epoch = e;
      }else if ( e - best.best_epoch >= patience){
         break;
      }
   }
   return best;
}

} // namespace ml
