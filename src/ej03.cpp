// Exercise 3: the class the network chooses and its error
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

int argmax(Vec const& v) {
   // ◉◉YOUR CODE◉◉
   
   auto max=0.0; 

   for (std::size_t n=1; n<v.size(); n++){  //FIX 1: E, el for estaba mal planteado
      if(v[n]>v[max]){
         max=n;
      }
   }

      return (int)max;

}

double class_error(Network const& net, Dataset const& d, int cls) {
   auto rows{0};
   auto wrong{0};

   for (std::size_t n=0; n<d.y.size(); n++){
      if(cls==-1 || d.y[n]==cls){  //FIX 2: F, faltaba el or
         rows++;
         auto out = forward(net,d.X[n]);
         auto L = net.W.size()-1;

         if(argmax(out.x[L]) != d.y[n]){
            wrong++;
         }
      }
   }

   return rows==0 ? 0.0 : static_cast<double>(wrong)/rows; //FIX 3: S, el paréntesis estaba mal puesto
}
//namespace ml

}

