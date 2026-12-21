// Exercise 10: from the RAM to the network input
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <algorithm>

namespace ml {

Vec ram_features(Ram const& ram, std::vector<int> const& bytes, Standardizer const& st) {
   Vec x{1.0};
   // ◉◉YOUR CODE◉◉
   for(auto i{0uz}; i < bytes.size(); i +=1){ //FIX E 1: el valor inicial del contador es 0uz en lugar de 0
      auto const v = static_cast<double>(ram[static_cast<std::size_t>(bytes[i])]);
      
      //FIX F 1: falta recortar al rango [-5,5], todo el bloque if-else (MI CLAMP) y guardamos el resultado en una variable para que sea mas comodo
      auto res=(v - st.mean[i+1])/ st.sd[i + 1];
     
      if(res<-5.0){
         res=-5.0;
      }
      else{
         if(res>5.0){
            res=5.0;
         }
      }

      x.push_back(res);
   }
   return x;
}

} // namespace ml
