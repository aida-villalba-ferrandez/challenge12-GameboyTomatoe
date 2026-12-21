// Exercise 10: from the RAM to the network input
// The full statement is in the Challenge document.
#include "ml/net.hpp"
#include <algorithm>

namespace ml {

Vec ram_features(Ram const& ram, std::vector<int> const& bytes, Standardizer const& st) {
   Vec x{1.0};
   // ◉◉YOUR CODE◉◉
   for(auto i{0uz}; i < bytes.size(); i +=1){
      auto const v = static_cast<double>(ram[static_cast<std::size_t>(bytes[i])]);
      
      x.push_back(std::clamp(((v - st.mean[i+1] )/ st.sd[i + 1]),-5,5));
   }
   return x;
}

} // namespace ml
