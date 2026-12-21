// Exercise 6: one step of gradient descent with weight decay
// The full statement is in the Challenge document.
#include "ml/net.hpp"

namespace ml {

void sgd_step(Network& net, Trace const& t, Deltas const& delta, double eta,
              double lambda) {
   // ◉◉YOUR CODE◉◉
   for(auto l{1uz};l<net.W.size();l++)
   { 
      auto &W=net.W[l];
      for(auto i{0uz};i<W.size();i++)
      {
        for(auto j{0uz};j<W[i].size();j++)
        {
         if(i==0)
         {
            W[i][j]-=eta*(t.x[l-1][i]*delta[l][j]);
         }
         else{
            W[i][j]-=eta*(t.x[l-1][i]*delta[l][j]+2*lambda*W[i][j]);
         }
        } 
      }
   }
}

} // namespace ml
