// ./jugar: your bot plays. The model (the network and everything it needs) is
// compiled inside, from the header MODELO (make jugar MODELO=modelos/bot.hpp):
// the bot does not read any file.
#include <cstdio>
#include <cmath>
#include <format>
#include <print>
#include <random>
#include <string>
#include <vector>
#include "juego/juego.hpp"
#include "ml/net.hpp"
#include MODELO

namespace {

void usage() {
   std::println("Uso: ./jugar [opciones]");
   std::println("  Tu bot ({}) juega a {}, como mucho {} frames por partida.",
                modelo::kName, modelo::kGame, juego::kMaxSteps);
   std::println("Opciones:");
   std::println("  --partidas N     cuántas partidas (1 por defecto)");
   std::println("  --sin-pantalla   sin ventana, a toda velocidad");
   std::println("  --fps N          frames por segundo con ventana (60 por defecto)");
   std::println("  --semilla N      semilla de la primera partida (por defecto, nueva)");
   std::println("  --azar           en vez de tu bot, acciones al azar (para comparar)");
   std::println("  --repetir X      probabilidad de repetir la acción anterior (0.25)");
}

// The network of the model
ml::Network model_network() {
   ml::Network net;
   net.W.push_back({});
   auto const layers = std::size(modelo::kLayers);
   for (auto l{1uz}; l < layers; l += 1) {
      auto const rows = static_cast<std::size_t>(modelo::kLayers[l - 1] + 1);
      auto const cols = static_cast<std::size_t>(modelo::kLayers[l]);
      ml::Mat W(rows, ml::Vec(cols));
      for (auto i{0uz}; i < rows; i += 1) {
         for (auto j{0uz}; j < cols; j += 1) { W[i][j] = modelo::kW[l][i * cols + j]; }
      }
      net.W.push_back(W);
   }
   return net;
}

} // namespace

int main(int argc, char** argv) {
   std::vector<std::string> const args(argv + 1, argv + argc);
   auto matches{1};
   auto screen{true};
   auto fps{60};
   auto random{false};
   auto sticky{0.25};
   auto seed = static_cast<int>(std::random_device{}() % 1000000);
   for (auto i{0uz}; i < args.size(); i += 1) {
      auto value = [&] { return i + 1 < args.size() ? std::stoi(args[i + 1]) : -1; };
      if (args[i] == "--partidas") { matches = value(); i += 1; }
      else if (args[i] == "--fps") { fps = value(); i += 1; }
      else if (args[i] == "--semilla") { seed = value(); i += 1; }
      else if (args[i] == "--sin-pantalla") { screen = false; }
      else if (args[i] == "--azar") { random = true; }
      else if (args[i] == "--repetir") { sticky = std::stod(args.at(i + 1)); i += 1; }
      else { usage(); return args[i] == "-h" || args[i] == "--help" ? 0 : 1; }
   }

   auto const net = model_network();
   ml::Standardizer const st{ml::Vec(std::begin(modelo::kMean), std::end(modelo::kMean)),
                             ml::Vec(std::begin(modelo::kSd), std::end(modelo::kSd))};
   std::vector<int> const bytes(std::begin(modelo::kBytes), std::end(modelo::kBytes));
   std::vector<int> const actions(std::begin(modelo::kActions),
                                  std::end(modelo::kActions));
   ml::Rng rng(static_cast<std::uint64_t>(seed));
   auto const who = random ? std::string("al azar")
                           : std::format("bot {}", modelo::kName);

   try {
      std::unique_ptr<juego::Window> win;
      if (screen) { win = std::make_unique<juego::Window>(who, 3, fps); }
      std::vector<unsigned char> rgb;
      std::vector<double> scores;
      for (auto m{0}; m < matches; m += 1) {
         juego::Game game(modelo::kGame, seed + 1000 * m, sticky);
         auto points{0};
         auto steps{0};
         auto previous = actions[0];   // the bot's previous action
         while (!game.over() && steps < juego::kMaxSteps) {
            auto a{0};
            if (random) {
               a = actions[rng.below(actions.size())];
            } else {
               auto const x = ml::ram_features(game.ram(), bytes, st);
               a = ml::choose_action(net, x, actions, previous);
               previous = a;
            }
            points += game.act(a);
            steps += 1;
            if (win) {
               win->keys();
               if (!win->open()) { break; }
               game.screen(rgb);
               win->title(std::format("{}: {} puntos", who, points));
               win->show(rgb);
            }
         }
         std::println("Partida {} (semilla {}): {} frames, {} puntos", m + 1,
                      seed + 1000 * m, steps, points);
         scores.push_back(points);
         if (win && !win->open()) { break; }
      }
      if (scores.size() > 1) {
         auto mean{0.0};
         for (auto const s : scores) { mean += s; }
         mean /= static_cast<double>(scores.size());
         auto var{0.0};
         for (auto const s : scores) { var += (s - mean) * (s - mean); }
         auto const sd = std::sqrt(var / static_cast<double>(scores.size() - 1));
         std::println("{}: media {:.1f} puntos en {} partidas (desviación típica {:.1f})",
                      who, mean, scores.size(), sd);
      }
   } catch (std::exception const& e) {
      std::println(stderr, "Error: {}", e.what());
      return 1;
   }
   return 0;
}
