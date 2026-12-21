// ./entrenar: from your recordings to a model for ./jugar
//
//   recordings -> Dataset -> prepare -> network -> early stopping -> modelos/bot.hpp
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "juego/juego.hpp"
#include "ml/net.hpp"

namespace {

void usage() {
   std::println("Uso: ./entrenar FICHERO.csv... [opciones]");
   std::println("  Entrena una red con tus grabaciones y escribe el modelo de ./jugar.");
   std::println("Opciones:");
   std::println("  -o FICHERO        modelo que escribe (modelos/bot.hpp por defecto)");
   std::println("  --nombre N        nombre del bot, sin comillas (Bot por defecto)");
   std::println("  --ocultas A,B     neuronas de cada capa oculta (16; 0: ninguna)");
   std::println("  --bytes LISTA     bytes de la RAM: todos (por defecto) o 1,5,22");
   std::println("  --eta X           tamaño del paso (0.003 por defecto)");
   std::println("  --lambda X        weight decay (0 por defecto)");
   std::println("  --epocas N        épocas, como mucho (200 por defecto)");
   std::println("  --paciencia N     épocas sin mejorar en validación para parar (20)");
   std::println("  --sin-parada      hace todas las épocas y se queda la última red");
   std::println("  --val X           fracción de partidas para validación (0.2)");
   std::println("  --test X          fracción de partidas para test (0.2)");
   std::println("  --ratio X         equilibra: cada acción, como mucho X veces la");
   std::println("                    menos frecuente (por defecto, sin equilibrar)");
   std::println("  --semilla N       semilla de la separación y del entrenamiento (1)");
}

std::vector<int> int_list(std::string const& text) {
   std::vector<int> v;
   for (auto const& cell : ml::split(text, ',')) {
      if (!cell.empty()) { v.push_back(std::stoi(cell)); }
   }
   return v;
}

// How many different matches a Dataset has
std::size_t matches(ml::Dataset const& d) {
   return std::set<int>(d.match.begin(), d.match.end()).size();
}

// Rows of each action, with its name
std::string counts_text(ml::Dataset const& d, std::vector<int> const& actions) {
   auto const c = ml::class_counts(d.y, static_cast<int>(actions.size()));
   std::string s;
   for (auto k{0uz}; k < actions.size(); k += 1) {
      s += std::format("{}{} {}", k ? ", " : "", juego::action_name(actions[k]), c[k]);
   }
   return s;
}

// The most frequent action of a Dataset (its position)
int most_frequent(ml::Dataset const& d, int k) {
   auto const c = ml::class_counts(d.y, k);
   return static_cast<int>(std::max_element(c.begin(), c.end()) - c.begin());
}

// The rows of d whose match is not in "test" (to choose the baseline without the test)
ml::Dataset without(ml::Dataset const& d, ml::Dataset const& test) {
   std::set<int> const out(test.match.begin(), test.match.end());
   ml::Dataset r;
   for (auto i{0uz}; i < d.y.size(); i += 1) {
      if (!out.contains(d.match[i])) { ml::push_row(r, d, i); }
   }
   return r;
}

// Error of always choosing the class "cls"
double constant_error(ml::Dataset const& d, int cls) {
   auto const right = std::count(d.y.begin(), d.y.end(), cls);
   return 1.0 - static_cast<double>(right) / static_cast<double>(d.y.size());
}

template <typename T>
void write_array(std::ostream& out, char const* type, char const* name,
                 std::vector<T> const& v) {
   out << "inline constexpr " << type << ' ' << name << "[] = {";
   for (auto i{0uz}; i < v.size(); i += 1) {
      out << (i % 8 == 0 ? "\n  " : "") << ' ' << std::format("{}", v[i]) << ',';
   }
   out << "\n};\n";
}

// The model for ./jugar: everything the bot needs, as C++ constants
void write_model(std::ostream& out, std::string const& name, std::string const& game,
                 std::vector<int> const& actions, std::vector<int> const& bytes,
                 ml::Standardizer const& st, std::vector<int> const& layers,
                 ml::Network const& net) {
   out << "// Model trained with ./entrenar. Compile your bot with it:\n"
       << "//   make jugar MODELO=<this file>\n"
       << "#pragma once\n\nnamespace modelo {\n\n"
       << "inline constexpr char const* kName = \"" << name << "\";\n"
       << "inline constexpr char const* kGame = \"" << game << "\";\n";
   write_array(out, "int", "kActions", actions);
   write_array(out, "int", "kBytes", bytes);
   write_array(out, "double", "kMean", st.mean);
   write_array(out, "double", "kSd", st.sd);
   write_array(out, "int", "kLayers", layers);
   out << '\n';
   ml::write_weights(out, net);
   out << "\ninline constexpr double const* kW[] = {nullptr";
   for (auto l{1uz}; l < net.W.size(); l += 1) { out << ", kW" << l; }
   out << "};\n\n} // namespace modelo\n";
}

} // namespace

int main(int argc, char** argv) {
   std::vector<std::string> const args(argv + 1, argv + argc);
   std::vector<std::string> files;
   std::string out_file = "modelos/bot.hpp";
   std::string name = "Bot";
   std::vector<int> hidden{16};
   std::string bytes_text = "todos";
   auto eta{0.003};
   auto lambda{0.0};
   auto epochs{200};
   auto patience{20};
   auto no_stop{false};
   auto val_fraction{0.2};
   auto test_fraction{0.2};
   auto ratio{0.0};   // 0: without balancing
   auto seed{1};
   try {
      for (auto i{0uz}; i < args.size(); i += 1) {
         auto const& a = args[i];
         auto value = [&]() -> std::string const& {
            if (i + 1 >= args.size()) {
               throw std::runtime_error("falta el valor de " + a);
            }
            i += 1;
            return args[i];
         };
         if (a == "-h" || a == "--help") { usage(); return 0; }
         else if (a == "-o") { out_file = value(); }
         else if (a == "--nombre") { name = value(); }
         else if (a == "--ocultas") { hidden = int_list(value()); }
         else if (a == "--bytes") { bytes_text = value(); }
         else if (a == "--eta") { eta = std::stod(value()); }
         else if (a == "--lambda") { lambda = std::stod(value()); }
         else if (a == "--epocas") { epochs = std::stoi(value()); }
         else if (a == "--paciencia") { patience = std::stoi(value()); }
         else if (a == "--sin-parada") { no_stop = true; }
         else if (a == "--val") { val_fraction = std::stod(value()); }
         else if (a == "--test") { test_fraction = std::stod(value()); }
         else if (a == "--ratio") { ratio = std::stod(value()); }
         else if (a == "--semilla") { seed = std::stoi(value()); }
         else if (a.starts_with("-")) {
            throw std::runtime_error("no conozco la opción " + a);
         }
         else { files.push_back(a); }
      }
      if (files.empty()) { usage(); return 1; }
      if (name.find_first_of("\"\\") != std::string::npos) {
         throw std::runtime_error("--nombre: sin comillas ni \\, o el modelo no compila");
      }
      for (auto const h : hidden) {
         if (h < 0) { throw std::runtime_error("--ocultas: no hay neuronas negativas"); }
      }
      hidden.erase(std::remove(hidden.begin(), hidden.end(), 0), hidden.end());

      // 1. Recordings -> Dataset. The matches of each file get their own numbers
      std::string game;
      std::vector<int> actions;
      std::vector<int> bytes;
      if (bytes_text != "todos") { bytes = int_list(bytes_text); }
      else { for (auto b{0}; b < 128; b += 1) { bytes.push_back(b); } }
      for (auto const b : bytes) {
         if (b < 0 || b > 127) {
            auto const msg = std::format("el byte {} no existe: van del 0 al 127", b);
            throw std::runtime_error(msg);
         }
      }
      ml::Dataset data;
      for (auto f{0uz}; f < files.size(); f += 1) {
         std::ifstream in(files[f]);
         if (!in) { throw std::runtime_error("no se puede abrir " + files[f]); }
         auto const t = ml::read_csv(in);
         auto const g = ml::column_index(t, "game");
         if (g < 0 || t.rows.empty()) {
            throw std::runtime_error(files[f] + " no es una grabación");
         }
         auto const this_game = t.rows[0][static_cast<std::size_t>(g)];
         if (game.empty()) {
            game = this_game;
            actions = juego::Game(game, 0).actions();
         } else if (this_game != game) {
            auto const msg = std::format("{} es de {}, no de {}", files[f], this_game,
                                         game);
            throw std::runtime_error(msg);
         }
         auto d = ml::make_dataset(t, bytes, actions);
         for (auto& m : d.match) { m += 1000 * static_cast<int>(f); }
         for (auto i{0uz}; i < d.y.size(); i += 1) { ml::push_row(data, d, i); }
      }
      auto const k = static_cast<int>(actions.size());
      std::println("Datos: {} filas de {} partidas de {}", data.y.size(), matches(data),
                   game);
      std::println("  {}", counts_text(data, actions));

      // 2. Training, validation and test
      ml::Rng rng(static_cast<std::uint64_t>(seed));
      auto const max_ratio = ratio > 0 ? ratio : 1e12;
      auto const sp = ml::prepare(data, k, val_fraction, test_fraction, max_ratio, rng);
      if (sp.train.y.empty() || sp.val.y.empty() || sp.test.y.empty()) {
         throw std::runtime_error("hacen falta más partidas: validación y test se llevan "
                                  "al menos una cada uno");
      }
      std::println("Entrenamiento: {} filas de {} partidas{}:", sp.train.y.size(),
                   matches(sp.train), ratio > 0 ? ", equilibradas" : "");
      std::println("  {}", counts_text(sp.train, actions));
      std::println("Validación: {} filas de {} partidas. Test: {} filas de {} partidas",
                   sp.val.y.size(), matches(sp.val), sp.test.y.size(), matches(sp.test));

      // 3. The network
      std::vector<int> layers{static_cast<int>(bytes.size())};
      for (auto const h : hidden) { layers.push_back(h); }
      layers.push_back(k);
      auto const net = ml::init_network(layers, 1.0, rng);
      auto const w = ml::count_weights(net);
      std::string arch;
      for (auto const d : layers) {
         arch += (arch.empty() ? "" : "-") + std::to_string(d);
      }
      std::println("Red {}: {} pesos. Con N >= 10 · pesos harían falta {} filas; hay {}",
                   arch, w, 10 * w, sp.train.y.size());

      // 4. Training
      ml::TrainResult r;
      if (no_stop) {
         r.net = net;
         for (auto e{1}; e <= epochs; e += 1) {
            ml::sgd_epoch(r.net, sp.train, eta, lambda, rng);
         }
         r.best_epoch = epochs;
         r.epochs = epochs;
         r.best_val = ml::class_error(r.net, sp.val);
         std::println("Sin parada temprana: {} épocas, se queda la última red", epochs);
      } else {
         r = ml::train_early_stopping(net, sp.train, sp.val, eta, lambda, epochs,
                                      patience, 0.001, rng);
         std::println("Parada temprana: {} épocas; la mejor en validación, la {}",
                      r.epochs, r.best_epoch);
      }
      std::println("  E_in   {:.3f}  (entrenamiento)",
                   ml::class_error(r.net, sp.train));
      std::println("  E_val  {:.3f}  (validación)", r.best_val);
      auto const most = most_frequent(without(data, sp.test), k);
      std::println("  E_test {:.3f}  (test; siempre {}: {:.3f})",
                   ml::class_error(r.net, sp.test),
                   juego::action_name(actions[static_cast<std::size_t>(most)]),
                   constant_error(sp.test, most));
      std::string each;
      for (auto c{0uz}; c < actions.size(); c += 1) {
         each += std::format("{}{} {:.2f}", c ? ", " : "", juego::action_name(actions[c]),
                             ml::class_error(r.net, sp.test, static_cast<int>(c)));
      }
      std::println("  Error de cada acción en test: {}", each);

      // 5. The model, as a C++ header
      std::filesystem::path const p(out_file);
      if (p.has_parent_path()) { std::filesystem::create_directories(p.parent_path()); }
      std::ofstream out(out_file);
      if (!out) { throw std::runtime_error("no puedo escribir " + out_file); }
      write_model(out, name, game, actions, bytes, sp.st, layers, r.net);
      std::println("Modelo escrito en {}. Compila el bot: make jugar MODELO={}", out_file,
                   out_file);
   } catch (std::exception const& e) {
      std::println(stderr, "Error: {}", e.what());
      return 1;
   }
   return 0;
}
