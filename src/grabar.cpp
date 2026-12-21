// ./grabar: you play and every frame is saved (the RAM and the action you pressed)
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <random>
#include <string>
#include <vector>
#include "juego/juego.hpp"
#include "ml/data.hpp"

namespace {

void usage() {
   std::println("Uso: ./grabar JUEGO FICHERO.csv [opciones]");
   std::println("  Juegas a JUEGO (roms/JUEGO.bin) y se guarda en FICHERO.csv,");
   std::println("  frame a frame: la RAM y la acción que pulsas.");
   std::println("  Flechas: moverte. Espacio: disparar. P: pausa. Esc: terminar.");
   std::println("Opciones:");
   std::println("  --fps N       frames por segundo (60 por defecto; menos, más lento)");
   std::println("  --escala N    tamaño de la ventana (3 por defecto)");
   std::println("  --semilla N   semilla de la partida (si no, una nueva cada vez)");
}

// The match after the last one already saved in the file (1 if there is none)
int next_match(std::string const& file) {
   std::ifstream in(file);
   std::string line;
   std::string last;
   if (!std::getline(in, line)) { return 1; }   // no file, or no header
   auto const c = ml::column_index(ml::Table{ml::split(line, ';'), {}}, "match");
   while (std::getline(in, line)) {
      if (!line.empty()) { last = line; }
   }
   if (c < 0 || last.empty()) { return 1; }
   return std::stoi(ml::split(last, ';')[static_cast<std::size_t>(c)]) + 1;
}

} // namespace

int main(int argc, char** argv) {
   std::vector<std::string> const args(argv + 1, argv + argc);
   if (args.size() < 2 || args[0] == "-h" || args[0] == "--help") {
      usage();
      return args.empty() ? 1 : 0;
   }
   auto const game_name = args[0];
   auto const file = args[1];
   auto fps{60};
   auto scale{3};
   auto seed = static_cast<int>(std::random_device{}() % 1000000);
   for (auto i{2uz}; i + 1 < args.size(); i += 2) {
      if (args[i] == "--fps") { fps = std::stoi(args[i + 1]); }
      else if (args[i] == "--escala") { scale = std::stoi(args[i + 1]); }
      else if (args[i] == "--semilla") { seed = std::stoi(args[i + 1]); }
      else { usage(); return 1; }
   }

   try {
      juego::Game game(game_name, seed);
      auto const match = next_match(file);
      auto const is_new = !std::filesystem::exists(file);
      std::ofstream out(file, std::ios::app);
      if (!out) { std::println("No puedo escribir en {}", file); return 1; }
      if (is_new) {
         out << "game;match;frame";
         for (auto i{0}; i < 128; i += 1) { out << ";ram" << i; }
         out << ";action;reward\n";
      }

      std::println("Partida {} a {} (semilla {}).", match, game_name, seed);
      std::println("Flechas y espacio para jugar, P para la pausa y Esc para terminar.");
      juego::Window win("Grabando " + game_name, scale, fps);
      std::vector<unsigned char> rgb;
      auto paused{false};
      auto points{0};
      while (win.open() && !game.over()) {
         auto const k = win.keys();
         if (k.pause) { paused = !paused; }
         if (!paused) {
            auto const ram = game.ram();   // what the bot will see before deciding
            auto const a = juego::keys_to_action(k.up, k.down, k.left, k.right, k.fire,
                                                 game.actions());
            auto const frame = game.frame();
            auto const r = game.act(a);
            points += r;
            out << game_name << ';' << match << ';' << frame;
            for (auto const b : ram) { out << ';' << static_cast<int>(b); }
            out << ';' << a << ';' << r << '\n';
         }
         game.screen(rgb);
         auto const state = paused ? " (pausa)" : "";
         win.title(std::format("{}: {} puntos{}", game_name, points, state));
         win.show(rgb);
      }
      std::println("Partida {} guardada en {}: {} frames, {} puntos{}", match, file,
                   game.frame(), points, game.over() ? "" : " (sin terminar)");
   } catch (std::exception const& e) {
      std::println(stderr, "Error: {}", e.what());
      return 1;
   }
   return 0;
}
