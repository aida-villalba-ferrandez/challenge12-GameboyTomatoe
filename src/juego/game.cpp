// The games, through ALE
#include "juego/juego.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include "ale_interface.hpp"

namespace juego {

Game::Game(std::string const& name, int seed, double sticky) : ale_{} {
   ale::Logger::setMode(ale::Logger::Error);   // without ALE's messages
   ale_ = std::make_unique<ALEInterface>();
   ale_->setInt("random_seed", seed);
   ale_->setFloat("repeat_action_probability", static_cast<float>(sticky));
   ale_->setBool("display_screen", false);
   ale_->setBool("sound", false);
   auto const rom = "roms/" + name + ".bin";
   if (!std::ifstream(rom)) { throw std::runtime_error("no encuentro el juego " + rom); }
   ale_->loadROM(rom);
   for (auto const a : ale_->getMinimalActionSet()) { actions_.push_back(a); }
}

Game::~Game() = default;

ml::Ram Game::ram() const {
   ml::Ram r{};
   auto const& ram = ale_->getRAM();
   for (auto i{0uz}; i < r.size(); i += 1) { r[i] = ram.get(static_cast<int>(i)); }
   return r;
}

int Game::act(int action) {
   return ale_->act(static_cast<Action>(action));
}

bool Game::over() const {
   return ale_->game_over();
}

int Game::frame() const {
   return ale_->getEpisodeFrameNumber();
}

void Game::screen(std::vector<unsigned char>& rgb) const {
   ale_->getScreenRGB(rgb);
}

// The 18 actions of the Atari joystick, as ALE numbers them
namespace {
constexpr std::array<char const*, 18> kNames{
   "nada", "disparo", "arriba", "derecha", "izquierda", "abajo",
   "arriba-derecha", "arriba-izquierda", "abajo-derecha", "abajo-izquierda",
   "arriba+disparo", "derecha+disparo", "izquierda+disparo", "abajo+disparo",
   "arriba-derecha+disparo", "arriba-izquierda+disparo", "abajo-derecha+disparo",
   "abajo-izquierda+disparo"};

// ALE number of each combination: [vertical][horizontal][fire], with
// vertical 0 none, 1 up, 2 down and horizontal 0 none, 1 right, 2 left
constexpr int kCode[3][3][2]{
   {{0, 1}, {3, 11}, {4, 12}},
   {{2, 10}, {6, 14}, {7, 15}},
   {{5, 13}, {8, 16}, {9, 17}}};
} // namespace

std::string action_name(int action) {
   if (action < 0 || action >= static_cast<int>(kNames.size())) { return "?"; }
   return kNames[static_cast<std::size_t>(action)];
}

int keys_to_action(bool up, bool down, bool left, bool right, bool fire,
                   std::vector<int> const& allowed) {
   auto const v = up == down ? 0 : (up ? 1 : 2);
   auto const h = left == right ? 0 : (right ? 1 : 2);
   auto const f = fire ? 1 : 0;
   auto ok = [&allowed](int a) {
      return std::find(allowed.begin(), allowed.end(), a) != allowed.end();
   };
   // The whole combination; if the game does not have it, without the vertical
   // direction, then without the horizontal one, and finally nothing
   for (auto const a : {kCode[v][h][f], kCode[0][h][f], kCode[v][0][f], kCode[0][0][f]}) {
      if (ok(a)) { return a; }
   }
   return ok(0) ? 0 : allowed.front();
}

} // namespace juego
