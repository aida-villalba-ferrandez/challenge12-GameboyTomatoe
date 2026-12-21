// The Atari 2600 games, through ALE (Arcade Learning Environment), and a window to
// see them and play with the keyboard (SDL2). Already solved in src/juego/.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "ml/net.hpp"

class ALEInterface;   // ALE's emulator (ale/src/ale_interface.hpp)

namespace juego {

// Maximum frames of a match when a bot plays (about 83 seconds)
inline constexpr int kMaxSteps = 5000;

// A match of an ALE game. It loads the cartridge roms/<name>.bin. With "sticky",
// each frame repeats the previous action with that probability, instead of the one
// asked for (0.25: one frame in four): with the same actions, the match changes
struct Game {
   Game(std::string const& name, int seed, double sticky = 0.0);
   ~Game();
   Game(Game const&) = delete;
   Game& operator=(Game const&) = delete;

   // The game's actions (ALE numbers), the minimal set: 7 in Assault
   std::vector<int> const& actions() const { return actions_; }
   // The 128 bytes of the RAM, now
   ml::Ram ram() const;
   // Plays one frame with that action and returns the points it gives
   int act(int action);
   // True when the match is over
   bool over() const;
   // Frames played in this match
   int frame() const;
   // The screen: 160 x 210 pixels, 3 bytes (R, G, B) each
   void screen(std::vector<unsigned char>& rgb) const;

private:
   std::unique_ptr<ALEInterface> ale_;
   std::vector<int>              actions_;
};

// Name of an ALE action, in Spanish ("derecha+disparo")
std::string action_name(int action);
// The action of the pressed keys, among the allowed ones. Directions the game
// does not have are ignored
int keys_to_action(bool up, bool down, bool left, bool right, bool fire,
                   std::vector<int> const& allowed);

// The keys a window has pressed now
struct Keys {
   bool up{}, down{}, left{}, right{}, fire{};
   bool pause{};   // P was pressed (once per press)
};

// A window that shows the game, frame by frame, at "fps" frames per second
// (0: as fast as possible). Esc or closing it ends the program's loop
struct Window {
   Window(std::string const& title, int scale, int fps);
   ~Window();
   Window(Window const&) = delete;
   Window& operator=(Window const&) = delete;

   bool open() const { return open_; }
   void title(std::string const& text);
   // Draws the screen and waits until it is time for the next frame
   void show(std::vector<unsigned char> const& rgb);
   // Reads the keyboard (and the events of the window)
   Keys keys();

private:
   void* window_{};     // SDL_Window
   void* renderer_{};   // SDL_Renderer
   void* texture_{};    // SDL_Texture
   bool  open_{true};
   int   fps_{};
   unsigned long long next_{};   // when to show the next frame (ms)
};

} // namespace juego
