// The window, with SDL2
#include <SDL.h>
#include <stdexcept>
#include "juego/juego.hpp"

namespace juego {

namespace {
constexpr int kWidth = 160;    // Atari 2600 screen
constexpr int kHeight = 210;
} // namespace

Window::Window(std::string const& title, int scale, int fps) : fps_{fps} {
   if (SDL_Init(SDL_INIT_VIDEO) != 0) {
      throw std::runtime_error(std::string("no se puede abrir la ventana: ") +
                               SDL_GetError());
   }
   auto const c = SDL_WINDOWPOS_CENTERED;
   auto* w = SDL_CreateWindow(title.c_str(), c, c, kWidth * scale, kHeight * scale, 0);
   if (w == nullptr) {
      throw std::runtime_error(std::string("no se puede abrir la ventana: ") +
                               SDL_GetError());
   }
   auto* r = SDL_CreateRenderer(w, -1, 0);
   auto* t = SDL_CreateTexture(r, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING,
                               kWidth, kHeight);
   window_ = w;
   renderer_ = r;
   texture_ = t;
   next_ = SDL_GetTicks64();
}

Window::~Window() {
   SDL_DestroyTexture(static_cast<SDL_Texture*>(texture_));
   SDL_DestroyRenderer(static_cast<SDL_Renderer*>(renderer_));
   SDL_DestroyWindow(static_cast<SDL_Window*>(window_));
   SDL_Quit();
}

void Window::title(std::string const& text) {
   SDL_SetWindowTitle(static_cast<SDL_Window*>(window_), text.c_str());
}

void Window::show(std::vector<unsigned char> const& rgb) {
   auto* t = static_cast<SDL_Texture*>(texture_);
   auto* r = static_cast<SDL_Renderer*>(renderer_);
   SDL_UpdateTexture(t, nullptr, rgb.data(), kWidth * 3);
   SDL_RenderClear(r);
   SDL_RenderCopy(r, t, nullptr, nullptr);
   SDL_RenderPresent(r);
   if (fps_ > 0) {
      next_ += 1000 / static_cast<unsigned long long>(fps_);
      auto const now = SDL_GetTicks64();
      if (next_ > now) {
         SDL_Delay(static_cast<Uint32>(next_ - now));
      } else {
         next_ = now;   // too slow: do not try to catch up
      }
   }
}

Keys Window::keys() {
   Keys k;
   SDL_Event e;
   while (SDL_PollEvent(&e)) {
      if (e.type == SDL_QUIT) { open_ = false; }
      if (e.type == SDL_KEYDOWN && e.key.repeat == 0) {
         if (e.key.keysym.sym == SDLK_ESCAPE) { open_ = false; }
         if (e.key.keysym.sym == SDLK_p) { k.pause = true; }
      }
   }
   auto const* s = SDL_GetKeyboardState(nullptr);
   k.up = s[SDL_SCANCODE_UP];
   k.down = s[SDL_SCANCODE_DOWN];
   k.left = s[SDL_SCANCODE_LEFT];
   k.right = s[SDL_SCANCODE_RIGHT];
   k.fire = s[SDL_SCANCODE_SPACE];
   return k;
}

} // namespace juego
