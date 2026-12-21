# Motor de Machine Learning del Challenge 12: redes neuronales y bots de Atari
#
#   make                  compila ./grabar y ./entrenar con tus soluciones
#   make jugar            compila ./jugar con el modelo modelos/bot.hpp
#   make jugar MODELO=modelos/azul.hpp    ... o con otro modelo
#   make REF="05 09"      compila usando la solución de referencia en los
#                         ejercicios 5 y 9 (para avanzar sin tenerlos)
#   make TEST=ej05        compila y ejecuta las pruebas P1 y P2 del ejercicio 5
#   make tests            ejecuta las pruebas de los 12 ejercicios
#   make clean            borra lo compilado (también ALE)
#
# Cada ejercicio se compila por separado (src/ejNN.cpp): si uno tiene un
# error, los demás se pueden seguir probando. En las pruebas de un ejercicio,
# las demás funciones de estos 12 ejercicios son las de la solución de referencia
# (lib/libmlref.a). ALE se compila la primera vez (build/ale/libale.a).

CXX      ?= g++
# -D_GLIBCXX_ASSERTIONS: un índice fuera de un vector para el programa con un mensaje,
# en vez de leer o escribir memoria que no es suya
CXXFLAGS := -std=c++23 -O2 -Wall -Wextra -Wpedantic -Iinclude -Itests -D_GLIBCXX_ASSERTIONS
EJS      := 01 02 03 04 05 06 07 08 09 10 11 12
REF      ?=
MODELO   ?= modelos/bot.hpp
MINE     := $(filter-out $(REF),$(EJS))
DATA     := build/engine/data.o build/engine/prepare.o build/given.o
ENGINE   := $(DATA) build/engine/sgd.o
REFLIB   := lib/libmlref.a
HEADERS  := include/ml/data.hpp include/ml/net.hpp include/ml/rng.hpp
ALELIB   := build/ale/libale.a
ALEINC   := -isystem ale/src -isystem ale/src/common -isystem ale/src/controllers \
            -isystem ale/src/environment -isystem ale/src/emucore \
            -isystem ale/src/emucore/m6502/src -isystem ale/src/emucore/m6502/src/bspf/src \
            -isystem ale/src/games -isystem ale/src/os_dependent
SDLCFLAGS = $(shell sdl2-config --cflags 2>/dev/null || pkg-config --cflags sdl2)
SDLLIBS   = $(shell sdl2-config --libs 2>/dev/null || pkg-config --libs sdl2)

# Los programas se enlazan siempre: así make REF="..." usa la REF que le des
.PHONY: all tests clean run-test grabar entrenar jugar
.SECONDARY:

ifdef TEST
all: run-test
else
all: grabar entrenar
endif

grabar: build/grabar.o build/juego/game.o build/juego/window.o $(DATA) $(ALELIB)
	$(CXX) -o $@ $^ $(SDLLIBS) -lz

entrenar: build/entrenar.o build/juego/game.o $(ENGINE) $(MINE:%=build/ej%.o) $(REFLIB) $(ALELIB)
	$(CXX) -o $@ $^ -lz

jugar: build/juego/game.o build/juego/window.o $(ENGINE) $(MINE:%=build/ej%.o) $(REFLIB) $(ALELIB)
	@test -f $(MODELO) || (echo "No existe el modelo $(MODELO): entrena primero (./entrenar)"; false)
	$(CXX) $(CXXFLAGS) -DMODELO='"$(abspath $(MODELO))"' -c src/jugar.cpp -o build/jugar.o
	$(CXX) -o $@ build/jugar.o $^ $(SDLLIBS) -lz

run-test: build/test_$(TEST)
	@./build/test_$(TEST)

build/test_ej%: build/tests/test_ej%.o build/ej%.o $(ENGINE) $(REFLIB)
	$(CXX) -o $@ $^

tests:
	@ok=0; for e in $(EJS); do \
	   if $(MAKE) -s build/test_ej$$e >/dev/null 2>&1; then \
	      if ./build/test_ej$$e >/dev/null 2>&1; then echo "ej$$e: OK"; ok=$$((ok+1)); \
	      else echo "ej$$e: falla (make TEST=ej$$e para ver el detalle)"; fi; \
	   else echo "ej$$e: no compila (make TEST=ej$$e para ver el error)"; fi; \
	done; echo "Ejercicios correctos: $$ok de 12"

$(ALELIB):
	@echo "Compilando ALE (solo la primera vez: uno o dos minutos)..."
	@$(MAKE) --no-print-directory -f ale/Makefile -j8 CXX="$(CXX)"

build/juego/game.o: src/juego/game.cpp include/juego/juego.hpp $(HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(ALEINC) -c $< -o $@

build/juego/window.o: src/juego/window.cpp include/juego/juego.hpp $(HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(SDLCFLAGS) -c $< -o $@

# Tus ejercicios: una función con otra firma que la de include/ml/net.hpp no compila
# (si no, las pruebas y los programas usarían, sin avisar, la de la referencia)
build/ej%.o: src/ej%.cpp $(HEADERS) include/juego/juego.hpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Werror=missing-declarations -c $< -o $@

build/%.o: src/%.cpp $(HEADERS) include/juego/juego.hpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/tests/%.o: tests/%.cpp tests/test.hpp $(HEADERS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build grabar entrenar jugar
