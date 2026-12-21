# Challenge 12: redes neuronales y bots de Atari

La tercera parte de tu motor de Machine Learning en C++: una red neuronal que aprende con *backpropagation*, *weight decay* y parada temprana. Con ella entrenas un **bot que juega a un juego de Atari 2600** imitando tus partidas: grabas lo que haces, la red aprende a hacer lo mismo y el bot juega solo.

Necesitas Linux (o WSL en Windows) con g++ 14 o posterior (C++23), `make`, zlib y SDL2. En Debian o Ubuntu: `sudo apt install build-essential libsdl2-dev zlib1g-dev`.

## Qué hay aquí

```text
include/ml/data.hpp    Datos: leer grabaciones, separar, equilibrar y estandarizar
include/ml/net.hpp     La red: cada función dice en qué ejercicio la programas
include/ml/rng.hpp     Generador de números aleatorios y shuffle
include/juego/         El juego (ALE) y la ventana (SDL2)
src/engine/            El motor de datos y la época de SGD, ya resueltos
src/ejNN.cpp           Tus 12 ejercicios, uno por fichero
src/given.cpp          Rutinas ya resueltas
src/grabar.cpp         ./grabar: juegas tú y se guarda cada frame
src/entrenar.cpp       ./entrenar: grabaciones -> red -> modelo para el bot
src/jugar.cpp          ./jugar: el bot juega con el modelo
tests/                 Las pruebas P1 y P2 de cada ejercicio
lib/libmlref.a         La solución de referencia de los 12 ejercicios, compilada
ale/                   El emulador de Atari (Arcade Learning Environment)
roms/                  Los cartuchos de los juegos
data/                  Guarda aquí tus grabaciones
modelos/               Aquí escribe ./entrenar los modelos
```

## Órdenes

```sh
make TEST=ej05      # compila y prueba el ejercicio 5: P1 y P2, con lo esperado y lo obtenido
make tests          # prueba los 12 ejercicios
make                # compila ./grabar y ./entrenar con tus soluciones
make jugar          # compila ./jugar con el modelo modelos/bot.hpp
make jugar MODELO=modelos/otro.hpp    # ... o con otro modelo
make REF="05 09"    # compila con la referencia en los ejercicios 5 y 9
                    # (para avanzar mientras los terminas)
make clean          # borra lo compilado
```

La primera vez, `make` compila también el emulador: tarda uno o dos minutos. En las pruebas de un ejercicio, las demás funciones son las de la referencia: un ejercicio no depende de que los otros estén bien.

## Del juego a tu bot

```sh
# 1. Grabar: juegas una partida y se añade al fichero
./grabar assault data/ana.csv

# 2. Entrenar: todas las grabaciones -> modelos/bot.hpp
./entrenar data/*.csv --nombre Azules

# 3. Jugar: compila el bot con el modelo, lo mides en 20 partidas y lo ves jugar
make jugar
./jugar --partidas 20 --sin-pantalla --semilla 1
./jugar --partidas 20 --sin-pantalla --semilla 1 --azar
./jugar
```

Al grabar: flechas para moverte, espacio para disparar, P para la pausa y Esc para terminar. Cada vez que grabas en el mismo fichero, la partida se añade al final.

`./entrenar --help` y `./jugar --help` muestran sus opciones: neuronas ocultas, bytes de la RAM, tamaño del paso, *weight decay*, épocas, paciencia...

## Cómo juega el bot
- **Su salida es lineal.** Las capas ocultas usan tanh; la de salida da directamente su señal, x(L) = s(L). La acción es la de la salida más alta; si la segunda está a menos de 0,1, el bot duda y repite la acción anterior.
- **Ve la RAM, no la pantalla.** La consola tiene 128 bytes de RAM: posiciones, vidas, puntos... En cada frame, el bot pasa esos bytes a la red y hace la acción que la red elige.
- **No lee ficheros.** `./entrenar` escribe el modelo (los pesos, la estandarización y los bytes usados) como constantes de C++ en un `.hpp`, y `make jugar` lo compila dentro del bot.
- **Cada partida es nueva.** Cada semilla da una partida distinta. Además, en cada frame el juego repite la acción anterior con probabilidad 0,25 (`--repetir`), como en las pruebas habituales con estos juegos: así un bot que repite siempre la misma secuencia no gana sin haber aprendido nada.
- Cada partida dura como mucho 5000 frames (unos 83 segundos).

## Créditos
- `ale/` es el [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment) 0.6.1 (Bellemare, Naddaf, Veness y Bowling, 2013), con el emulador Stella. Licencia GPL versión 2 (`ale/License.txt`).
- *Assault* (`roms/assault.bin`), (c) 1983 Bomb, y *Demon Attack* (`roms/demon_attack.bin`), (c) 1982 Imagic. Se incluyen solo para el uso docente de este Challenge.
- [SDL2](https://www.libsdl.org/), licencia zlib, para la ventana y el teclado.
- (c) 2026 Francisco J. Gallego-Durán, (@FranGallegoBR, @ProfesorRetroman). Universidad de Alicante.
- Desarrollo asistido por Claudio (Claude Opus 5.5, de Anthropic).
