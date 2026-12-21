# ALE (Arcade Learning Environment) 0.6.1, compiled as a library: build/ale/libale.a
# The main Makefile calls it the first time (make -f ale/Makefile)

ALESRC := ale/src
MODULES := common controllers emucore emucore/m6502/src emucore/m6502/src/bspf/src \
           environment games games/supported external external/TinyMT os_dependent
SRCS := $(ALESRC)/ale_interface.cpp \
        $(foreach m,$(MODULES),$(wildcard $(ALESRC)/$(m)/*.c $(ALESRC)/$(m)/*.cpp $(ALESRC)/$(m)/*.cxx))
OBJS := $(patsubst $(ALESRC)/%,build/ale/%.o,$(SRCS))
ALEINC := -I$(ALESRC) $(foreach m,$(MODULES),-I$(ALESRC)/$(m))
ALEFLAGS := -O2 -w -fPIC -DHAVE_INTTYPES -D__STDC_CONSTANT_MACROS $(ALEINC)

build/ale/libale.a: $(OBJS)
	@ar rcs $@ $^
	@echo "ALE compilado: $@"

build/ale/%.c.o: $(ALESRC)/%.c
	@mkdir -p $(@D)
	@$(CC) $(ALEFLAGS) -c $< -o $@

build/ale/%.cpp.o: $(ALESRC)/%.cpp
	@mkdir -p $(@D)
	@$(CXX) -std=c++11 $(ALEFLAGS) -c $< -o $@

build/ale/%.cxx.o: $(ALESRC)/%.cxx
	@mkdir -p $(@D)
	@$(CXX) -std=c++11 $(ALEFLAGS) -c $< -o $@
