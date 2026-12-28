CXX ?= g++

# Auto-detect Blood v0.0.24 toolchain (falls back cleanly to pure C++20 brain_fallback.cpp if absent!)
BLOOD_AUTO := $(shell command -v blood 2>/dev/null || ([ -x "$(HOME)/.cache/nova-swarm/blood/toolchain/bin/blood" ] && echo "$(HOME)/.cache/nova-swarm/blood/toolchain/bin/blood"))
BLOOD ?= $(BLOOD_AUTO)
BLOOD_CACHE_DIR ?= $(HOME)/.cache/nova-align/blood-cache
USE_BLOOD ?= $(if $(strip $(BLOOD)),1,0)
USE_ONNX ?= 0

BRAIN_DIR := brain
BRAIN_LIB := $(BRAIN_DIR)/libnova_align_brain.a
BUILD_DIR := build

ONNX_CFLAGS := $(if $(filter 1,$(USE_ONNX)),-DNOVA_ALIGN_ENABLE_ONNX=1,)
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra $(ONNX_CFLAGS) -Iinclude -Isrc -I$(BRAIN_DIR)
DSP_LIBS := $(shell pkg-config --cflags --libs rubberband fftw3f sndfile samplerate) -lz
UI_LIBS  := $(shell pkg-config --cflags --libs sdl3 sdl3-ttf gl) -lz

APP_BIN  := $(BUILD_DIR)/nova-align-app
CLAP_BIN := $(BUILD_DIR)/NOVAAlign.clap
TEST_BIN := $(BUILD_DIR)/test_suite

DESKTOP_DIR  := $(HOME)/.local/share/applications
DESKTOP_FILE := $(DESKTOP_DIR)/nova-align.desktop

ifeq ($(USE_BLOOD),1)
BRAIN_OBJ := $(BRAIN_LIB)
BRAIN_DEP := brain
else
BRAIN_OBJ := $(BUILD_DIR)/brain_fallback.o
BRAIN_DEP := $(BRAIN_OBJ)
endif

.PHONY: all brain app clap test install clean

all: $(BRAIN_DEP) app clap test

brain:
ifeq ($(USE_BLOOD),1)
	@mkdir -p "$(BLOOD_CACHE_DIR)"
	cd $(BRAIN_DIR) && BLOOD_CACHE_DIR="$(BLOOD_CACHE_DIR)" "$(BLOOD)" check && \
	BLOOD_CACHE_DIR="$(BLOOD_CACHE_DIR)" "$(BLOOD)" test && \
	BLOOD_CACHE_DIR="$(BLOOD_CACHE_DIR)" "$(BLOOD)" lint && \
	BLOOD_CACHE_DIR="$(BLOOD_CACHE_DIR)" "$(BLOOD)" build --release --emit staticlib --emit-header nova_align_brain.h --opt 3 -o libnova_align_brain.a
else
	@echo "[nova-align] Blood toolchain not detected — using pure C++20 brain_fallback.cpp"
endif

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/brain_fallback.o: src/brain_fallback.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

app: $(BUILD_DIR) $(BRAIN_DEP)
	$(CXX) $(CXXFLAGS) \
		src/dsp_engine.cpp \
		src/poly_nmf_engine.cpp \
		src/onnx_neural.cpp \
		src/realtime_pitch.cpp \
		src/bitwig_client.cpp \
		src/audio_preview.cpp \
		src/ui_renderer.cpp \
		src/main_app.cpp \
		$(BRAIN_OBJ) \
		$(DSP_LIBS) $(UI_LIBS) -lpthread -ldl -lm -lrt \
		-o $(APP_BIN)

clap: $(BUILD_DIR)
	$(CXX) -std=c++20 -O3 -fPIC -shared -fvisibility=hidden -Wall -Wextra -Iinclude \
		src/clap_bridge.cpp -lz -lrt -lpthread -o $(CLAP_BIN)

test: $(BUILD_DIR) $(BRAIN_DEP) clap
	$(CXX) $(CXXFLAGS) \
		src/dsp_engine.cpp \
		src/poly_nmf_engine.cpp \
		src/onnx_neural.cpp \
		src/realtime_pitch.cpp \
		src/audio_preview.cpp \
		src/bitwig_client.cpp \
		tests/test_suite.cpp \
		$(BRAIN_OBJ) \
		$(DSP_LIBS) $(shell pkg-config --cflags --libs sdl3) -lpthread -ldl -lm -lrt \
		-o $(TEST_BIN)
	./$(TEST_BIN)

install: app clap
	@mkdir -p "$(HOME)/.clap" "$(HOME)/.local/bin" "$(DESKTOP_DIR)"
	install -m 755 $(CLAP_BIN) "$(HOME)/.clap/NOVAAlign.clap"
	ln -sf "$(abspath $(APP_BIN))" "$(HOME)/.local/bin/nova-align-app"
	ln -sf "$(abspath cli/nova-align)" "$(HOME)/.local/bin/nova-align"
	@printf '%s\n' \
		'[Desktop Entry]' \
		'Type=Application' \
		'Version=1.0' \
		'Name=NOVA Align' \
		'GenericName=Vocal Alignment & Pitch Workbench' \
		'Comment=Multi-take consonant-protected vocal alignment, interactive pitch/vibrato editor & harmony workbench' \
		'Exec=$(HOME)/.local/bin/nova-align-app %F' \
		'TryExec=$(HOME)/.local/bin/nova-align-app' \
		'Icon=audio-x-generic' \
		'Terminal=false' \
		'Categories=AudioVideo;Audio;Music;' \
		'MimeType=audio/wav;audio/x-wav;audio/flac;audio/aiff;audio/x-aiff;' \
		'StartupWMClass=nova-align-app' \
		> "$(DESKTOP_FILE)"
	@if command -v update-desktop-database >/dev/null 2>&1; then \
		update-desktop-database "$(DESKTOP_DIR)" >/dev/null 2>&1 || true; \
	fi

clean:
	rm -rf $(BUILD_DIR) $(BRAIN_LIB)
