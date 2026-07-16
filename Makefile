CXX ?= g++

COMMON_FLAGS := -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow \
	-Wformat=2 -fopenmp -ffp-contract=off
RELEASE_FLAGS := -O3 -DNDEBUG -march=native -flto
DEBUG_FLAGS := -O0 -g3 -D_GLIBCXX_ASSERTIONS
ASAN_FLAGS := -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer \
	-fno-sanitize-recover=all
INCLUDE_FLAGS := -Isrc
# Release LTO code layout is sensitive to object order. This order is
# intentional and is benchmarked after each numerical extraction.
SOURCES := src/dense_random/validation.cpp src/dense_random/cell_list.cpp \
	src/dense_random/reference_overlap.cpp src/main.cpp dense_random.cpp \
	src/dense_random/foundation.cpp
RELEASE_DIR := build/release
DEBUG_DIR := build/debug
ASAN_DIR := build/asan
RELEASE_OBJECTS := $(addprefix $(RELEASE_DIR)/,$(SOURCES:.cpp=.o))
DEBUG_OBJECTS := $(addprefix $(DEBUG_DIR)/,$(SOURCES:.cpp=.o))
ASAN_OBJECTS := $(addprefix $(ASAN_DIR)/,$(SOURCES:.cpp=.o))
DEBUG_CELL_LIST_TEST_OBJECT := $(DEBUG_DIR)/tests/test_cell_list.o
ASAN_CELL_LIST_TEST_OBJECT := $(ASAN_DIR)/tests/test_cell_list.o
DEBUG_REFERENCE_TEST_OBJECT := $(DEBUG_DIR)/tests/test_reference_overlap.o
ASAN_REFERENCE_TEST_OBJECT := $(ASAN_DIR)/tests/test_reference_overlap.o
DEBUG_VALIDATION_TEST_OBJECT := $(DEBUG_DIR)/tests/test_validation.o
ASAN_VALIDATION_TEST_OBJECT := $(ASAN_DIR)/tests/test_validation.o
DEBUG_CELL_LIST_TEST := $(DEBUG_DIR)/test_cell_list
ASAN_CELL_LIST_TEST := $(ASAN_DIR)/test_cell_list
DEBUG_REFERENCE_TEST := $(DEBUG_DIR)/test_reference_overlap
ASAN_REFERENCE_TEST := $(ASAN_DIR)/test_reference_overlap
DEBUG_VALIDATION_TEST := $(DEBUG_DIR)/test_validation
ASAN_VALIDATION_TEST := $(ASAN_DIR)/test_validation
DEPENDENCIES := $(RELEASE_OBJECTS:.o=.d) $(DEBUG_OBJECTS:.o=.d) \
	$(ASAN_OBJECTS:.o=.d) $(DEBUG_CELL_LIST_TEST_OBJECT:.o=.d) \
	$(ASAN_CELL_LIST_TEST_OBJECT:.o=.d) $(DEBUG_REFERENCE_TEST_OBJECT:.o=.d) \
	$(ASAN_REFERENCE_TEST_OBJECT:.o=.d) $(DEBUG_VALIDATION_TEST_OBJECT:.o=.d) \
	$(ASAN_VALIDATION_TEST_OBJECT:.o=.d)

.PHONY: all release debug asan test test-cli test-cell-list test-reference \
	test-validation asan-test benchmark benchmark-smoke clean

BENCHMARK_SEEDS ?= 1:31
BENCHMARK_REPEATS ?= 3
BENCHMARK_RESULTS_DIR ?= results

all: release

release: dense_random

debug: dense_random_debug

asan: dense_random_asan

dense_random: $(RELEASE_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(RELEASE_FLAGS) $(CXXFLAGS) \
		$(RELEASE_OBJECTS) -o $@ $(LDFLAGS)

dense_random_debug: $(DEBUG_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(DEBUG_OBJECTS) -o $@ $(LDFLAGS)

dense_random_asan: $(ASAN_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(ASAN_OBJECTS) -o $@ $(LDFLAGS)

$(RELEASE_DIR)/%.o: %.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(RELEASE_FLAGS) $(INCLUDE_FLAGS) $(CPPFLAGS) \
		$(CXXFLAGS) -MMD -MP -c $< -o $@

$(DEBUG_DIR)/%.o: %.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(INCLUDE_FLAGS) $(CPPFLAGS) \
		$(CXXFLAGS) -MMD -MP -c $< -o $@

$(ASAN_DIR)/%.o: %.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(INCLUDE_FLAGS) $(CPPFLAGS) \
		$(CXXFLAGS) -MMD -MP -c $< -o $@

$(DEBUG_CELL_LIST_TEST): $(DEBUG_CELL_LIST_TEST_OBJECT) \
		$(DEBUG_DIR)/src/dense_random/cell_list.o Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(DEBUG_CELL_LIST_TEST_OBJECT) $(DEBUG_DIR)/src/dense_random/cell_list.o \
		-o $@ $(LDFLAGS)

$(ASAN_CELL_LIST_TEST): $(ASAN_CELL_LIST_TEST_OBJECT) \
		$(ASAN_DIR)/src/dense_random/cell_list.o Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(ASAN_CELL_LIST_TEST_OBJECT) $(ASAN_DIR)/src/dense_random/cell_list.o \
		-o $@ $(LDFLAGS)

$(DEBUG_REFERENCE_TEST): $(DEBUG_REFERENCE_TEST_OBJECT) \
		$(DEBUG_DIR)/src/dense_random/reference_overlap.o Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(DEBUG_REFERENCE_TEST_OBJECT) \
		$(DEBUG_DIR)/src/dense_random/reference_overlap.o -o $@ $(LDFLAGS)

$(ASAN_REFERENCE_TEST): $(ASAN_REFERENCE_TEST_OBJECT) \
		$(ASAN_DIR)/src/dense_random/reference_overlap.o Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(ASAN_REFERENCE_TEST_OBJECT) \
		$(ASAN_DIR)/src/dense_random/reference_overlap.o -o $@ $(LDFLAGS)

$(DEBUG_VALIDATION_TEST): $(DEBUG_VALIDATION_TEST_OBJECT) \
		$(DEBUG_DIR)/src/dense_random/validation.o Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(DEBUG_VALIDATION_TEST_OBJECT) $(DEBUG_DIR)/src/dense_random/validation.o \
		-o $@ $(LDFLAGS)

$(ASAN_VALIDATION_TEST): $(ASAN_VALIDATION_TEST_OBJECT) \
		$(ASAN_DIR)/src/dense_random/validation.o Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(ASAN_VALIDATION_TEST_OBJECT) $(ASAN_DIR)/src/dense_random/validation.o \
		-o $@ $(LDFLAGS)

test: dense_random dense_random_debug
	./dense_random self-test
	OMP_NUM_THREADS=4 ./dense_random_debug self-test
	$(MAKE) test-cell-list
	$(MAKE) test-reference
	$(MAKE) test-validation
	$(MAKE) test-cli
	./scripts/benchmark.py --self-test

test-cell-list: $(DEBUG_CELL_LIST_TEST)
	$(DEBUG_CELL_LIST_TEST)

test-reference: $(DEBUG_REFERENCE_TEST)
	$(DEBUG_REFERENCE_TEST)

test-validation: $(DEBUG_VALIDATION_TEST)
	$(DEBUG_VALIDATION_TEST)

test-cli: dense_random
	python3 tests/test_cli.py

asan-test: dense_random_asan $(ASAN_CELL_LIST_TEST) $(ASAN_REFERENCE_TEST) \
		$(ASAN_VALIDATION_TEST)
	OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 ./dense_random_asan self-test
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 $(ASAN_CELL_LIST_TEST)
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 $(ASAN_REFERENCE_TEST)
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 $(ASAN_VALIDATION_TEST)

benchmark: dense_random
	mkdir -p $(BENCHMARK_RESULTS_DIR)
	./scripts/benchmark.py \
		--engine scan-legacy --engine scan-fast --engine scan-omp --engine event \
		--baseline scan-legacy --seeds $(BENCHMARK_SEEDS) \
		--repeats $(BENCHMARK_REPEATS) --n 4096 --threads 6 \
		--affinity 0-5 --env OMP_PROC_BIND=close --env OMP_PLACES=cores \
		--timeout 600 \
		--command-template '{program} run --engine {engine} --n {n} --seed {seed} --threads {threads} --json --no-output --skip-oracle' \
		--overlaps-key '' --valid-key '' \
		--json-out $(BENCHMARK_RESULTS_DIR)/primary_4096.json \
		--markdown-out $(BENCHMARK_RESULTS_DIR)/primary_4096.md

benchmark-smoke: dense_random
	./dense_random run --engine all --particles 256 --seed 123456789 \
		--pf-in 0.35 --pf-end 0.45 --mc-sweeps 8 \
		--compression-a 250 --epsilon-floor 0.001 --threads 6

clean:
	rm -rf build
	rm -f dense_random dense_random_debug dense_random_asan dense_random_first_build

-include $(DEPENDENCIES)
