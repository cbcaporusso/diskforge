CXX ?= g++

PROGRAM := diskforge
DEBUG_PROGRAM := diskforge_debug
ASAN_PROGRAM := diskforge_asan

COMMON_FLAGS := -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow \
	-Wformat=2 -fopenmp -ffp-contract=off
RELEASE_FLAGS := -O3 -DNDEBUG -march=native -flto \
	-flto-partition=one -DDISKFORGE_BUILD_PROFILE=1
COLD_RELEASE_FLAGS := $(filter-out -flto -flto-partition=%,$(RELEASE_FLAGS))
DEBUG_FLAGS := -O0 -g3 -D_GLIBCXX_ASSERTIONS \
	-DDISKFORGE_BUILD_PROFILE=2
ASAN_FLAGS := -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer \
	-fno-sanitize-recover=all -DDISKFORGE_BUILD_PROFILE=3
INCLUDE_FLAGS := -Isrc
# Release LTO code layout is sensitive to object order. This order is
# intentional and is benchmarked after each numerical extraction.
SOURCES := diskforge.cpp src/diskforge/validation.cpp \
	src/diskforge/cell_list.cpp src/diskforge/cli.cpp \
	src/diskforge/initialization.cpp src/diskforge/reference_overlap.cpp \
	src/main.cpp src/diskforge/foundation.cpp src/diskforge/manifest.cpp
RELEASE_DIR := build/release
DEBUG_DIR := build/debug
ASAN_DIR := build/asan
RELEASE_OBJECTS := $(addprefix $(RELEASE_DIR)/,$(SOURCES:.cpp=.o))
DEBUG_OBJECTS := $(addprefix $(DEBUG_DIR)/,$(SOURCES:.cpp=.o))
ASAN_OBJECTS := $(addprefix $(ASAN_DIR)/,$(SOURCES:.cpp=.o))
UNIT_TESTS := cell_list cli foundation initialization manifest reference_overlap validation
DEBUG_UNIT_TEST_OBJECTS := $(UNIT_TESTS:%=$(DEBUG_DIR)/tests/test_%.o)
ASAN_UNIT_TEST_OBJECTS := $(UNIT_TESTS:%=$(ASAN_DIR)/tests/test_%.o)
DEBUG_UNIT_TESTS := $(UNIT_TESTS:%=$(DEBUG_DIR)/test_%)
ASAN_UNIT_TESTS := $(UNIT_TESTS:%=$(ASAN_DIR)/test_%)
DEPENDENCIES := $(RELEASE_OBJECTS:.o=.d) $(DEBUG_OBJECTS:.o=.d) \
	$(ASAN_OBJECTS:.o=.d) $(DEBUG_UNIT_TEST_OBJECTS:.o=.d) \
	$(ASAN_UNIT_TEST_OBJECTS:.o=.d)

.PHONY: all release debug asan test test-unit test-cli test-cli-unit test-cell-list \
	test-foundation test-initialization test-manifest test-reference test-validation \
	asan-test benchmark benchmark-smoke parity clean

.SECONDARY: $(DEBUG_UNIT_TEST_OBJECTS) $(ASAN_UNIT_TEST_OBJECTS)

$(DEBUG_DIR)/test_cli: $(DEBUG_DIR)/src/diskforge/foundation.o

$(ASAN_DIR)/test_cli: $(ASAN_DIR)/src/diskforge/foundation.o

$(DEBUG_DIR)/test_manifest: $(DEBUG_DIR)/src/diskforge/foundation.o

$(ASAN_DIR)/test_manifest: $(ASAN_DIR)/src/diskforge/foundation.o

$(DEBUG_DIR)/test_initialization: $(DEBUG_DIR)/src/diskforge/cell_list.o \
	$(DEBUG_DIR)/src/diskforge/foundation.o \
	$(DEBUG_DIR)/src/diskforge/validation.o

$(ASAN_DIR)/test_initialization: $(ASAN_DIR)/src/diskforge/cell_list.o \
	$(ASAN_DIR)/src/diskforge/foundation.o \
	$(ASAN_DIR)/src/diskforge/validation.o

BENCHMARK_SEEDS ?= 1:31
BENCHMARK_REPEATS ?= 3
BENCHMARK_RESULTS_DIR ?= results
BENCHMARK_DOCS_DIR ?= docs/results
PARITY_BASELINE ?=
PARITY_SEEDS ?= 1:9,10:13
PARITY_REPEATS ?= 3

all: release

release: $(PROGRAM)

debug: $(DEBUG_PROGRAM)

asan: $(ASAN_PROGRAM)

$(PROGRAM): $(RELEASE_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(RELEASE_FLAGS) $(CXXFLAGS) \
		$(RELEASE_OBJECTS) -o $@ $(LDFLAGS)

$(DEBUG_PROGRAM): $(DEBUG_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(DEBUG_OBJECTS) -o $@ $(LDFLAGS)

$(ASAN_PROGRAM): $(ASAN_OBJECTS) Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(ASAN_OBJECTS) -o $@ $(LDFLAGS)

# Manifest rendering is a cold orchestration path. Keeping it outside LTO
# prevents optional provenance code from repartitioning hot simulation loops.
$(RELEASE_DIR)/src/diskforge/manifest.o: src/diskforge/manifest.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(COLD_RELEASE_FLAGS) \
		$(INCLUDE_FLAGS) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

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

$(DEBUG_DIR)/test_%: $(DEBUG_DIR)/tests/test_%.o \
		$(DEBUG_DIR)/src/diskforge/%.o Makefile
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CXXFLAGS) \
		$(filter %.o,$^) -o $@ $(LDFLAGS)

$(ASAN_DIR)/test_%: $(ASAN_DIR)/tests/test_%.o \
		$(ASAN_DIR)/src/diskforge/%.o Makefile
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CXXFLAGS) \
		$(filter %.o,$^) -o $@ $(LDFLAGS)

test: $(PROGRAM) $(DEBUG_PROGRAM)
	./$(PROGRAM) self-test
	OMP_NUM_THREADS=4 ./$(DEBUG_PROGRAM) self-test
	$(MAKE) test-unit
	$(MAKE) test-cli
	./scripts/benchmark.py --self-test
	./scripts/compare_binaries.py --self-test
	./scripts/cap_sensitivity.py --self-test
	./scripts/lattice_memory.py --self-test

test-unit: $(DEBUG_UNIT_TESTS)
	@for test in $(DEBUG_UNIT_TESTS); do "$$test" || exit $$?; done

test-cell-list: $(DEBUG_DIR)/test_cell_list
	$(DEBUG_DIR)/test_cell_list

test-cli-unit: $(DEBUG_DIR)/test_cli
	$(DEBUG_DIR)/test_cli

test-foundation: $(DEBUG_DIR)/test_foundation
	$(DEBUG_DIR)/test_foundation

test-initialization: $(DEBUG_DIR)/test_initialization
	$(DEBUG_DIR)/test_initialization

test-manifest: $(DEBUG_DIR)/test_manifest
	$(DEBUG_DIR)/test_manifest

test-reference: $(DEBUG_DIR)/test_reference_overlap
	$(DEBUG_DIR)/test_reference_overlap

test-validation: $(DEBUG_DIR)/test_validation
	$(DEBUG_DIR)/test_validation

test-cli: $(PROGRAM)
	python3 tests/test_cli.py

asan-test: $(ASAN_PROGRAM) $(ASAN_UNIT_TESTS)
	OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 ./$(ASAN_PROGRAM) self-test
	@for test in $(ASAN_UNIT_TESTS); do \
		ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 "$$test" || exit $$?; \
	done

benchmark: $(PROGRAM)
	mkdir -p $(BENCHMARK_RESULTS_DIR)
	mkdir -p $(BENCHMARK_DOCS_DIR)
	./scripts/benchmark.py \
		--engine scan-legacy --engine scan-fast --engine scan-omp --engine event \
		--baseline scan-legacy --seeds $(BENCHMARK_SEEDS) \
		--repeats $(BENCHMARK_REPEATS) --n 4096 --threads 6 \
		--affinity 0-5 --env OMP_PROC_BIND=close --env OMP_PLACES=cores \
		--timeout 600 \
		--command-template '{program} run --engine {engine} --n {n} --seed {seed} --threads {threads} --json --no-output --skip-oracle' \
		--overlaps-key '' --valid-key '' \
		--json-out $(BENCHMARK_RESULTS_DIR)/primary_4096.json \
		--markdown-out $(BENCHMARK_DOCS_DIR)/primary_4096.md

benchmark-smoke: $(PROGRAM)
	./$(PROGRAM) run --engine all --particles 256 --seed 123456789 \
		--pf-in 0.35 --pf-end 0.45 --mc-sweeps 8 \
		--compression-a 250 --epsilon-floor 0.001 --threads 6

parity: $(PROGRAM)
	@if test -z "$(PARITY_BASELINE)"; then \
		echo "ERROR: set PARITY_BASELINE to the pre-refactor executable" >&2; \
		exit 2; \
	fi
	mkdir -p $(BENCHMARK_RESULTS_DIR)
	mkdir -p $(BENCHMARK_DOCS_DIR)
	./scripts/compare_binaries.py \
		--baseline "$(PARITY_BASELINE)" --candidate ./$(PROGRAM) \
		--seeds $(PARITY_SEEDS) --repeats $(PARITY_REPEATS) \
		--n 4096 --threads 6 --affinity 0-5 \
		--env OMP_PROC_BIND=close --env OMP_PLACES=cores \
		--timeout 600 \
		--json-out $(BENCHMARK_RESULTS_DIR)/refactor_parity.json \
		--markdown-out $(BENCHMARK_DOCS_DIR)/refactor_parity.md

clean:
	rm -rf build
	rm -f $(PROGRAM) $(DEBUG_PROGRAM) $(ASAN_PROGRAM) diskforge_first_build

-include $(DEPENDENCIES)
