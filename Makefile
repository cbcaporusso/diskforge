CXX ?= g++

COMMON_FLAGS := -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow \
	-Wformat=2 -fopenmp -ffp-contract=off
RELEASE_FLAGS := -O3 -DNDEBUG -march=native -flto
DEBUG_FLAGS := -O0 -g3 -D_GLIBCXX_ASSERTIONS
ASAN_FLAGS := -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer \
	-fno-sanitize-recover=all

.PHONY: all release debug asan test test-cli asan-test benchmark benchmark-smoke clean

BENCHMARK_SEEDS ?= 1:31
BENCHMARK_REPEATS ?= 3
BENCHMARK_RESULTS_DIR ?= results

all: release

release: dense_random

debug: dense_random_debug

asan: dense_random_asan

dense_random: dense_random.cpp
	$(CXX) $(COMMON_FLAGS) $(RELEASE_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

dense_random_debug: dense_random.cpp
	$(CXX) $(COMMON_FLAGS) $(DEBUG_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

dense_random_asan: dense_random.cpp
	$(CXX) $(COMMON_FLAGS) $(ASAN_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

test: dense_random dense_random_debug
	./dense_random self-test
	OMP_NUM_THREADS=4 ./dense_random_debug self-test
	$(MAKE) test-cli
	./scripts/benchmark.py --self-test

test-cli: dense_random
	python3 tests/test_cli.py

asan-test: dense_random_asan
	OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 ./dense_random_asan self-test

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
	rm -f dense_random dense_random_debug dense_random_asan dense_random_first_build
