#pragma once

#include "dense_random/foundation.hpp"

#include <iosfwd>

namespace dense_random {

void print_usage(std::ostream& output);
Parameters parse_run_arguments(int argc, char** argv, int first_option);

}  // namespace dense_random
