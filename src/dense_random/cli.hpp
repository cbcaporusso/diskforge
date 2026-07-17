#pragma once

#include "dense_random/foundation.hpp"

#include <iosfwd>
#include <string>

namespace dense_random {

struct ParsedRunArguments {
    Parameters parameters;
    std::string manifest_path;
};

void print_usage(std::ostream& output);
ParsedRunArguments parse_run_arguments(int argc,
                                       char** argv,
                                       int first_option);

}  // namespace dense_random
