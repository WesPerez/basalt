#pragma once

#include <cstdint>
#include <optional>

namespace basalt::platform {

/// Remaining OS commit charge. No reading on query failure, unlimited on systems without this guard.
std::optional<uint64_t> available_commit();

}
