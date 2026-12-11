#pragma once
#include <cmath>
namespace apxchol::detail {
inline bool pcg_restart(bool tolerance_stop, bool converged, double residual,
                        long long progress, long long remaining) {
    return tolerance_stop && !converged && std::isfinite(residual)
        && progress > 0 && remaining > 0;
}

// Charge each successful retry before the next one can fail.
template<class Count, class ShouldRestart, class Attempt>
void pcg_continue(Count& total, int max_iter, ShouldRestart should_restart, Attempt attempt) {
    Count progress = total;
    while (should_restart(progress, max_iter - total)) {
        progress = attempt(static_cast<int>(max_iter - total));
        total += progress;
    }
}
}
