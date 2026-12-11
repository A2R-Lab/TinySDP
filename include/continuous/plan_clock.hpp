#pragma once
// Clock for planning budgets, deadlines and solver time limits.
//
// Default: wall time (std::chrono::steady_clock).
// TINYSDP_CLOCK=cpu: this process's CPU time (all its threads) plus the solve time that
// external solver processes report back (PlanClock::charge). Other load on the machine then
// cannot change planning decisions, so closed-loop results are reproducible across runs and
// fair across solvers. The synchronous simulators do not advance during planning, so only
// these budgets ever depended on time.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace tinysdp {

struct PlanClock {
    using rep = long long;
    using period = std::nano;
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<PlanClock>;
    static constexpr bool is_steady = true;

    static bool cpu_mode() {
        static const bool on = [] { const char* e = std::getenv("TINYSDP_CLOCK"); return e && std::strcmp(e, "cpu") == 0; }();
        return on;
    }
    // Time spent by an external solver process on this process's behalf (CPU mode only).
    static void charge(double ms) { charged().fetch_add(static_cast<long long>(ms * 1e6)); }
    static time_point now() {
        if (cpu_mode()) {
            timespec ts{};
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
            return time_point(duration(static_cast<long long>(ts.tv_sec) * 1000000000LL + ts.tv_nsec + charged().load()));
        }
        return time_point(std::chrono::duration_cast<duration>(std::chrono::steady_clock::now().time_since_epoch()));
    }

private:
    static std::atomic<long long>& charged() { static std::atomic<long long> c{0}; return c; }
};

}  // namespace tinysdp
