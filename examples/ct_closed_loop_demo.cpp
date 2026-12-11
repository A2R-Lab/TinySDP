// TinySDP-CT closed loop on the desktop: the embedded planner and execution
// layer (float, no heap) fly a point reference through moving spheres at
// 25 Hz. The robot tracks the reference perfectly, so this exercises the
// planning, certificate, retained-tail, braking and commitment logic, not
// flight dynamics.
//
// Every scenario runs twice: with the commitment rule and with first-certified
// execution. Exit code 0 iff every run that should arrive does, the reference
// stays clear of every obstacle, and, with the rule, the promised arrival
// never moves later within a commitment and a run with a single commitment
// arrives by its first promise with no more effort than its first plan.
//
// Planning time is charged on the host's clock against the planning budget.
// Writes one CSV per run to TINYSDP_OUTPUT_DIR (default: outputs/).
#include <tinysdp_ct_embedded/executor.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace ct = tinysdp_ct_embedded;

// 3D, two cubic pieces, 4 spheres in the SDP, 8 covered by the checker, no Anderson memory
// (the smallest footprint; the configuration built for the Crazyflie).
using Executor = ct::Executor<float, 3, 2, 4, 8, 0>;
using Sphere = Executor::Sphere;
using Time = Executor::Time;

constexpr Time kPeriodUs = 40000;
constexpr float kRobotRadius = 0.08f;

struct Obstacle { float center[3], velocity[3], radius; };

struct Scenario {
    std::string name;
    float start[3], goal[3];
    std::vector<Obstacle> obstacles;
    float budget_ms = 30.0f;   // planning budget inside the 40 ms period
    float appear_s = 0.0f;     // the last obstacle only becomes known after this time; 0 = always
    float kick_s = 0.0f;       // at this time the estimate jumps 0.2 m sideways; 0 = never
    bool expect_reach = true;  // false: only safety is required (e.g. no planning time)
};

static Executor executor;      // static storage: zero-initialized, no stack use

static void position(const Obstacle& o, float t, float out[3]) {
    for (int c = 0; c < 3; ++c) out[c] = o.center[c] + t * o.velocity[c];
}

static bool run(const Scenario& sc, bool rule, const std::filesystem::path& directory) {
    auto settings = Executor::Settings::defaults();
    settings.planner.core.max_velocity = 1.5f;
    settings.planner.core.max_acceleration = 4.0f;
    settings.planner.core.safety_margin = 0.05f;
    settings.planner.core.solve_margin = 0.055f;
    settings.period_us = kPeriodUs;
    settings.budget_us = Time(sc.budget_ms * 1000.0f);
    settings.commit = rule;
    if (!executor.init(settings)) { std::printf("%s: init failed\n", sc.name.c_str()); return false; }

    std::string file = sc.name + (rule ? "_rule" : "_first") + ".csv";
    for (char& c : file) if (c == ' ') c = '_';
    std::FILE* csv = std::fopen((directory / ("ct_" + file)).string().c_str(), "w");
    if (csv) {
        std::fprintf(csv, "t,x,y,z,vx,vy,vz,decision,clearance,planning_ms");
        for (std::size_t i = 0; i < sc.obstacles.size(); ++i) std::fprintf(csv, ",obs%zu_x,obs%zu_y,obs%zu_z,obs%zu_r", i, i, i, i);
        std::fprintf(csv, "\n");
    }

    float x[3] = {sc.start[0], sc.start[1], sc.start[2]}, v[3] = {0, 0, 0};
    int decisions[4] = {0, 0, 0, 0}, reached = 0, frames = 0, late = 0, promise_moved_later = 0, seen_commits = 0;
    Time first_promise = 0, last_promise = 0;
    float first_effort = -1.0f, executed_effort = 0.0f, min_clearance = 1e9f, max_ms = 0, sum_ms = 0;
    const auto known = [&](std::size_t i, float t) { return !(sc.appear_s > 0 && i + 1 == sc.obstacles.size() && t < sc.appear_s); };

    for (int frame = 0; frame < 25 * 20; ++frame) {
        const Time frame_us = Time(frame) * kPeriodUs;
        const float t = float(frame_us) * 1e-6f, t_switch = float(frame_us + kPeriodUs) * 1e-6f;
        // Obstacles predicted to the switch time, robot radius added.
        Sphere world[8];
        int count = 0;
        for (std::size_t i = 0; i < sc.obstacles.size(); ++i) {
            if (!known(i, t)) continue;
            float c[3]; position(sc.obstacles[i], t_switch, c);
            for (int k = 0; k < 3; ++k) { world[count].center[k] = c[k]; world[count].velocity[k] = sc.obstacles[i].velocity[k]; }
            world[count].radius = sc.obstacles[i].radius + kRobotRadius;
            ++count;
        }
        float estimate[3] = {x[0], x[1], x[2]};
        if (sc.kick_s > 0 && std::fabs(t - sc.kick_s) < 0.02f) estimate[1] += 0.2f;   // one-frame tracking error

        const auto started = std::chrono::steady_clock::now();
        const auto clock = [&] {   // simulated frame time plus the host time spent planning
            return frame_us + std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
        };
        const auto result = executor.step(frame_us, estimate, v, sc.goal, world, count, clock);
        ++frames;
        late += result.late;
        ++decisions[int(result.decision)];
        const float ms = float(result.planning_us) * 1e-3f;
        if (ms > max_ms) max_ms = ms;
        sum_ms += ms;
        if (result.committed) {
            if (executor.commitments() != seen_commits) {   // a new promise
                if (seen_commits == 0) { first_promise = result.arrival_us; first_effort = executor.pending() ? executor.pending()->effort() : -1.0f; }
                seen_commits = executor.commitments();
            } else if (result.arrival_us > last_promise + 1000) ++promise_moved_later;
            last_promise = result.arrival_us;
        }

        // Execute the period at 1 ms, tracking the reference perfectly.
        for (int k = 0; k < int(kPeriodUs / 1000); ++k) {
            const Time now = frame_us + Time(k) * 1000;
            const float tn = float(now) * 1e-6f;
            float p[3], vv[3], a[3];
            if (!executor.reference(now, p, vv, a)) continue;
            for (int c = 0; c < 3; ++c) { x[c] = p[c]; v[c] = vv[c]; }
            executed_effort += (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) * 1e-3f;
            if (csv && k % 10 == 0) {
                std::fprintf(csv, "%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%.5f,%.3f", tn, p[0], p[1], p[2], vv[0], vv[1], vv[2],
                             int(result.decision), result.clearance, ms);
                for (std::size_t i = 0; i < sc.obstacles.size(); ++i) {
                    float c[3]; position(sc.obstacles[i], tn, c);
                    if (known(i, tn)) std::fprintf(csv, ",%.5f,%.5f,%.5f,%.4f", c[0], c[1], c[2], sc.obstacles[i].radius);
                    else std::fprintf(csv, ",,,,");
                }
                std::fprintf(csv, "\n");
            }
            for (std::size_t i = 0; i < sc.obstacles.size(); ++i) {
                if (!known(i, tn)) continue;
                float c[3]; position(sc.obstacles[i], tn, c);
                const float d = std::sqrt((p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) + (p[2] - c[2]) * (p[2] - c[2]))
                                - sc.obstacles[i].radius - kRobotRadius;
                if (d < min_clearance) min_clearance = d;
            }
        }
        const float dg = std::sqrt((x[0] - sc.goal[0]) * (x[0] - sc.goal[0]) + (x[1] - sc.goal[1]) * (x[1] - sc.goal[1]) + (x[2] - sc.goal[2]) * (x[2] - sc.goal[2]));
        if (dg < 0.05f && std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) < 0.05f) { reached = frame + 1; break; }
    }
    if (csv) std::fclose(csv);

    const float arrival_s = float(reached) * float(kPeriodUs) * 1e-6f, promise_s = float(first_promise) * 1e-6f;
    const float effort_ratio = first_effort > 0 ? executed_effort / first_effort : 0.0f;
    bool promise_broken = false;
    if (rule) {
        if (promise_moved_later) promise_broken = true;
        if (seen_commits == 1 && reached && arrival_s > promise_s + float(kPeriodUs) * 1e-6f + 1e-4f) promise_broken = true;
        if (seen_commits == 1 && reached && effort_ratio > 1.02f) promise_broken = true;   // 2%: 1 ms integration of the sampled acceleration
    }
    char clearance[32] = "   n/a";
    if (!sc.obstacles.empty()) std::snprintf(clearance, sizeof(clearance), "%+.3f", min_clearance);
    std::printf("%-17s %-5s reached %s (%.2f s)  min clearance %s m  new/tail/brake/fail %3d/%3d/%d/%d  "
                "promises %d, first %.2f s  effort/first %.3f  plan ms mean %.2f max %.2f  late %d%s\n",
                sc.name.c_str(), rule ? "rule" : "first", reached ? "yes" : "NO", arrival_s, clearance,
                decisions[0], decisions[1], decisions[2], decisions[3], seen_commits, promise_s, effort_ratio,
                sum_ms / float(frames ? frames : 1), max_ms, late, promise_broken ? "  PROMISE BROKEN" : "");
    return (reached || !sc.expect_reach) && min_clearance >= 0.0f && !promise_broken;
}

int main() {
    const char* env = std::getenv("TINYSDP_OUTPUT_DIR");
    const std::filesystem::path directory = env ? env : "outputs";
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    std::printf("executor object %zu bytes\n", Executor::footprint());

    std::vector<Scenario> scenarios;
    scenarios.push_back({"empty", {0, 0, 0.5f}, {2.0f, 0, 0.5f}, {}});
    scenarios.push_back({"static sphere", {0, 0, 0.5f}, {2.0f, 0, 0.5f}, {{{1.0f, 0.02f, 0.5f}, {0, 0, 0}, 0.25f}}});
    scenarios.push_back({"crossing sphere", {0, 0, 0.5f}, {2.0f, 0, 0.5f}, {{{1.0f, -1.2f, 0.5f}, {0, 0.6f, 0}, 0.2f}}});
    scenarios.push_back({"three spheres", {0, 0, 0.5f}, {2.5f, 0, 0.5f},
                         {{{0.8f, 0.1f, 0.5f}, {0, 0, 0}, 0.2f}, {{1.6f, -0.3f, 0.5f}, {0, 0.2f, 0}, 0.2f}, {{1.6f, 0.6f, 0.5f}, {0, -0.1f, 0}, 0.15f}}});
    scenarios.push_back({"no planning time", {0, 0, 0.5f}, {2.0f, 0, 0.5f}, {{{1.0f, 0.02f, 0.5f}, {0, 0, 0}, 0.25f}}, 0.05f, 0, 0, false});
    scenarios.push_back({"sudden obstacle", {0, 0, 0.5f}, {2.5f, 0, 0.5f}, {{{1.6f, 0.0f, 0.5f}, {0, 0, 0}, 0.25f}}, 30.0f, 1.0f});
    scenarios.push_back({"tracking kick", {0, 0, 0.5f}, {2.0f, 0, 0.5f}, {{{1.0f, 0.02f, 0.5f}, {0, 0, 0}, 0.25f}}, 30.0f, 0, 1.0f});

    int failures = 0;
    for (const bool rule : {true, false})
        for (const auto& scenario : scenarios) failures += !run(scenario, rule, directory);
    std::printf("%s: %d of %zu runs failed\n", failures ? "FAIL" : "PASS", failures, 2 * scenarios.size());
    return failures != 0;
}
