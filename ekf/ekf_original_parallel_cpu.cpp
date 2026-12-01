
/*
 * ============================================================
 * ORIGINAL EXTENDED KALMAN FILTER (EKF)
 * PARALLEL CPU IMPLEMENTATION
 * ============================================================
 *
 * Project: LKF / EKF 3D Multi-Object Tracking
 *
 * Reference:
 * ekf_original_sequential_cpu.cpp
 *
 * Parallelisation:
 * OpenMP
 *
 * Parallel execution unit:
 * One complete object's EKF update per loop iteration.
 *
 * Sequential operations within each object:
 * 1. State prediction
 * 2. Covariance prediction
 * 3. Nonlinear measurement prediction
 * 4. Measurement Jacobian
 * 5. Innovation calculation
 * 6. Innovation covariance
 * 7. Kalman gain
 * 8. State correction
 * 9. Covariance correction
 *
 * Independent objects execute concurrently.
 *
 * Mathematical implementation is reused from the
 * conventional sequential CPU reference implementation.
 *
 * No CUDA, CORDIC or lightweight approximations.
 * ============================================================
 */

#include <iostream>
#include <iomanip>
#include <vector>
#include <cstdlib>
#include <chrono>
#include <omp.h>

// Reuse the exact conventional EKF mathematics.
// Rename its main() to avoid a duplicate entry point.

#define main original_ekf_sequential_reference_main

#include "ekf_original_sequential_cpu.cpp"

#undef main

// ============================================================
// PARALLEL EKF MAIN
// ============================================================

int main(int argc, char* argv[]) {

    using namespace OriginalEKF;

    int object_count = 100;
    int frames = 100;
    int thread_count = omp_get_max_threads();

    if (argc >= 2)
        object_count = std::atoi(argv[1]);

    if (argc >= 3)
        frames = std::atoi(argv[2]);

    if (argc >= 4)
        thread_count = std::atoi(argv[3]);

    if (object_count <= 0 ||
        frames <= 0 ||
        thread_count <= 0) {

        std::cerr
            << "Usage: " << argv[0]
            << " [object_count] [frames] [threads]\n";

        return 1;
    }

    // Configure OpenMP.
    omp_set_dynamic(0);
    omp_set_num_threads(thread_count);

    Parameters parameters;

    std::vector<Track> tracks(object_count);

    std::vector<State> truth(object_count);

    // --------------------------------------------------------
    // 1. Initialize independent tracks
    // --------------------------------------------------------

    for (int i = 0; i < object_count; ++i) {

        tracks[i] = initialize_track();

        tracks[i].x[0] += i * 5.0;

        truth[i] = tracks[i].x;
    }

    std::cout
        << "\n========================================\n"
        << " ORIGINAL EKF - PARALLEL CPU\n"
        << "========================================\n";

    std::cout
        << "Objects          : " << object_count << '\n'
        << "Frames           : " << frames << '\n'
        << "Requested threads: " << thread_count << '\n'
        << "OpenMP max threads: "
        << omp_get_max_threads() << '\n';

    std::cout
        << "Parallel unit    : Complete object EKF update\n"
        << "Measurement      : Range / Azimuth / Elevation\n";

    std::cout
        << "========================================\n";

    int failed_updates = 0;

    // --------------------------------------------------------
    // 2. Parallel execution
    //
    // Each iteration owns:
    // - One Track
    // - One Truth state
    // - One generated measurement
    //
    // No two iterations modify the same object.
    // --------------------------------------------------------

    const auto start =
        std::chrono::high_resolution_clock::now();

    for (int frame = 0; frame < frames; ++frame) {

        #pragma omp parallel for schedule(static) \
            reduction(+:failed_updates)

        for (int object = 0;
             object < object_count;
             ++object) {

            // Each object's truth is independently updated.

            truth[object][0] +=
                parameters.dt * truth[object][3];

            truth[object][1] +=
                parameters.dt * truth[object][4];

            truth[object][2] +=
                parameters.dt * truth[object][5];

            // Generate measurement.
            const Measurement Z =
                generate_measurement(
                    truth[object], frame
                );

            // Execute one complete EKF update.
            //
            // All internal matrix calculations remain
            // sequential and follow their dependencies.

            if (!ekf_step(
                    tracks[object],
                    Z,
                    parameters)) {

                ++failed_updates;
            }
        }

        // Implicit OpenMP barrier at the end of each
        // parallel-for ensures every object finishes
        // before the next frame begins.
    }

    const auto stop =
        std::chrono::high_resolution_clock::now();

    // --------------------------------------------------------
    // 3. Execution time
    // --------------------------------------------------------

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            stop - start
        ).count();

    const double total_updates =
        static_cast<double>(object_count) * frames;

    const double average_update_us =
        (elapsed_ms * 1000.0) / total_updates;

    const double throughput =
        total_updates / (elapsed_ms / 1000.0);

    // --------------------------------------------------------
    // 4. Results
    // --------------------------------------------------------

    std::cout
        << "\n============= FINAL RESULTS =============\n";

    std::cout
        << "Failed updates       : "
        << failed_updates << '\n';

    std::cout
        << "Total EKF updates    : "
        << static_cast<long long>(total_updates) << '\n';

    std::cout
        << std::fixed << std::setprecision(6);

    std::cout
        << "Execution time (ms)  : "
        << elapsed_ms << '\n';

    std::cout
        << "Average update (us)  : "
        << average_update_us << '\n';

    std::cout
        << "Throughput (updates/s): "
        << throughput << '\n';

    // --------------------------------------------------------
    // 5. Display first tracked object
    // --------------------------------------------------------

    if (!tracks.empty()) {

        std::cout
            << "\nFirst tracked object:\n";

        std::cout
            << "x  = " << tracks[0].x[0] << '\n'
            << "y  = " << tracks[0].x[1] << '\n'
            << "z  = " << tracks[0].x[2] << '\n'
            << "vx = " << tracks[0].x[3] << '\n'
            << "vy = " << tracks[0].x[4] << '\n'
            << "vz = " << tracks[0].x[5] << '\n';
    }

    std::cout
        << "\nExecution completed.\n";

    std::cout
        << "==========================================\n";

    return failed_updates == 0 ? 0 : 1;
}

