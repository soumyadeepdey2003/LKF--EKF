#include "../common/ekf_upgraded.h"

#include <iostream>
#include <vector>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace ekf_upgraded;

// ------------------------------------------------------------
// CPU upgraded EKF
// Each track is independent.
// OpenMP distributes tracks among CPU threads.
// ------------------------------------------------------------

bool ekf_upgraded_cpu_step(
    Track* tracks,
    const Meas* measurements,
    int count,
    const Params& params)
{
    if (!tracks || !measurements || count <= 0)
        return false;

    int success = 1;

    #pragma omp parallel for schedule(static) reduction(&:success)
    for (int i = 0; i < count; ++i)
    {
        const bool result = step(
            &tracks[i],
            &measurements[i],
            &params
        );

        success &= result ? 1 : 0;
    }

    return success != 0;
}

// ------------------------------------------------------------
// Optional standalone CPU test
// Define EKF_UPGRADED_CPU_MAIN when compiling.
// ------------------------------------------------------------

#ifdef EKF_UPGRADED_CPU_MAIN

int main(int argc, char** argv)
{
    int count = 1000;

    if (argc > 1)
        count = std::max(1, std::atoi(argv[1]));

    std::vector<Track> tracks(count);
    std::vector<Meas> measurements(count);

    Params params;

    params.dt = 0.1;
    params.sa2 = 1.0;

    for (int i = 0; i < count; ++i)
    {
        Track& t = tracks[i];

        t.x[0] = 100.0 + i * 0.01;
        t.x[1] = 50.0 + i * 0.01;
        t.x[2] = 30.0 + i * 0.01;

        t.x[3] = 1.0;
        t.x[4] = 0.5;
        t.x[5] = 0.2;

        for (int r = 0; r < 6; ++r)
            t.P[r * 6 + r] = 1.0;

        const double x = t.x[0];
        const double y = t.x[1];
        const double z = t.x[2];

        const double rho = std::sqrt(x*x + y*y + z*z);
        const double rxy = std::sqrt(x*x + y*y);

        measurements[i].valid = true;
        measurements[i].z[0] = rho + 0.01;
        measurements[i].z[1] = std::atan2(y, x);
        measurements[i].z[2] = std::atan2(z, rxy);
    }

    bool result = ekf_upgraded_cpu_step(
        tracks.data(),
        measurements.data(),
        count,
        params
    );

    if (!result)
    {
        std::cerr << "CPU EKF execution failed.\n";
        return 1;
    }

    std::cout << "Upgraded CPU EKF successful.\n";
    std::cout << "Tracks processed: " << count << "\n";

#ifdef _OPENMP
    std::cout << "OpenMP threads: "
              << omp_get_max_threads() << "\n";
#endif

    std::cout << "First corrected position: "
              << tracks[0].x[0] << ", "
              << tracks[0].x[1] << ", "
              << tracks[0].x[2] << "\n";

    return 0;
}

#endif
