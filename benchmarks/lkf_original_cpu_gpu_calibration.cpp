
#include "../common/lkf_conventional.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Implemented in lkf/lkf_original_gpu.cu
extern bool lkf_original_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int number_of_tracks,
    const KFParams& params
);

namespace calibration
{
    using Clock = std::chrono::steady_clock;

    struct Configuration
    {
        std::vector<int> sizes = {
            1, 10, 100, 1000, 5000,
            10000, 25000, 50000, 75000,
            100000, 150000, 250000,
            500000, 750000, 1000000
        };

        int warmup = 2;
        int repetitions = 9;
        int update_percent = 80;

        std::string csv =
            "benchmarks/lkf_original_cpu_gpu_calibration.csv";
    };

    struct Timing
    {
        double median = 0.0;
        double minimum = 0.0;
        double maximum = 0.0;
        double mean = 0.0;
    };

    static bool parse_sizes(
        const std::string& input,
        std::vector<int>& sizes)
    {
        sizes.clear();

        std::stringstream stream(input);
        std::string token;

        while (std::getline(stream, token, ','))
        {
            char* end = nullptr;

            long value = std::strtol(
                token.c_str(), &end, 10);

            if (end == token.c_str() ||
                *end != '\0' ||
                value <= 0 ||
                value > 5000000)
                return false;

            sizes.push_back(static_cast<int>(value));
        }

        return !sizes.empty();
    }

    static bool parse_arguments(
        int argc,
        char** argv,
        Configuration& config)
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];

            if (arg == "--sizes" && i + 1 < argc)
            {
                if (!parse_sizes(argv[++i], config.sizes))
                    return false;
            }
            else if (arg == "--warmup" && i + 1 < argc)
            {
                config.warmup = std::atoi(argv[++i]);
            }
            else if (arg == "--repetitions" && i + 1 < argc)
            {
                config.repetitions = std::atoi(argv[++i]);
            }
            else if (arg == "--update-percent" && i + 1 < argc)
            {
                config.update_percent = std::atoi(argv[++i]);
            }
            else if (arg == "--csv" && i + 1 < argc)
            {
                config.csv = argv[++i];
            }
            else if (arg == "--help")
            {
                std::cout
                    << "--sizes 1,10,100,1000\n"
                    << "--warmup N\n"
                    << "--repetitions N\n"
                    << "--update-percent 0-100\n"
                    << "--csv filename.csv\n";

                return false;
            }
            else
            {
                return false;
            }
        }

        return config.warmup >= 0 &&
               config.repetitions >= 3 &&
               config.update_percent >= 0 &&
               config.update_percent <= 100;
    }

    // --------------------------------------------------------
    // Controlled 3D trajectory and measurement generation
    // --------------------------------------------------------

    static void generate_workload(
        int count,
        int update_percent,
        std::vector<Track>& tracks,
        std::vector<Meas>& measurements)
    {
        tracks.resize(count);
        measurements.resize(count);

        for (int i = 0; i < count; ++i)
        {
            Track& track = tracks[i];
            Meas& measurement = measurements[i];

            const double id = static_cast<double>(i);

            track.x[0] = 10.0 + 0.01 * id;
            track.x[1] = 20.0 + 0.005 * id;
            track.x[2] = 30.0 + 0.002 * id;

            track.x[3] = 1.0 + 0.0001 * id;
            track.x[4] = 0.5 + 0.0002 * id;
            track.x[5] = 0.2 + 0.0001 * id;

            for (int r = 0; r < NS; ++r)
            {
                for (int c = 0; c < NS; ++c)
                {
                    track.P[r * NS + c] =
                        (r == c) ? 1.0 : 0.0;
                }
            }

            measurement.valid =
                ((i % 100) < update_percent);

            const double noise =
                0.001 * static_cast<double>(i % 17);

            measurement.z[0] = track.x[0] + noise;
            measurement.z[1] = track.x[1] - noise;
            measurement.z[2] = track.x[2] + noise;
        }
    }

    // --------------------------------------------------------
    // CPU-only execution
    //
    // Independent tracks are processed in parallel.
    // Dependencies within one track remain unchanged.
    // --------------------------------------------------------

    static bool execute_cpu(
        Track* tracks,
        const Meas* measurements,
        int count,
        const KFParams& params)
    {
        if (!tracks || !measurements || count <= 0)
            return false;

        int success = 1;

        #pragma omp parallel for schedule(static) reduction(&:success)
        for (int i = 0; i < count; ++i)
        {
            const bool result = lkf_conv_step(
                &tracks[i],
                &measurements[i],
                &params
            );

            success &= result ? 1 : 0;
        }

        return success != 0;
    }

    // --------------------------------------------------------
    // GPU-only execution
    //
    // Existing GPU wrapper includes its own:
    // allocation, H2D transfer, kernel execution,
    // synchronisation and D2H transfer.
    // --------------------------------------------------------

    static bool execute_gpu(
        Track* tracks,
        const Meas* measurements,
        int count,
        const KFParams& params)
    {
        return lkf_original_gpu_step(
            tracks,
            measurements,
            count,
            params
        );
    }

    // --------------------------------------------------------
    // Numerical comparison
    // --------------------------------------------------------

    static bool compare_results(
        const std::vector<Track>& cpu,
        const std::vector<Track>& gpu,
        double tolerance = 1.0e-7)
    {
        if (cpu.size() != gpu.size())
            return false;

        for (std::size_t i = 0; i < cpu.size(); ++i)
        {
            for (int j = 0; j < NS; ++j)
            {
                const double a = cpu[i].x[j];
                const double b = gpu[i].x[j];

                if (std::abs(a - b) >
                    tolerance * std::max(1.0, std::abs(a)))
                    return false;
            }

            for (int j = 0; j < NS * NS; ++j)
            {
                const double a = cpu[i].P[j];
                const double b = gpu[i].P[j];

                if (std::abs(a - b) >
                    tolerance * std::max(1.0, std::abs(a)))
                    return false;
            }
        }

        return true;
    }

    // --------------------------------------------------------
    // Statistical calculations
    // --------------------------------------------------------

    static Timing calculate_timing(
        std::vector<double> values)
    {
        std::sort(values.begin(), values.end());

        Timing result;

        result.minimum = values.front();
        result.maximum = values.back();

        const std::size_t n = values.size();

        if (n % 2 == 0)
        {
            result.median =
                (values[n / 2 - 1] + values[n / 2]) / 2.0;
        }
        else
        {
            result.median = values[n / 2];
        }

        result.mean =
            std::accumulate(values.begin(), values.end(), 0.0)
            / static_cast<double>(n);

        return result;
    }

    // --------------------------------------------------------
    // CPU timing
    // --------------------------------------------------------

    static bool benchmark_cpu(
        const std::vector<Track>& initial_tracks,
        const std::vector<Meas>& measurements,
        const KFParams& params,
        int warmup,
        int repetitions,
        Timing& timing)
    {
        std::vector<double> samples;

        std::vector<Track> working;

        for (int i = 0; i < warmup + repetitions; ++i)
        {
            working = initial_tracks;

            const auto start = Clock::now();

            if (!execute_cpu(
                working.data(),
                measurements.data(),
                static_cast<int>(working.size()),
                params))
                return false;

            const auto stop = Clock::now();

            if (i >= warmup)
            {
                const double elapsed =
                    std::chrono::duration<double, std::milli>(
                        stop - start).count();

                samples.push_back(elapsed);
            }
        }

        timing = calculate_timing(samples);

        return true;
    }

    // --------------------------------------------------------
    // GPU timing
    // --------------------------------------------------------

    static bool benchmark_gpu(
        const std::vector<Track>& initial_tracks,
        const std::vector<Meas>& measurements,
        const KFParams& params,
        int warmup,
        int repetitions,
        Timing& timing)
    {
        std::vector<double> samples;

        std::vector<Track> working;

        for (int i = 0; i < warmup + repetitions; ++i)
        {
            working = initial_tracks;

            const auto start = Clock::now();

            if (!execute_gpu(
                working.data(),
                measurements.data(),
                static_cast<int>(working.size()),
                params))
                return false;

            const auto stop = Clock::now();

            if (i >= warmup)
            {
                const double elapsed =
                    std::chrono::duration<double, std::milli>(
                        stop - start).count();

                samples.push_back(elapsed);
            }
        }

        timing = calculate_timing(samples);

        return true;
    }

    // --------------------------------------------------------
    // Main calibration experiment
    // --------------------------------------------------------

    static bool run(const Configuration& config)
    {
        KFParams params;

        params.dt = 0.1;
        params.sa2 = 1.0;

        for (int i = 0; i < 9; ++i)
            params.R[i] = 0.0;

        params.R[0] = 1.0;
        params.R[4] = 1.0;
        params.R[8] = 1.0;

        std::ofstream csv(config.csv);

        if (!csv.is_open())
        {
            std::cerr << "Cannot create CSV file.\n";
            return false;
        }

        csv << "tracks,updated_tracks,prediction_only_tracks,"
            << "new_tracks,update_percent,"
            << "cpu_median_ms,cpu_min_ms,cpu_max_ms,"
            << "gpu_end_to_end_median_ms,"
            << "gpu_min_ms,gpu_max_ms,"
            << "cpu_throughput_tracks_per_sec,"
            << "gpu_throughput_tracks_per_sec,"
            << "gpu_over_cpu_ratio,"
            << "faster_backend,"
            << "numerical_validation\n";

        csv << std::setprecision(12);

#ifdef _OPENMP
        std::cout << "OpenMP threads: "
                  << omp_get_max_threads() << "\n";
#else
        std::cout << "OpenMP unavailable: CPU will use one thread.\n";
#endif

        std::cout << "\n===== ORIGINAL LKF CALIBRATION =====\n";

        for (int count : config.sizes)
        {
            std::cout << "\nWorkload: "
                      << count << " tracks\n";

            std::vector<Track> initial_tracks;
            std::vector<Meas> measurements;

            generate_workload(
                count,
                config.update_percent,
                initial_tracks,
                measurements
            );

            // First verify numerical agreement.
            std::vector<Track> cpu_check = initial_tracks;
            std::vector<Track> gpu_check = initial_tracks;

            if (!execute_cpu(
                cpu_check.data(),
                measurements.data(),
                count,
                params))
            {
                std::cerr << "CPU validation failed.\n";
                return false;
            }

            if (!execute_gpu(
                gpu_check.data(),
                measurements.data(),
                count,
                params))
            {
                std::cerr << "GPU validation failed.\n";
                return false;
            }

            const bool valid =
                compare_results(cpu_check, gpu_check);

            if (!valid)
            {
                std::cerr
                    << "Numerical mismatch at "
                    << count << " tracks. "
                    << "This workload will not be used "
                    << "for crossover calibration.\n";

                return false;
            }

            Timing cpu;
            Timing gpu;

            if (!benchmark_cpu(
                initial_tracks,
                measurements,
                params,
                config.warmup,
                config.repetitions,
                cpu))
                return false;

            if (!benchmark_gpu(
                initial_tracks,
                measurements,
                params,
                config.warmup,
                config.repetitions,
                gpu))
                return false;

            const double cpu_rate =
                count / (cpu.median / 1000.0);

            const double gpu_rate =
                count / (gpu.median / 1000.0);

            const double ratio =
                gpu.median / cpu.median;

            const std::string faster =
                (cpu.median < gpu.median) ? "CPU" : "GPU";

            const int updated =
                count * config.update_percent / 100;

            const int prediction_only =
                count - updated;

            std::cout
                << "CPU median: " << cpu.median << " ms\n"
                << "GPU end-to-end median: "
                << gpu.median << " ms\n"
                << "GPU/CPU ratio: " << ratio << "\n"
                << "Faster backend: " << faster << "\n"
                << "Validation: PASSED\n";

            csv << count << ","
                << updated << ","
                << prediction_only << ","
                << 0 << ","
                << config.update_percent << ","
                << cpu.median << ","
                << cpu.minimum << ","
                << cpu.maximum << ","
                << gpu.median << ","
                << gpu.minimum << ","
                << gpu.maximum << ","
                << cpu_rate << ","
                << gpu_rate << ","
                << ratio << ","
                << faster << ","
                << "PASS\n";
        }

        csv.close();

        std::cout
            << "\n===== CALIBRATION COMPLETED =====\n"
            << "Results: " << config.csv << "\n";

        return true;
    }
}

int main(int argc, char** argv)
{
    calibration::Configuration config;

    if (!calibration::parse_arguments(
        argc, argv, config))
    {
        return 1;
    }

    if (!calibration::run(config))
    {
        std::cerr << "\nCalibration failed.\n";
        return 2;
    }

    return 0;
}

