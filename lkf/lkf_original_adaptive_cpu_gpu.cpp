
#include <cstdio>
#include <thread>
#include <algorithm>
#include <cstring>
#include <new>

#include "../common/lkf_conventional.h"

// ============================================================
// ORIGINAL LKF: ADAPTIVE CPU-GPU HETEROGENEOUS ACCELERATION
//
// CPU:
//     lkf_conv_step()
//
// GPU:
//     lkf_original_gpu_step()
//
// Execution:
//     Small workload  -> CPU only
//     Large workload  -> CPU + GPU simultaneously
//
// GPU failure:
//     Restore GPU-assigned tracks and execute them on CPU.
//
// Mathematical operations remain unchanged.
// ============================================================


// ============================================================
// GPU FUNCTION DECLARATION
// Implemented in lkf_original_gpu.cu
// ============================================================

extern bool lkf_original_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int number_of_tracks,
    const KFParams& params);


// ============================================================
// INITIAL ADAPTIVE CONFIGURATION
// ============================================================

namespace
{
    constexpr int GPU_MINIMUM_TRACKS = 256;

    constexpr double CPU_WORKLOAD_FRACTION = 0.20;


    // ========================================================
    // CPU RANGE EXECUTION
    // ========================================================

    bool execute_cpu_range(
        Track* tracks,
        const Meas* measurements,
        int start,
        int end,
        const KFParams* params)
    {
        for (int i = start; i < end; ++i)
        {
            const bool success = lkf_conv_step(
                &tracks[i],
                &measurements[i],
                params);

            if (!success)
                return false;
        }

        return true;
    }


    // ========================================================
    // CPU WORKER FOR HETEROGENEOUS EXECUTION
    // ========================================================

    void cpu_worker_function(
        Track* tracks,
        const Meas* measurements,
        int start,
        int end,
        const KFParams* params,
        bool* result)
    {
        *result = execute_cpu_range(
            tracks,
            measurements,
            start,
            end,
            params);
    }
}


// ============================================================
// PUBLIC ADAPTIVE CPU-GPU LKF FUNCTION
// ============================================================

bool lkf_original_adaptive_cpu_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int number_of_tracks,
    const KFParams& params)
{
    // ========================================================
    // STEP 1: INPUT VALIDATION
    // ========================================================

    if (tracks == nullptr ||
        measurements == nullptr ||
        number_of_tracks <= 0)
    {
        return false;
    }


    // ========================================================
    // STEP 2: CPU-ONLY EXECUTION FOR SMALL WORKLOADS
    // ========================================================

    if (number_of_tracks < GPU_MINIMUM_TRACKS)
    {
        return execute_cpu_range(
            tracks,
            measurements,
            0,
            number_of_tracks,
            &params);
    }


    // ========================================================
    // STEP 3: DETERMINE CPU-GPU WORKLOAD DISTRIBUTION
    // ========================================================

    int cpu_tracks = static_cast<int>(
        number_of_tracks * CPU_WORKLOAD_FRACTION);

    cpu_tracks = std::max(1, cpu_tracks);

    cpu_tracks = std::min(
        cpu_tracks,
        number_of_tracks - 1);

    const int gpu_tracks =
        number_of_tracks - cpu_tracks;


    // ========================================================
    // STEP 4: BACK UP GPU-ASSIGNED TRACKS
    //
    // Required for safe recovery if GPU execution fails.
    // ========================================================

    Track* gpu_backup =
        new (std::nothrow) Track[gpu_tracks];

    if (gpu_backup == nullptr)
    {
        // Memory allocation failure:
        // Execute the entire workload on CPU.

        return execute_cpu_range(
            tracks,
            measurements,
            0,
            number_of_tracks,
            &params);
    }

    std::memcpy(
        gpu_backup,
        tracks + cpu_tracks,
        sizeof(Track) * gpu_tracks);


    // ========================================================
    // STEP 5: START CPU EXECUTION
    //
    // CPU processes the first portion of tracks.
    // ========================================================

    bool cpu_success = false;

    std::thread cpu_worker;

    try
    {
        cpu_worker = std::thread(
            cpu_worker_function,
            tracks,
            measurements,
            0,
            cpu_tracks,
            &params,
            &cpu_success);
    }
    catch (...)
    {
        delete[] gpu_backup;

        // If CPU thread creation fails, execute everything
        // on the current thread using the CPU.

        return execute_cpu_range(
            tracks,
            measurements,
            0,
            number_of_tracks,
            &params);
    }


    // ========================================================
    // STEP 6: GPU EXECUTION
    //
    // GPU processes the remaining tracks.
    //
    // CPU and GPU work on separate track ranges.
    // ========================================================

    const bool gpu_success =
        lkf_original_gpu_step(
            tracks + cpu_tracks,
            measurements + cpu_tracks,
            gpu_tracks,
            params);


    // ========================================================
    // STEP 7: WAIT FOR CPU EXECUTION
    // ========================================================

    cpu_worker.join();


    // ========================================================
    // STEP 8: GPU FAILURE RECOVERY
    //
    // Restore the original GPU tracks before CPU fallback.
    // This prevents double execution of the same KF step.
    // ========================================================

    if (!gpu_success)
    {
        std::memcpy(
            tracks + cpu_tracks,
            gpu_backup,
            sizeof(Track) * gpu_tracks);
    }

    delete[] gpu_backup;


    // ========================================================
    // STEP 9: HANDLE GPU FAILURE
    // ========================================================

    if (!gpu_success)
    {
        const bool fallback_success =
            execute_cpu_range(
                tracks,
                measurements,
                cpu_tracks,
                number_of_tracks,
                &params);

        return cpu_success && fallback_success;
    }


    // ========================================================
    // STEP 10: VERIFY CPU EXECUTION
    // ========================================================

    if (!cpu_success)
        return false;


    // ========================================================
    // STEP 11: HETEROGENEOUS EXECUTION COMPLETED
    // ========================================================

    return true;
}
