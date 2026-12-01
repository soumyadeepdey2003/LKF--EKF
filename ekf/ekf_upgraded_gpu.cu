#include "../common/ekf_upgraded.h"

#include <cuda_runtime.h>

#include <iostream>
#include <vector>

using namespace ekf_upgraded;

// ------------------------------------------------------------
// CUDA error checking
// ------------------------------------------------------------

static bool cuda_check(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        std::cerr << operation << ": "
                  << cudaGetErrorString(error) << "\n";

        return false;
    }

    return true;
}

// ------------------------------------------------------------
// GPU kernel
//
// One CUDA thread processes one independent object.
// All operations within an individual EKF retain their
// required mathematical dependency order.
// ------------------------------------------------------------

__global__ void ekf_upgraded_kernel(
    Track* tracks,
    const Meas* measurements,
    int count,
    Params params,
    int* errors)
{
    const int index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count)
        return;

    bool result = step(
        &tracks[index],
        &measurements[index],
        &params
    );

    if (!result)
        atomicAdd(errors, 1);
}

// ------------------------------------------------------------
// GPU host wrapper
//
// Includes:
// 1. Device allocation
// 2. Host-to-device transfer
// 3. Kernel execution
// 4. Synchronization
// 5. Error retrieval
// 6. Device-to-host transfer
// 7. Memory release
// ------------------------------------------------------------

bool ekf_upgraded_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int count,
    const Params& params)
{
    if (!tracks || !measurements || count <= 0)
        return false;

    Track* d_tracks = nullptr;
    Meas* d_measurements = nullptr;
    int* d_errors = nullptr;

    int errors = 0;

    const size_t track_bytes =
        sizeof(Track) * static_cast<size_t>(count);

    const size_t measurement_bytes =
        sizeof(Meas) * static_cast<size_t>(count);

    bool success = false;

    do
    {
        if (!cuda_check(
            cudaMalloc(&d_tracks, track_bytes),
            "Allocate GPU tracks"))
            break;

        if (!cuda_check(
            cudaMalloc(&d_measurements, measurement_bytes),
            "Allocate GPU measurements"))
            break;

        if (!cuda_check(
            cudaMalloc(&d_errors, sizeof(int)),
            "Allocate GPU error counter"))
            break;

        if (!cuda_check(
            cudaMemcpy(
                d_tracks,
                tracks,
                track_bytes,
                cudaMemcpyHostToDevice),
            "Copy tracks to GPU"))
            break;

        if (!cuda_check(
            cudaMemcpy(
                d_measurements,
                measurements,
                measurement_bytes,
                cudaMemcpyHostToDevice),
            "Copy measurements to GPU"))
            break;

        if (!cuda_check(
            cudaMemset(d_errors, 0, sizeof(int)),
            "Initialize GPU error counter"))
            break;

        const int threads = 128;
        const int blocks = (count + threads - 1) / threads;

        ekf_upgraded_kernel<<<blocks, threads>>>(
            d_tracks,
            d_measurements,
            count,
            params,
            d_errors
        );

        if (!cuda_check(
            cudaGetLastError(),
            "Launch EKF kernel"))
            break;

        if (!cuda_check(
            cudaDeviceSynchronize(),
            "Synchronize EKF kernel"))
            break;

        if (!cuda_check(
            cudaMemcpy(
                &errors,
                d_errors,
                sizeof(int),
                cudaMemcpyDeviceToHost),
            "Retrieve GPU errors"))
            break;

        if (errors != 0)
        {
            std::cerr << "GPU EKF failed for "
                      << errors << " tracks.\n";
            break;
        }

        if (!cuda_check(
            cudaMemcpy(
                tracks,
                d_tracks,
                track_bytes,
                cudaMemcpyDeviceToHost),
            "Copy corrected tracks to CPU"))
            break;

        success = true;

    } while (false);

    if (d_tracks)
        cudaFree(d_tracks);

    if (d_measurements)
        cudaFree(d_measurements);

    if (d_errors)
        cudaFree(d_errors);

    return success;
}

// ------------------------------------------------------------
// Optional standalone GPU test
// Define EKF_UPGRADED_GPU_MAIN when compiling.
// ------------------------------------------------------------

#ifdef EKF_UPGRADED_GPU_MAIN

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

    if (!ekf_upgraded_gpu_step(
        tracks.data(),
        measurements.data(),
        count,
        params))
    {
        std::cerr << "GPU EKF execution failed.\n";
        return 1;
    }

    std::cout << "Upgraded GPU EKF successful.\n";
    std::cout << "Tracks processed: " << count << "\n";

    std::cout << "First corrected position: "
              << tracks[0].x[0] << ", "
              << tracks[0].x[1] << ", "
              << tracks[0].x[2] << "\n";

    return 0;
}

#endif
