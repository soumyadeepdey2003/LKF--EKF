/*
 * ============================================================
 * ORIGINAL EXTENDED KALMAN FILTER (EKF)
 * CUDA GPU IMPLEMENTATION
 * ============================================================
 *
 * Research project: LKF / EKF 3D Multi-Object Tracking
 *
 * State:
 * X = [x, y, z, vx, vy, vz]^T
 *
 * Measurement:
 * Z = [range, azimuth, elevation]^T
 *
 * Motion model:
 * Constant velocity
 *
 * Measurement model:
 * Nonlinear spherical coordinates
 *
 * Implementation:
 * Conventional double-precision arithmetic
 * CUDA GPU parallel execution
 * Gaussian elimination with partial pivoting
 * Joseph covariance correction
 *
 * No CORDIC or lightweight approximations.
 * ============================================================
 */

#include <cuda_runtime.h>

#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>

namespace OriginalEKFGPU
{

constexpr int NX = 6;
constexpr int NZ = 3;
constexpr double PI = 3.14159265358979323846;

constexpr int THREADS = 256;

using State = std::array<double, NX>;
using Matrix6 = std::array<double, NX * NX>;
using Measurement = std::array<double, NZ>;
using Matrix3 = std::array<double, NZ * NZ>;

struct Parameters
{
    double dt = 0.1;
    double acceleration_noise = 1.0;

    Matrix3 R = {
        4.0, 0.0, 0.0,
        0.0, 0.0004, 0.0,
        0.0, 0.0, 0.0004
    };
};

struct Track
{
    State x{};
    Matrix6 P{};
};

struct DeviceTrack
{
    double* x;
    double* P;
};

inline void check_cuda(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

inline int blocks(int count)
{
    return (count + THREADS - 1) / THREADS;
}

// ============================================================
// DEVICE INDEXING
// ============================================================

__device__ inline int idx6(int object, int r, int c)
{
    return object * 36 + r * 6 + c;
}

__device__ inline int idx3(int object, int r, int c)
{
    return object * 9 + r * 3 + c;
}

__device__ inline int idxH(int object, int r, int c)
{
    return object * 18 + r * 6 + c;
}

__device__ inline int idxK(int object, int r, int c)
{
    return object * 18 + r * 3 + c;
}

// ============================================================
// 1. STATE PREDICTION
//
// X- = F X+
//
// Each CUDA thread calculates one state component.
// ============================================================

__global__ void state_prediction_kernel(
    double* state,
    int object_count,
    double dt
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * NX)
        return;

    int object = id / NX;
    int component = id % NX;

    if (component < 3)
    {
        state[id] +=
            dt * state[object * NX + component + 3];
    }
}

// ============================================================
// 2. COVARIANCE PREDICTION
//
// P- = F P+ F^T + Q
//
// Each thread calculates one matrix element.
// ============================================================

__global__ void covariance_prediction_kernel(
    const double* P,
    double* Pp,
    int object_count,
    double dt,
    double sigma_a
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * 36)
        return;

    int object = id / 36;
    int element = id % 36;

    int r = element / 6;
    int c = element % 6;

    double value = P[idx6(object, r, c)];

    if (r < 3)
    {
        value +=
            dt * P[idx6(object, r + 3, c)];
    }

    if (c < 3)
    {
        value +=
            dt * P[idx6(object, r, c + 3)];

        if (r < 3)
        {
            value +=
                dt * dt * P[idx6(object, r + 3, c + 3)];
        }
    }

    double dt2 = dt * dt;
    double dt3 = dt2 * dt;
    double dt4 = dt3 * dt;

    double qpp =
        sigma_a * sigma_a * dt4 / 4.0;

    double qpv =
        sigma_a * sigma_a * dt3 / 2.0;

    double qvv =
        sigma_a * sigma_a * dt2;

    if (r < 3 && c < 3 && r == c)
        value += qpp;

    if (r < 3 && c == r + 3)
        value += qpv;

    if (c < 3 && r == c + 3)
        value += qpv;

    if (r >= 3 && c >= 3 && r == c)
        value += qvv;

    Pp[id] = value;
}

// ============================================================
// 3. SPHERICAL MEASUREMENT PREDICTION
//
// h(X) = [range, azimuth, elevation]
//
// Three independent measurement calculations per object.
// ============================================================

__global__ void measurement_prediction_kernel(
    const double* state,
    double* predicted,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * NZ)
        return;

    int object = id / NZ;
    int component = id % NZ;

    double x = state[object * NX];
    double y = state[object * NX + 1];
    double z = state[object * NX + 2];

    double horizontal = sqrt(x*x + y*y);
    double range = sqrt(x*x + y*y + z*z);

    if (component == 0)
        predicted[id] = range;

    else if (component == 1)
        predicted[id] = atan2(y, x);

    else
        predicted[id] = atan2(z, horizontal);
}

// ============================================================
// 4. MEASUREMENT JACOBIAN
//
// H = dh(X)/dX
//
// Each thread calculates one Jacobian element.
// ============================================================

__global__ void jacobian_kernel(
    const double* state,
    double* H,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * 18)
        return;

    int object = id / 18;
    int element = id % 18;

    int r = element / 6;
    int c = element % 6;

    double x = state[object * NX];
    double y = state[object * NX + 1];
    double z = state[object * NX + 2];

    double h2 = x*x + y*y;
    double h = sqrt(h2);

    double range2 = h2 + z*z;
    double range = sqrt(range2);

    double value = 0.0;

    if (range > 1e-10 && h > 1e-10)
    {
        if (r == 0 && c == 0)
            value = x / range;

        else if (r == 0 && c == 1)
            value = y / range;

        else if (r == 0 && c == 2)
            value = z / range;

        else if (r == 1 && c == 0)
            value = -y / h2;

        else if (r == 1 && c == 1)
            value = x / h2;

        else if (r == 2 && c == 0)
            value = -x * z / (range2 * h);

        else if (r == 2 && c == 1)
            value = -y * z / (range2 * h);

        else if (r == 2 && c == 2)
            value = h / range2;
    }

    H[id] = value;
}

// ============================================================
// 5. INNOVATION
//
// nu = Z - h(X-)
//
// Angles are wrapped into [-PI, PI].
// ============================================================

__global__ void innovation_kernel(
    const double* observed,
    const double* predicted,
    double* innovation,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * NZ)
        return;

    double value = observed[id] - predicted[id];

    if (id % NZ != 0)
    {
        while (value > PI)
            value -= 2.0 * PI;

        while (value < -PI)
            value += 2.0 * PI;
    }

    innovation[id] = value;
}

// ============================================================
// 6. INNOVATION COVARIANCE
//
// S = H P- H^T + R
//
// Each thread calculates one S matrix element.
// ============================================================

__global__ void innovation_covariance_kernel(
    const double* P,
    const double* H,
    const double* R,
    double* S,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * 9)
        return;

    int object = id / 9;
    int element = id % 9;

    int r = element / 3;
    int c = element % 3;

    double sum = 0.0;

    for (int k = 0; k < NX; ++k)
    {
        for (int j = 0; j < NX; ++j)
        {
            sum +=
                H[idxH(object, r, k)] *
                P[idx6(object, k, j)] *
                H[idxH(object, c, j)];
        }
    }

    S[id] = sum + R[r * 3 + c];
}

// ============================================================
// 7. GAUSSIAN ELIMINATION
//
// Solves:
//
// S * X = H * P-
//
// Partial pivoting.
//
// This small 3x3 control-dependent solve is performed
// per object. Other matrix operations are element-parallel.
// ============================================================

__global__ void solve_gain_kernel(
    const double* S,
    const double* H,
    const double* P,
    double* K,
    int object_count,
    int* status
)
{
    int object = blockIdx.x * blockDim.x + threadIdx.x;

    if (object >= object_count)
        return;

    double A[9];
    double B[18] = {};

    // Copy S.
    for (int i = 0; i < 9; ++i)
        A[i] = S[object * 9 + i];

    // B = H * P
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 6; ++c)
        {
            for (int j = 0; j < 6; ++j)
            {
                B[r * 6 + c] +=
                    H[idxH(object, r, j)] *
                    P[idx6(object, j, c)];
            }
        }
    }

    // Gaussian elimination with partial pivoting.
    for (int k = 0; k < 3; ++k)
    {
        int pivot = k;

        double largest = fabs(A[k * 3 + k]);

        for (int r = k + 1; r < 3; ++r)
        {
            double value = fabs(A[r * 3 + k]);

            if (value > largest)
            {
                largest = value;
                pivot = r;
            }
        }

        if (largest < 1e-12)
        {
            status[object] = 0;
            return;
        }

        if (pivot != k)
        {
            for (int c = 0; c < 3; ++c)
                swap(A[k * 3 + c], A[pivot * 3 + c]);

            for (int c = 0; c < 6; ++c)
                swap(B[k * 6 + c], B[pivot * 6 + c]);
        }

        double diagonal = A[k * 3 + k];

        for (int c = k; c < 3; ++c)
            A[k * 3 + c] /= diagonal;

        for (int c = 0; c < 6; ++c)
            B[k * 6 + c] /= diagonal;

        for (int r = 0; r < 3; ++r)
        {
            if (r == k)
                continue;

            double factor = A[r * 3 + k];

            for (int c = k; c < 3; ++c)
                A[r * 3 + c] -= factor * A[k * 3 + c];

            for (int c = 0; c < 6; ++c)
                B[r * 6 + c] -= factor * B[k * 6 + c];
        }
    }

    // K = transpose(B)
    for (int r = 0; r < 6; ++r)
    {
        for (int c = 0; c < 3; ++c)
        {
            K[idxK(object, r, c)] = B[c * 6 + r];
        }
    }

    status[object] = 1;
}

// ============================================================
// 8. STATE CORRECTION
//
// X+ = X- + K * innovation
//
// One CUDA thread calculates one state component.
// ============================================================

__global__ void state_correction_kernel(
    double* state,
    const double* K,
    const double* innovation,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * NX)
        return;

    int object = id / NX;
    int r = id % NX;

    double correction = 0.0;

    for (int c = 0; c < NZ; ++c)
    {
        correction +=
            K[idxK(object, r, c)] *
            innovation[object * NZ + c];
    }

    state[id] += correction;
}

// ============================================================
// 9. JOSEPH COVARIANCE CORRECTION
//
// P+ = (I-KH)P-(I-KH)^T + KRK^T
//
// Every matrix element is calculated independently.
// ============================================================

__global__ void joseph_covariance_kernel(
    const double* P,
    const double* K,
    const double* H,
    const double* R,
    double* posterior,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * 36)
        return;

    int object = id / 36;
    int element = id % 36;

    int r = element / 6;
    int c = element % 6;

    double M_r[18];
    double M_c[18];

    // M = I - KH
    for (int j = 0; j < 6; ++j)
    {
        double sr = (r == j) ? 1.0 : 0.0;
        double sc = (c == j) ? 1.0 : 0.0;

        for (int k = 0; k < 3; ++k)
        {
            sr -= K[idxK(object, r, k)] *
                  H[idxH(object, k, j)];

            sc -= K[idxK(object, c, k)] *
                  H[idxH(object, k, j)];
        }

        M_r[j] = sr;
        M_c[j] = sc;
    }

    // First Joseph term.
    double first = 0.0;

    for (int a = 0; a < 6; ++a)
    {
        for (int b = 0; b < 6; ++b)
        {
            first +=
                M_r[a] *
                P[idx6(object, a, b)] *
                M_c[b];
        }
    }

    // Second Joseph term: K R K^T.
    double second = 0.0;

    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            second +=
                K[idxK(object, r, a)] *
                R[a * 3 + b] *
                K[idxK(object, c, b)];
        }
    }

    posterior[id] = first + second;
}

// ============================================================
// 10. COVARIANCE SYMMETRIZATION
// ============================================================

__global__ void symmetrize_kernel(
    double* P,
    int object_count
)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= object_count * 36)
        return;

    int object = id / 36;
    int element = id % 36;

    int r = element / 6;
    int c = element % 6;

    if (r <= c)
    {
        double value =
            0.5 * (
                P[idx6(object, r, c)] +
                P[idx6(object, c, r)]
            );

        P[idx6(object, r, c)] = value;
        P[idx6(object, c, r)] = value;
    }
}

// ============================================================
// 11. COMPLETE GPU EKF PIPELINE
// ============================================================

class OriginalEKF
{
private:

    int count = 0;

    double* d_state = nullptr;
    double* d_P = nullptr;
    double* d_Pp = nullptr;

    double* d_measurement = nullptr;
    double* d_predicted = nullptr;
    double* d_innovation = nullptr;

    double* d_H = nullptr;
    double* d_R = nullptr;
    double* d_S = nullptr;

    double* d_K = nullptr;
    double* d_posterior = nullptr;

    int* d_status = nullptr;

public:

    explicit OriginalEKF(int object_count)
        : count(object_count)
    {
        if (count <= 0)
            throw std::runtime_error("Invalid object count.");

        check_cuda(cudaMalloc(
            &d_state, count * NX * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_P, count * 36 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_Pp, count * 36 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_measurement, count * NZ * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_predicted, count * NZ * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_innovation, count * NZ * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_H, count * 18 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_R, 9 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_S, count * 9 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_K, count * 18 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_posterior, count * 36 * sizeof(double)));

        check_cuda(cudaMalloc(
            &d_status, count * sizeof(int)));
    }

    ~OriginalEKF()
    {
        cudaFree(d_state);
        cudaFree(d_P);
        cudaFree(d_Pp);

        cudaFree(d_measurement);
        cudaFree(d_predicted);
        cudaFree(d_innovation);

        cudaFree(d_H);
        cudaFree(d_R);
        cudaFree(d_S);

        cudaFree(d_K);
        cudaFree(d_posterior);

        cudaFree(d_status);
    }

    void initialize(
        const std::vector<Track>& tracks,
        const Parameters& parameters
    )
    {
        std::vector<double> state(count * NX);
        std::vector<double> covariance(count * 36);

        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < NX; ++j)
                state[i * NX + j] = tracks[i].x[j];

            for (int j = 0; j < 36; ++j)
                covariance[i * 36 + j] = tracks[i].P[j];
        }

        check_cuda(cudaMemcpy(
            d_state, state.data(),
            state.size() * sizeof(double),
            cudaMemcpyHostToDevice));

        check_cuda(cudaMemcpy(
            d_P, covariance.data(),
            covariance.size() * sizeof(double),
            cudaMemcpyHostToDevice));

        check_cuda(cudaMemcpy(
            d_R, parameters.R.data(),
            9 * sizeof(double),
            cudaMemcpyHostToDevice));
    }

    void step(
        const std::vector<Measurement>& measurements,
        const Parameters& parameters
    )
    {
        std::vector<double> host_measurements(count * NZ);

        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < NZ; ++j)
            {
                host_measurements[i * NZ + j] =
                    measurements[i][j];
            }
        }

        check_cuda(cudaMemcpy(
            d_measurement,
            host_measurements.data(),
            host_measurements.size() * sizeof(double),
            cudaMemcpyHostToDevice));

        // Stage 1: State prediction.
        state_prediction_kernel<<<
            blocks(count * NX), THREADS>>>(
                d_state, count, parameters.dt);

        // Stage 2: Covariance prediction.
        covariance_prediction_kernel<<<
            blocks(count * 36), THREADS>>>(
                d_P, d_Pp, count,
                parameters.dt,
                parameters.acceleration_noise);

        // Stage 3: Measurement prediction.
        measurement_prediction_kernel<<<
            blocks(count * NZ), THREADS>>>(
                d_state, d_predicted, count);

        // Stage 4: Jacobian.
        jacobian_kernel<<<
            blocks(count * 18), THREADS>>>(
                d_state, d_H, count);

        // Stage 5: Innovation.
        innovation_kernel<<<
            blocks(count * NZ), THREADS>>>(
                d_measurement,
                d_predicted,
                d_innovation,
                count);

        // Stage 6: Innovation covariance.
        innovation_covariance_kernel<<<
            blocks(count * 9), THREADS>>>(
                d_Pp, d_H, d_R, d_S, count);

        // Stage 7: Kalman gain.
        solve_gain_kernel<<<
            blocks(count), THREADS>>>(
                d_S, d_H, d_Pp,
                d_K, count, d_status);

        // Stage 8: State correction.
        state_correction_kernel<<<
            blocks(count * NX), THREADS>>>(
                d_state, d_K, d_innovation, count);

        // Stage 9: Joseph covariance correction.
        joseph_covariance_kernel<<<
            blocks(count * 36), THREADS>>>(
                d_Pp, d_K, d_H, d_R,
                d_posterior, count);

        // Stage 10: Symmetrization.
        symmetrize_kernel<<<
            blocks(count * 36), THREADS>>>(
                d_posterior, count);

        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());

        // Retain predicted covariance if gain calculation failed.
        std::vector<int> status(count);

        check_cuda(cudaMemcpy(
            status.data(),
            d_status,
            count * sizeof(int),
            cudaMemcpyDeviceToHost));

        // Restore prediction for failed objects.
        std::vector<double> predicted(count * 36);

        check_cuda(cudaMemcpy(
            predicted.data(),
            d_Pp,
            predicted.size() * sizeof(double),
            cudaMemcpyDeviceToHost));

        std::vector<double> posterior(count * 36);

        check_cuda(cudaMemcpy(
            posterior.data(),
            d_posterior,
            posterior.size() * sizeof(double),
            cudaMemcpyDeviceToHost));

        for (int i = 0; i < count; ++i)
        {
            if (status[i] == 0)
            {
                for (int j = 0; j < 36; ++j)
                {
                    posterior[i * 36 + j] =
                        predicted[i * 36 + j];
                }
            }
        }

        check_cuda(cudaMemcpy(
            d_P,
            posterior.data(),
            posterior.size() * sizeof(double),
            cudaMemcpyHostToDevice));
    }

    std::vector<Track> download()
    {
        std::vector<Track> result(count);

        std::vector<double> state(count * NX);
        std::vector<double> covariance(count * 36);

        check_cuda(cudaMemcpy(
            state.data(),
            d_state,
            state.size() * sizeof(double),
            cudaMemcpyDeviceToHost));

        check_cuda(cudaMemcpy(
            covariance.data(),
            d_P,
            covariance.size() * sizeof(double),
            cudaMemcpyDeviceToHost));

        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < NX; ++j)
                result[i].x[j] = state[i * NX + j];

            for (int j = 0; j < 36; ++j)
                result[i].P[j] = covariance[i * 36 + j];
        }

        return result;
    }

    int failed_updates()
    {
        std::vector<int> status(count);

        check_cuda(cudaMemcpy(
            status.data(),
            d_status,
            count * sizeof(int),
            cudaMemcpyDeviceToHost));

        return static_cast<int>(
            std::count(status.begin(), status.end(), 0)
        );
    }
};

// ============================================================
// 12. INITIALIZATION
// ============================================================

Track initialize_track()
{
    Track track{};

    track.x = {
        100.0,
        50.0,
        20.0,
        2.0,
        1.0,
        0.5
    };

    for (int i = 0; i < NX; ++i)
        track.P[i * NX + i] =
            (i < 3) ? 25.0 : 10.0;

    return track;
}

// ============================================================
// 13. SYNTHETIC MEASUREMENT GENERATOR
// ============================================================

Measurement generate_measurement(
    const State& truth,
    int frame
)
{
    double x = truth[0];
    double y = truth[1];
    double z = truth[2];

    Measurement measurement{};

    double horizontal = std::sqrt(x*x + y*y);

    measurement[0] =
        std::sqrt(x*x + y*y + z*z);

    measurement[1] = std::atan2(y, x);

    measurement[2] = std::atan2(z, horizontal);

    double noise = static_cast<double>(frame);

    measurement[0] +=
        0.3 * std::sin(noise * 0.13);

    measurement[1] +=
        0.001 * std::sin(noise * 0.17);

    measurement[2] +=
        0.001 * std::cos(noise * 0.11);

    return measurement;
}

// ============================================================
// 14. MAIN
// ============================================================

} // namespace OriginalEKFGPU

int main(int argc, char* argv[])
{
    using namespace OriginalEKFGPU;

    int object_count = 100;
    int frames = 100;

    if (argc >= 2)
        object_count = std::atoi(argv[1]);

    if (argc >= 3)
        frames = std::atoi(argv[2]);

    if (object_count <= 0 || frames <= 0)
    {
        std::cerr << "Usage: "
                  << argv[0]
                  << " [object_count] [frames]\n";

        return 1;
    }

    try
    {
        Parameters parameters;

        std::vector<Track> tracks(object_count);
        std::vector<State> truth(object_count);

        for (int i = 0; i < object_count; ++i)
        {
            tracks[i] = initialize_track();

            tracks[i].x[0] += i * 5.0;

            truth[i] = tracks[i].x;
        }

        OriginalEKF gpu_filter(object_count);

        gpu_filter.initialize(tracks, parameters);

        std::cout
            << "\n========================================\n"
            << " ORIGINAL EKF - CUDA GPU\n"
            << "========================================\n";

        std::cout << "Objects: "
                  << object_count << '\n';

        std::cout << "Frames : "
                  << frames << '\n';

        std::cout
            << "Execution: CUDA GPU\n"
            << "Precision: double\n"
            << "Measurement: Range / Azimuth / Elevation\n"
            << "Solver: Gaussian elimination\n"
            << "Covariance: Joseph form\n";

        std::cout
            << "========================================\n";

        int failed_updates = 0;

        for (int frame = 0; frame < frames; ++frame)
        {
            std::vector<Measurement> measurements(
                object_count
            );

            for (int object = 0;
                 object < object_count;
                 ++object)
            {
                truth[object][0] +=
                    parameters.dt * truth[object][3];

                truth[object][1] +=
                    parameters.dt * truth[object][4];

                truth[object][2] +=
                    parameters.dt * truth[object][5];

                measurements[object] =
                    generate_measurement(
                        truth[object], frame
                    );
            }

            gpu_filter.step(
                measurements, parameters
            );

            if (frame % 100 == 0)
            {
                std::cout
                    << "Processed frame: "
                    << frame << '\n';
            }
        }

        std::vector<Track> results =
            gpu_filter.download();

        failed_updates =
            gpu_filter.failed_updates();

        std::cout
            << "\n============= FINAL RESULTS =============\n";

        std::cout << "Failed updates: "
                  << failed_updates << '\n';

        std::cout << std::fixed
                  << std::setprecision(6);

        if (!results.empty())
        {
            std::cout
                << "\nFirst tracked object:\n";

            std::cout
                << "x  = " << results[0].x[0] << '\n';

            std::cout
                << "y  = " << results[0].x[1] << '\n';

            std::cout
                << "z  = " << results[0].x[2] << '\n';

            std::cout
                << "vx = " << results[0].x[3] << '\n';

            std::cout
                << "vy = " << results[0].x[4] << '\n';

            std::cout
                << "vz = " << results[0].x[5] << '\n';
        }

        std::cout
            << "\nExecution completed.\n"
            << "==========================================\n";

        return failed_updates == 0 ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::cerr
            << "CUDA EKF error: "
            << e.what() << '\n';

        return 1;
    }
}