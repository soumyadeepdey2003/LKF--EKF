
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstddef>

#include "../common/lkf_conventional.h"

// ============================================================
// Upgraded Lightweight LKF - GPU implementation
//
// Mathematical source:
//   Research manuscript, Section 3.2, Stages 1-7.
//
// Mapping:
//   One CUDA block per track.
//   Threads cooperate on independent scalar calculations.
//   Shared memory retains the intermediate values.
// ============================================================

namespace upgraded_lkf_gpu
{
    constexpr int THREADS = 128;

    // --------------------------------------------------------
    // Matrix structure classifications
    // --------------------------------------------------------

    enum MatrixType
    {
        MATRIX_IDENTITY = 1,
        MATRIX_DIAGONAL = 2,
        MATRIX_BLOCK_DIAGONAL = 3,
        MATRIX_TRIANGULAR = 4,
        MATRIX_SPD = 5,
        MATRIX_GENERAL = 6,
        MATRIX_INVALID = 0
    };

    __device__ __forceinline__
    double negative_sum(double a, double b)
    {
        return a + (-b);
    }

    // --------------------------------------------------------
    // Cholesky factorization of a symmetric 3x3 matrix
    // --------------------------------------------------------

    __device__
    bool cholesky3(const double* S, double* L)
    {
        const double l11 = sqrt(S[0]);

        if (!(l11 > 0.0))
            return false;

        const double l21 = S[3] / l11;
        const double l31 = S[6] / l11;

        const double t22 = negative_sum(S[4], l21 * l21);

        if (!(t22 > 0.0))
            return false;

        const double l22 = sqrt(t22);

        const double l32 =
            negative_sum(S[7], l31 * l21) / l22;

        const double t33 =
            negative_sum(
                negative_sum(S[8], l31 * l31),
                l32 * l32);

        if (!(t33 > 0.0))
            return false;

        const double l33 = sqrt(t33);

        L[0] = l11;
        L[1] = 0.0;
        L[2] = 0.0;

        L[3] = l21;
        L[4] = l22;
        L[5] = 0.0;

        L[6] = l31;
        L[7] = l32;
        L[8] = l33;

        return true;
    }

    // --------------------------------------------------------
    // Structure detection
    //
    // Tests are performed in the exact order specified
    // in Section 3.2.5 of the report.
    // --------------------------------------------------------

    __device__
    MatrixType detect_structure(const double* S)
    {
        const bool identity =
            S[0] == 1.0 &&
            S[4] == 1.0 &&
            S[8] == 1.0 &&
            S[1] == 0.0 &&
            S[2] == 0.0 &&
            S[3] == 0.0 &&
            S[5] == 0.0 &&
            S[6] == 0.0 &&
            S[7] == 0.0;

        if (identity)
            return MATRIX_IDENTITY;

        const bool diagonal =
            S[1] == 0.0 && S[2] == 0.0 &&
            S[3] == 0.0 && S[5] == 0.0 &&
            S[6] == 0.0 && S[7] == 0.0;

        if (diagonal)
            return MATRIX_DIAGONAL;

        // One coupled 2x2 block and one independent
        // scalar block. All possible index arrangements
        // are tested.
        for (int r = 0; r < 3; ++r)
        {
            const int p = (r + 1) % 3;
            const int q = (r + 2) % 3;

            if (S[3 * p + r] == 0.0 &&
                S[3 * r + p] == 0.0 &&
                S[3 * q + r] == 0.0 &&
                S[3 * r + q] == 0.0)
            {
                const double det =
                    S[3 * p + p] * S[3 * q + q] -
                    S[3 * p + q] * S[3 * q + p];

                if (det != 0.0 && S[3 * r + r] != 0.0)
                    return MATRIX_BLOCK_DIAGONAL;
            }
        }

        const bool upper =
            S[3] == 0.0 &&
            S[6] == 0.0 &&
            S[7] == 0.0;

        const bool lower =
            S[1] == 0.0 &&
            S[2] == 0.0 &&
            S[5] == 0.0;

        if (upper || lower)
            return MATRIX_TRIANGULAR;

        double L[9];

        if (cholesky3(S, L))
            return MATRIX_SPD;

        return MATRIX_GENERAL;
    }

    // --------------------------------------------------------
    // General pivoted Gauss-Jordan solver
    //
    // Solves S * K = B.
    // B is stored as 3x6.
    // K is stored as 6x3.
    //
    // The original predicted covariance blocks are not
    // overwritten.
    // --------------------------------------------------------

    __device__
    bool solve_general(
        const double* inputS,
        const double* B,
        double* K)
    {
        double S[9];

        for (int i = 0; i < 9; ++i)
            S[i] = inputS[i];

        // Transpose the 3x6 right-hand side into
        // the report's 6x3 gain workspace.
        for (int j = 0; j < 6; ++j)
        {
            for (int m = 0; m < 3; ++m)
                K[3 * j + m] = B[6 * m + j];
        }

        for (int pivot = 0; pivot < 3; ++pivot)
        {
            int pivotRow = pivot;
            double largest = fabs(S[3 * pivot + pivot]);

            for (int r = pivot + 1; r < 3; ++r)
            {
                const double candidate =
                    fabs(S[3 * r + pivot]);

                if (candidate > largest)
                {
                    largest = candidate;
                    pivotRow = r;
                }
            }

            if (largest == 0.0 ||
                !isfinite(largest))
                return false;

            if (pivotRow != pivot)
            {
                for (int m = 0; m < 3; ++m)
                {
                    const double temp =
                        S[3 * pivot + m];

                    S[3 * pivot + m] =
                        S[3 * pivotRow + m];

                    S[3 * pivotRow + m] = temp;
                }

                for (int j = 0; j < 6; ++j)
                {
                    const double temp =
                        K[3 * j + pivot];

                    K[3 * j + pivot] =
                        K[3 * j + pivotRow];

                    K[3 * j + pivotRow] = temp;
                }
            }

            const double divisor =
                S[3 * pivot + pivot];

            if (divisor == 0.0 ||
                !isfinite(divisor))
                return false;

            const double reciprocal = 1.0 / divisor;

            for (int m = 0; m < 3; ++m)
                S[3 * pivot + m] *= reciprocal;

            for (int j = 0; j < 6; ++j)
                K[3 * j + pivot] *= reciprocal;

            for (int r = 0; r < 3; ++r)
            {
                if (r == pivot)
                    continue;

                const double factor =
                    S[3 * r + pivot];

                for (int m = 0; m < 3; ++m)
                {
                    S[3 * r + m] =
                        negative_sum(
                            S[3 * r + m],
                            factor * S[3 * pivot + m]);
                }

                for (int j = 0; j < 6; ++j)
                {
                    K[3 * j + r] =
                        negative_sum(
                            K[3 * j + r],
                            factor * K[3 * j + pivot]);
                }

                S[3 * r + pivot] = 0.0;
            }
        }

        return true;
    }

    // --------------------------------------------------------
    // Gain solver
    //
    // All six right-hand-side columns are solved.
    // The ordered structure detector is used.
    // --------------------------------------------------------

    __device__
    bool solve_gain(
        const double* S,
        const double* B,
        double* K)
    {
        const MatrixType type = detect_structure(S);

        if (type == MATRIX_IDENTITY)
        {
            for (int j = 0; j < 6; ++j)
            {
                for (int m = 0; m < 3; ++m)
                    K[3 * j + m] = B[6 * m + j];
            }

            return true;
        }

        if (type == MATRIX_DIAGONAL)
        {
            const double rho1 = 1.0 / S[0];
            const double rho2 = 1.0 / S[4];
            const double rho3 = 1.0 / S[8];

            for (int j = 0; j < 6; ++j)
            {
                K[3 * j + 0] = B[j] * rho1;
                K[3 * j + 1] = B[6 + j] * rho2;
                K[3 * j + 2] = B[12 + j] * rho3;
            }

            return true;
        }

        if (type == MATRIX_BLOCK_DIAGONAL)
        {
            for (int r = 0; r < 3; ++r)
            {
                const int p = (r + 1) % 3;
                const int q = (r + 2) % 3;

                if (S[3 * p + r] == 0.0 &&
                    S[3 * r + p] == 0.0 &&
                    S[3 * q + r] == 0.0 &&
                    S[3 * r + q] == 0.0)
                {
                    const double spp = S[3 * p + p];
                    const double spq = S[3 * p + q];
                    const double sqp = S[3 * q + p];
                    const double sqq = S[3 * q + q];
                    const double srr = S[3 * r + r];

                    const double det =
                        spp * sqq - spq * sqp;

                    if (det == 0.0 || srr == 0.0)
                        return false;

                    const double invDet = 1.0 / det;
                    const double invSrr = 1.0 / srr;

                    for (int j = 0; j < 6; ++j)
                    {
                        const double bp = B[6 * p + j];
                        const double bq = B[6 * q + j];
                        const double br = B[6 * r + j];

                        K[3 * j + p] =
                            (sqq * bp - spq * bq) * invDet;

                        K[3 * j + q] =
                            (spp * bq - sqp * bp) * invDet;

                        K[3 * j + r] = br * invSrr;
                    }

                    return true;
                }
            }

            return false;
        }

        if (type == MATRIX_TRIANGULAR)
        {
            const bool lower =
                S[1] == 0.0 &&
                S[2] == 0.0 &&
                S[5] == 0.0;

            for (int j = 0; j < 6; ++j)
            {
                if (lower)
                {
                    const double k1 = B[j] / S[0];

                    const double k2 =
                        negative_sum(
                            B[6 + j],
                            S[3] * k1) / S[4];

                    const double k3 =
                        (B[12 + j] -
                         S[6] * k1 -
                         S[7] * k2) / S[8];

                    K[3 * j + 0] = k1;
                    K[3 * j + 1] = k2;
                    K[3 * j + 2] = k3;
                }
                else
                {
                    const double k3 = B[12 + j] / S[8];

                    const double k2 =
                        negative_sum(
                            B[6 + j],
                            S[5] * k3) / S[4];

                    const double k1 =
                        (B[j] -
                         S[1] * k2 -
                         S[2] * k3) / S[0];

                    K[3 * j + 0] = k1;
                    K[3 * j + 1] = k2;
                    K[3 * j + 2] = k3;
                }
            }

            return true;
        }

        if (type == MATRIX_SPD)
        {
            double L[9];

            if (!cholesky3(S, L))
                return false;

            for (int j = 0; j < 6; ++j)
            {
                const double w1 = B[j] / L[0];

                const double w2 =
                    negative_sum(
                        B[6 + j],
                        L[3] * w1) / L[4];

                const double w3 =
                    (B[12 + j] -
                     L[6] * w1 -
                     L[7] * w2) / L[8];

                const double k3 = w3 / L[8];

                const double k2 =
                    negative_sum(
                        w2,
                        L[7] * k3) / L[4];

                const double k1 =
                    (w1 -
                     L[3] * k2 -
                     L[6] * k3) / L[0];

                K[3 * j + 0] = k1;
                K[3 * j + 1] = k2;
                K[3 * j + 2] = k3;
            }

            return true;
        }

        if (type == MATRIX_GENERAL)
            return solve_general(S, B, K);

        return false;
    }

    // --------------------------------------------------------
    // One block per track
    //
    // Shared-memory scalar workspaces:
    //   x[0..5]       state
    //   A,C,D         covariance blocks
    //   S             innovation covariance
    //   B             3x6 right-hand side
    //   K             6x3 gain
    // --------------------------------------------------------

    __global__
    void upgraded_lkf_kernel(
        Track* tracks,
        const Meas* measurements,
        const KFParams params,
        int numberOfTracks,
        int* trackStatus)
    {
        const int trackId = blockIdx.x;

        if (trackId >= numberOfTracks)
            return;

        __shared__ double x[6];

        __shared__ double A[9];
        __shared__ double C[9];
        __shared__ double D[9];

        __shared__ double Ap[9];
        __shared__ double Cp[9];
        __shared__ double Dp[9];

        __shared__ double S[9];
        __shared__ double B[18];
        __shared__ double K[18];

        __shared__ double innovation[3];

        __shared__ int valid;
        __shared__ int solverOK;

        const int tid = threadIdx.x;

        const Track input = tracks[trackId];
        const Meas measurement = measurements[trackId];

        if (tid == 0)
        {
            valid = measurement.valid ? 1 : 0;
            solverOK = 1;
        }

        // Load state and covariance.
        for (int i = tid; i < 6; i += blockDim.x)
            x[i] = input.x[i];

        for (int i = tid; i < 9; i += blockDim.x)
        {
            A[i] = input.P[i];
            C[i] = input.P[9 + i];
            D[i] = input.P[27 + i];
        }

        __syncthreads();

        // ====================================================
        // STAGE 1: State prediction
        // ====================================================

        if (tid < 3)
        {
            x[tid] =
                x[tid] + params.dt * x[tid + 3];
        }

        __syncthreads();

        // ====================================================
        // STAGE 2: Covariance prediction
        // ====================================================

        const double dt = params.dt;
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;

        const double qpp =
            params.sa2 * dt4 / 4.0;

        const double qpv =
            params.sa2 * dt3 / 2.0;

        const double qvv =
            params.sa2 * dt2;

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            const int index = 3 * a + b;

            // A block: use the six independent
            // symmetric elements.
            if (a == b)
            {
                Ap[index] =
                    A[index] +
                    2.0 * dt * C[index] +
                    dt2 * D[index] + qpp;
            }
            else if (a < b)
            {
                Ap[index] =
                    A[index] +
                    dt * C[index] +
                    dt * C[3 * b + a] +
                    dt2 * D[index];
            }
            else
            {
                Ap[index] = Ap[3 * b + a];
            }

            // C block: general, not symmetric.
            Cp[index] =
                C[index] + dt * D[index];

            if (a == b)
                Cp[index] += qpv;

            // D block: symmetric.
            if (a == b)
                Dp[index] = D[index] + qvv;
            else if (a < b)
                Dp[index] = D[index];
            else
                Dp[index] = Dp[3 * b + a];
        }

        __syncthreads();

        // ====================================================
        // STAGE 3: Innovation
        // ====================================================

        if (tid < 3)
        {
            innovation[tid] =
                measurement.z[tid] + (-x[tid]);
        }

        __syncthreads();

        // An invalid measurement retains predicted state
        // and predicted covariance. All threads take the
        // same branch because valid is block-shared.
        if (!valid)
        {
            for (int i = tid; i < 6; i += blockDim.x)
                tracks[trackId].x[i] = x[i];

            for (int i = tid; i < 9; i += blockDim.x)
            {
                tracks[trackId].P[i] = Ap[i];
                tracks[trackId].P[9 + i] = Cp[i];
                tracks[trackId].P[18 + i] = Cp[3 * (i % 3) + (i / 3)];
                tracks[trackId].P[27 + i] = Dp[i];
            }

            if (tid == 0)
                trackStatus[trackId] = 1;

            return;
        }

        // ====================================================
        // STAGE 4: Innovation covariance
        // ====================================================

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            if (a <= b)
            {
                S[tid] =
                    Ap[tid] + params.R[tid];
            }
        }

        __syncthreads();

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            if (a > b)
                S[tid] = S[3 * b + a];
        }

        __syncthreads();

        // ====================================================
        // STAGE 5: Build B = [A- C-]
        //
        // B is 3x6. Its six columns correspond to
        // the six rows of the gain matrix.
        // ====================================================

        if (tid < 18)
        {
            const int row = tid / 6;
            const int col = tid % 6;

            if (col < 3)
                B[tid] = Ap[3 * row + col];
            else
                B[tid] = Cp[3 * row + (col - 3)];
        }

        __syncthreads();

        // Solver has sequential pivot/structure decisions.
        // One thread performs the small 3x3 solver while
        // other threads remain available for scalar stages.
        if (tid == 0)
        {
            solverOK = solve_gain(S, B, K) ? 1 : 0;
        }

        __syncthreads();

        if (!solverOK)
        {
            for (int i = tid; i < 6; i += blockDim.x)
                tracks[trackId].x[i] = x[i];

            for (int i = tid; i < 9; i += blockDim.x)
            {
                tracks[trackId].P[i] = Ap[i];
                tracks[trackId].P[9 + i] = Cp[i];
                tracks[trackId].P[18 + i] =
                    Cp[3 * (i % 3) + (i / 3)];
                tracks[trackId].P[27 + i] = Dp[i];
            }

            if (tid == 0)
                trackStatus[trackId] = -1;

            return;
        }

        // ====================================================
        // STAGE 6: State correction
        // ====================================================

        if (tid < 6)
        {
            const int row = tid;

            x[row] =
                x[row] +
                K[3 * row + 0] * innovation[0] +
                K[3 * row + 1] * innovation[1] +
                K[3 * row + 2] * innovation[2];
        }

        __syncthreads();

        // ====================================================
        // STAGE 7: Scalar Joseph covariance correction
        //
        // Retain the report's intermediate quantities:
        // lambda, eta, e, n, phi, O, J.
        // ====================================================

        __shared__ double M[9];

        __shared__ double lambda[9];
        __shared__ double eta[9];
        __shared__ double e[9];
        __shared__ double n[9];
        __shared__ double phi[9];
        __shared__ double O[9];
        __shared__ double J[9];

        __shared__ double Anew[9];
        __shared__ double Cnew[9];
        __shared__ double Dnew[9];

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            M[tid] = (a == b ? 1.0 : 0.0) +
                     (-K[3 * a + b]);
        }

        __syncthreads();

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double lambdaValue = 0.0;
            double etaValue = 0.0;
            double eValue = Cp[tid];
            double nValue = 0.0;
            double phiValue = 0.0;
            double OValue = 0.0;
            double JValue = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                lambdaValue +=
                    M[3 * a + m] * Ap[3 * m + b];

                etaValue +=
                    K[3 * a + m] * params.R[3 * m + b];

                eValue =
                    negative_sum(
                        eValue,
                        Ap[3 * a + m] *
                        K[3 * (b + 3) + m]);

                nValue +=
                    K[3 * (a + 3) + m] *
                    Ap[3 * m + b];

                phiValue +=
                    K[3 * (a + 3) + m] *
                    params.R[3 * m + b];

                OValue +=
                    Cp[3 * m + a] *
                    K[3 * (b + 3) + m];

                JValue +=
                    K[3 * (a + 3) + m] *
                    Cp[3 * b + m];
            }

            lambda[tid] = lambdaValue;
            eta[tid] = etaValue;
            e[tid] = eValue;
            n[tid] = nValue;
            phi[tid] = phiValue;
            O[tid] = OValue;
            J[tid] = JValue;
        }

        __syncthreads();

        // Position-position A+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    lambda[3 * a + m] *
                    M[3 * b + m];

                value +=
                    eta[3 * a + m] *
                    K[3 * b + m];
            }

            Anew[tid] = value;
        }

        // Position-velocity C+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    M[3 * a + m] *
                    e[3 * m + b];

                value +=
                    eta[3 * a + m] *
                    K[3 * (b + 3) + m];
            }

            Cnew[tid] = value;
        }

        // Velocity-velocity D+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = Dp[tid];

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    n[3 * a + m] *
                    K[3 * (b + 3) + m];

                value +=
                    phi[3 * a + m] *
                    K[3 * (b + 3) + m];
            }

            value =
                negative_sum(value, O[tid]);

            value =
                negative_sum(value, J[tid]);

            Dnew[tid] = value;
        }

        __syncthreads();

        // Store symmetric A+ and D+.
        // Store general C+ without imposing symmetry.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            const int symmetricIndex =
                (a <= b) ? tid : (3 * b + a);

            tracks[trackId].P[tid] =
                Anew[symmetricIndex];

            tracks[trackId].P[9 + tid] =
                Cnew[tid];

            tracks[trackId].P[18 + tid] =
                Cnew[3 * b + a];

            tracks[trackId].P[27 + tid] =
                Dnew[symmetricIndex];
        }

        if (tid < 6)
            tracks[trackId].x[tid] = x[tid];

        if (tid == 0)
            trackStatus[trackId] = 0;
    }

} // namespace upgraded_lkf_gpu


// ============================================================
// HOST INTERFACE
//
// Input and output arrays use the Track, Meas and KFParams
// definitions in common/lkf_conventional.h.
//
// Return:
//   true  = CUDA execution completed successfully
//   false = invalid arguments or CUDA failure
//
// trackStatus:
//    0 = corrected track
//    1 = prediction only (invalid measurement)
//   -1 = gain solver failed; prediction retained
// ============================================================

bool lkf_upgraded_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int numberOfTracks,
    const KFParams* params,
    int* trackStatus)
{
    if (tracks == nullptr ||
        measurements == nullptr ||
        params == nullptr ||
        trackStatus == nullptr ||
        numberOfTracks <= 0)
    {
        return false;
    }

    Track* d_tracks = nullptr;
    Meas* d_measurements = nullptr;
    int* d_status = nullptr;

    bool success = false;

    cudaError_t error = cudaSuccess;

    const size_t trackBytes =
        sizeof(Track) * static_cast<size_t>(numberOfTracks);

    const size_t measurementBytes =
        sizeof(Meas) * static_cast<size_t>(numberOfTracks);

    const size_t statusBytes =
        sizeof(int) * static_cast<size_t>(numberOfTracks);

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_tracks),
        trackBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_measurements),
        measurementBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_status),
        statusBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        d_tracks,
        tracks,
        trackBytes,
        cudaMemcpyHostToDevice);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        d_measurements,
        measurements,
        measurementBytes,
        cudaMemcpyHostToDevice);

    if (error != cudaSuccess)
        goto cleanup;

    {
        const dim3 grid(numberOfTracks);
        const dim3 block(upgraded_lkf_gpu::THREADS);

        upgraded_lkf_gpu::upgraded_lkf_kernel
            <<<grid, block>>>(
                d_tracks,
                d_measurements,
                *params,
                numberOfTracks,
                d_status);
    }

    error = cudaGetLastError();

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        tracks,
        d_tracks,
        trackBytes,
        cudaMemcpyDeviceToHost);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        trackStatus,
        d_status,
        statusBytes,
        cudaMemcpyDeviceToHost);

    if (error != cudaSuccess)
        goto cleanup;

    success = true;

cleanup:

    if (d_status != nullptr)
        cudaFree(d_status);

    if (d_measurements != nullptr)
        cudaFree(d_measurements);

    if (d_tracks != nullptr)
        cudaFree(d_tracks);

    return success;
}

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstddef>

#include "../common/lkf_conventional.h"

// ============================================================
// Upgraded Lightweight LKF - GPU implementation
//
// Mathematical source:
//   Research manuscript, Section 3.2, Stages 1-7.
//
// Mapping:
//   One CUDA block per track.
//   Threads cooperate on independent scalar calculations.
//   Shared memory retains the intermediate values.
// ============================================================

namespace upgraded_lkf_gpu
{
    constexpr int THREADS = 128;

    // --------------------------------------------------------
    // Matrix structure classifications
    // --------------------------------------------------------

    enum MatrixType
    {
        MATRIX_IDENTITY = 1,
        MATRIX_DIAGONAL = 2,
        MATRIX_BLOCK_DIAGONAL = 3,
        MATRIX_TRIANGULAR = 4,
        MATRIX_SPD = 5,
        MATRIX_GENERAL = 6,
        MATRIX_INVALID = 0
    };

    __device__ __forceinline__
    double negative_sum(double a, double b)
    {
        return a + (-b);
    }

    // --------------------------------------------------------
    // Cholesky factorization of a symmetric 3x3 matrix
    // --------------------------------------------------------

    __device__
    bool cholesky3(const double* S, double* L)
    {
        const double l11 = sqrt(S[0]);

        if (!(l11 > 0.0))
            return false;

        const double l21 = S[3] / l11;
        const double l31 = S[6] / l11;

        const double t22 = negative_sum(S[4], l21 * l21);

        if (!(t22 > 0.0))
            return false;

        const double l22 = sqrt(t22);

        const double l32 =
            negative_sum(S[7], l31 * l21) / l22;

        const double t33 =
            negative_sum(
                negative_sum(S[8], l31 * l31),
                l32 * l32);

        if (!(t33 > 0.0))
            return false;

        const double l33 = sqrt(t33);

        L[0] = l11;
        L[1] = 0.0;
        L[2] = 0.0;

        L[3] = l21;
        L[4] = l22;
        L[5] = 0.0;

        L[6] = l31;
        L[7] = l32;
        L[8] = l33;

        return true;
    }

    // --------------------------------------------------------
    // Structure detection
    //
    // Tests are performed in the exact order specified
    // in Section 3.2.5 of the report.
    // --------------------------------------------------------

    __device__
    MatrixType detect_structure(const double* S)
    {
        const bool identity =
            S[0] == 1.0 &&
            S[4] == 1.0 &&
            S[8] == 1.0 &&
            S[1] == 0.0 &&
            S[2] == 0.0 &&
            S[3] == 0.0 &&
            S[5] == 0.0 &&
            S[6] == 0.0 &&
            S[7] == 0.0;

        if (identity)
            return MATRIX_IDENTITY;

        const bool diagonal =
            S[1] == 0.0 && S[2] == 0.0 &&
            S[3] == 0.0 && S[5] == 0.0 &&
            S[6] == 0.0 && S[7] == 0.0;

        if (diagonal)
            return MATRIX_DIAGONAL;

        // One coupled 2x2 block and one independent
        // scalar block. All possible index arrangements
        // are tested.
        for (int r = 0; r < 3; ++r)
        {
            const int p = (r + 1) % 3;
            const int q = (r + 2) % 3;

            if (S[3 * p + r] == 0.0 &&
                S[3 * r + p] == 0.0 &&
                S[3 * q + r] == 0.0 &&
                S[3 * r + q] == 0.0)
            {
                const double det =
                    S[3 * p + p] * S[3 * q + q] -
                    S[3 * p + q] * S[3 * q + p];

                if (det != 0.0 && S[3 * r + r] != 0.0)
                    return MATRIX_BLOCK_DIAGONAL;
            }
        }

        const bool upper =
            S[3] == 0.0 &&
            S[6] == 0.0 &&
            S[7] == 0.0;

        const bool lower =
            S[1] == 0.0 &&
            S[2] == 0.0 &&
            S[5] == 0.0;

        if (upper || lower)
            return MATRIX_TRIANGULAR;

        double L[9];

        if (cholesky3(S, L))
            return MATRIX_SPD;

        return MATRIX_GENERAL;
    }

    // --------------------------------------------------------
    // General pivoted Gauss-Jordan solver
    //
    // Solves S * K = B.
    // B is stored as 3x6.
    // K is stored as 6x3.
    //
    // The original predicted covariance blocks are not
    // overwritten.
    // --------------------------------------------------------

    __device__
    bool solve_general(
        const double* inputS,
        const double* B,
        double* K)
    {
        double S[9];

        for (int i = 0; i < 9; ++i)
            S[i] = inputS[i];

        // Transpose the 3x6 right-hand side into
        // the report's 6x3 gain workspace.
        for (int j = 0; j < 6; ++j)
        {
            for (int m = 0; m < 3; ++m)
                K[3 * j + m] = B[6 * m + j];
        }

        for (int pivot = 0; pivot < 3; ++pivot)
        {
            int pivotRow = pivot;
            double largest = fabs(S[3 * pivot + pivot]);

            for (int r = pivot + 1; r < 3; ++r)
            {
                const double candidate =
                    fabs(S[3 * r + pivot]);

                if (candidate > largest)
                {
                    largest = candidate;
                    pivotRow = r;
                }
            }

            if (largest == 0.0 ||
                !isfinite(largest))
                return false;

            if (pivotRow != pivot)
            {
                for (int m = 0; m < 3; ++m)
                {
                    const double temp =
                        S[3 * pivot + m];

                    S[3 * pivot + m] =
                        S[3 * pivotRow + m];

                    S[3 * pivotRow + m] = temp;
                }

                for (int j = 0; j < 6; ++j)
                {
                    const double temp =
                        K[3 * j + pivot];

                    K[3 * j + pivot] =
                        K[3 * j + pivotRow];

                    K[3 * j + pivotRow] = temp;
                }
            }

            const double divisor =
                S[3 * pivot + pivot];

            if (divisor == 0.0 ||
                !isfinite(divisor))
                return false;

            const double reciprocal = 1.0 / divisor;

            for (int m = 0; m < 3; ++m)
                S[3 * pivot + m] *= reciprocal;

            for (int j = 0; j < 6; ++j)
                K[3 * j + pivot] *= reciprocal;

            for (int r = 0; r < 3; ++r)
            {
                if (r == pivot)
                    continue;

                const double factor =
                    S[3 * r + pivot];

                for (int m = 0; m < 3; ++m)
                {
                    S[3 * r + m] =
                        negative_sum(
                            S[3 * r + m],
                            factor * S[3 * pivot + m]);
                }

                for (int j = 0; j < 6; ++j)
                {
                    K[3 * j + r] =
                        negative_sum(
                            K[3 * j + r],
                            factor * K[3 * j + pivot]);
                }

                S[3 * r + pivot] = 0.0;
            }
        }

        return true;
    }

    // --------------------------------------------------------
    // Gain solver
    //
    // All six right-hand-side columns are solved.
    // The ordered structure detector is used.
    // --------------------------------------------------------

    __device__
    bool solve_gain(
        const double* S,
        const double* B,
        double* K)
    {
        const MatrixType type = detect_structure(S);

        if (type == MATRIX_IDENTITY)
        {
            for (int j = 0; j < 6; ++j)
            {
                for (int m = 0; m < 3; ++m)
                    K[3 * j + m] = B[6 * m + j];
            }

            return true;
        }

        if (type == MATRIX_DIAGONAL)
        {
            const double rho1 = 1.0 / S[0];
            const double rho2 = 1.0 / S[4];
            const double rho3 = 1.0 / S[8];

            for (int j = 0; j < 6; ++j)
            {
                K[3 * j + 0] = B[j] * rho1;
                K[3 * j + 1] = B[6 + j] * rho2;
                K[3 * j + 2] = B[12 + j] * rho3;
            }

            return true;
        }

        if (type == MATRIX_BLOCK_DIAGONAL)
        {
            for (int r = 0; r < 3; ++r)
            {
                const int p = (r + 1) % 3;
                const int q = (r + 2) % 3;

                if (S[3 * p + r] == 0.0 &&
                    S[3 * r + p] == 0.0 &&
                    S[3 * q + r] == 0.0 &&
                    S[3 * r + q] == 0.0)
                {
                    const double spp = S[3 * p + p];
                    const double spq = S[3 * p + q];
                    const double sqp = S[3 * q + p];
                    const double sqq = S[3 * q + q];
                    const double srr = S[3 * r + r];

                    const double det =
                        spp * sqq - spq * sqp;

                    if (det == 0.0 || srr == 0.0)
                        return false;

                    const double invDet = 1.0 / det;
                    const double invSrr = 1.0 / srr;

                    for (int j = 0; j < 6; ++j)
                    {
                        const double bp = B[6 * p + j];
                        const double bq = B[6 * q + j];
                        const double br = B[6 * r + j];

                        K[3 * j + p] =
                            (sqq * bp - spq * bq) * invDet;

                        K[3 * j + q] =
                            (spp * bq - sqp * bp) * invDet;

                        K[3 * j + r] = br * invSrr;
                    }

                    return true;
                }
            }

            return false;
        }

        if (type == MATRIX_TRIANGULAR)
        {
            const bool lower =
                S[1] == 0.0 &&
                S[2] == 0.0 &&
                S[5] == 0.0;

            for (int j = 0; j < 6; ++j)
            {
                if (lower)
                {
                    const double k1 = B[j] / S[0];

                    const double k2 =
                        negative_sum(
                            B[6 + j],
                            S[3] * k1) / S[4];

                    const double k3 =
                        (B[12 + j] -
                         S[6] * k1 -
                         S[7] * k2) / S[8];

                    K[3 * j + 0] = k1;
                    K[3 * j + 1] = k2;
                    K[3 * j + 2] = k3;
                }
                else
                {
                    const double k3 = B[12 + j] / S[8];

                    const double k2 =
                        negative_sum(
                            B[6 + j],
                            S[5] * k3) / S[4];

                    const double k1 =
                        (B[j] -
                         S[1] * k2 -
                         S[2] * k3) / S[0];

                    K[3 * j + 0] = k1;
                    K[3 * j + 1] = k2;
                    K[3 * j + 2] = k3;
                }
            }

            return true;
        }

        if (type == MATRIX_SPD)
        {
            double L[9];

            if (!cholesky3(S, L))
                return false;

            for (int j = 0; j < 6; ++j)
            {
                const double w1 = B[j] / L[0];

                const double w2 =
                    negative_sum(
                        B[6 + j],
                        L[3] * w1) / L[4];

                const double w3 =
                    (B[12 + j] -
                     L[6] * w1 -
                     L[7] * w2) / L[8];

                const double k3 = w3 / L[8];

                const double k2 =
                    negative_sum(
                        w2,
                        L[7] * k3) / L[4];

                const double k1 =
                    (w1 -
                     L[3] * k2 -
                     L[6] * k3) / L[0];

                K[3 * j + 0] = k1;
                K[3 * j + 1] = k2;
                K[3 * j + 2] = k3;
            }

            return true;
        }

        if (type == MATRIX_GENERAL)
            return solve_general(S, B, K);

        return false;
    }

    // --------------------------------------------------------
    // One block per track
    //
    // Shared-memory scalar workspaces:
    //   x[0..5]       state
    //   A,C,D         covariance blocks
    //   S             innovation covariance
    //   B             3x6 right-hand side
    //   K             6x3 gain
    // --------------------------------------------------------

    __global__
    void upgraded_lkf_kernel(
        Track* tracks,
        const Meas* measurements,
        const KFParams params,
        int numberOfTracks,
        int* trackStatus)
    {
        const int trackId = blockIdx.x;

        if (trackId >= numberOfTracks)
            return;

        __shared__ double x[6];

        __shared__ double A[9];
        __shared__ double C[9];
        __shared__ double D[9];

        __shared__ double Ap[9];
        __shared__ double Cp[9];
        __shared__ double Dp[9];

        __shared__ double S[9];
        __shared__ double B[18];
        __shared__ double K[18];

        __shared__ double innovation[3];

        __shared__ int valid;
        __shared__ int solverOK;

        const int tid = threadIdx.x;

        const Track input = tracks[trackId];
        const Meas measurement = measurements[trackId];

        if (tid == 0)
        {
            valid = measurement.valid ? 1 : 0;
            solverOK = 1;
        }

        // Load state and covariance.
        for (int i = tid; i < 6; i += blockDim.x)
            x[i] = input.x[i];

        for (int i = tid; i < 9; i += blockDim.x)
        {
            A[i] = input.P[i];
            C[i] = input.P[9 + i];
            D[i] = input.P[27 + i];
        }

        __syncthreads();

        // ====================================================
        // STAGE 1: State prediction
        // ====================================================

        if (tid < 3)
        {
            x[tid] =
                x[tid] + params.dt * x[tid + 3];
        }

        __syncthreads();

        // ====================================================
        // STAGE 2: Covariance prediction
        // ====================================================

        const double dt = params.dt;
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;

        const double qpp =
            params.sa2 * dt4 / 4.0;

        const double qpv =
            params.sa2 * dt3 / 2.0;

        const double qvv =
            params.sa2 * dt2;

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            const int index = 3 * a + b;

            // A block: use the six independent
            // symmetric elements.
            if (a == b)
            {
                Ap[index] =
                    A[index] +
                    2.0 * dt * C[index] +
                    dt2 * D[index] + qpp;
            }
            else if (a < b)
            {
                Ap[index] =
                    A[index] +
                    dt * C[index] +
                    dt * C[3 * b + a] +
                    dt2 * D[index];
            }
            else
            {
                Ap[index] = Ap[3 * b + a];
            }

            // C block: general, not symmetric.
            Cp[index] =
                C[index] + dt * D[index];

            if (a == b)
                Cp[index] += qpv;

            // D block: symmetric.
            if (a == b)
                Dp[index] = D[index] + qvv;
            else if (a < b)
                Dp[index] = D[index];
            else
                Dp[index] = Dp[3 * b + a];
        }

        __syncthreads();

        // ====================================================
        // STAGE 3: Innovation
        // ====================================================

        if (tid < 3)
        {
            innovation[tid] =
                measurement.z[tid] + (-x[tid]);
        }

        __syncthreads();

        // An invalid measurement retains predicted state
        // and predicted covariance. All threads take the
        // same branch because valid is block-shared.
        if (!valid)
        {
            for (int i = tid; i < 6; i += blockDim.x)
                tracks[trackId].x[i] = x[i];

            for (int i = tid; i < 9; i += blockDim.x)
            {
                tracks[trackId].P[i] = Ap[i];
                tracks[trackId].P[9 + i] = Cp[i];
                tracks[trackId].P[18 + i] = Cp[3 * (i % 3) + (i / 3)];
                tracks[trackId].P[27 + i] = Dp[i];
            }

            if (tid == 0)
                trackStatus[trackId] = 1;

            return;
        }

        // ====================================================
        // STAGE 4: Innovation covariance
        // ====================================================

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            if (a <= b)
            {
                S[tid] =
                    Ap[tid] + params.R[tid];
            }
        }

        __syncthreads();

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            if (a > b)
                S[tid] = S[3 * b + a];
        }

        __syncthreads();

        // ====================================================
        // STAGE 5: Build B = [A- C-]
        //
        // B is 3x6. Its six columns correspond to
        // the six rows of the gain matrix.
        // ====================================================

        if (tid < 18)
        {
            const int row = tid / 6;
            const int col = tid % 6;

            if (col < 3)
                B[tid] = Ap[3 * row + col];
            else
                B[tid] = Cp[3 * row + (col - 3)];
        }

        __syncthreads();

        // Solver has sequential pivot/structure decisions.
        // One thread performs the small 3x3 solver while
        // other threads remain available for scalar stages.
        if (tid == 0)
        {
            solverOK = solve_gain(S, B, K) ? 1 : 0;
        }

        __syncthreads();

        if (!solverOK)
        {
            for (int i = tid; i < 6; i += blockDim.x)
                tracks[trackId].x[i] = x[i];

            for (int i = tid; i < 9; i += blockDim.x)
            {
                tracks[trackId].P[i] = Ap[i];
                tracks[trackId].P[9 + i] = Cp[i];
                tracks[trackId].P[18 + i] =
                    Cp[3 * (i % 3) + (i / 3)];
                tracks[trackId].P[27 + i] = Dp[i];
            }

            if (tid == 0)
                trackStatus[trackId] = -1;

            return;
        }

        // ====================================================
        // STAGE 6: State correction
        // ====================================================

        if (tid < 6)
        {
            const int row = tid;

            x[row] =
                x[row] +
                K[3 * row + 0] * innovation[0] +
                K[3 * row + 1] * innovation[1] +
                K[3 * row + 2] * innovation[2];
        }

        __syncthreads();

        // ====================================================
        // STAGE 7: Scalar Joseph covariance correction
        //
        // Retain the report's intermediate quantities:
        // lambda, eta, e, n, phi, O, J.
        // ====================================================

        __shared__ double M[9];

        __shared__ double lambda[9];
        __shared__ double eta[9];
        __shared__ double e[9];
        __shared__ double n[9];
        __shared__ double phi[9];
        __shared__ double O[9];
        __shared__ double J[9];

        __shared__ double Anew[9];
        __shared__ double Cnew[9];
        __shared__ double Dnew[9];

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            M[tid] = (a == b ? 1.0 : 0.0) +
                     (-K[3 * a + b]);
        }

        __syncthreads();

        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double lambdaValue = 0.0;
            double etaValue = 0.0;
            double eValue = Cp[tid];
            double nValue = 0.0;
            double phiValue = 0.0;
            double OValue = 0.0;
            double JValue = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                lambdaValue +=
                    M[3 * a + m] * Ap[3 * m + b];

                etaValue +=
                    K[3 * a + m] * params.R[3 * m + b];

                eValue =
                    negative_sum(
                        eValue,
                        Ap[3 * a + m] *
                        K[3 * (b + 3) + m]);

                nValue +=
                    K[3 * (a + 3) + m] *
                    Ap[3 * m + b];

                phiValue +=
                    K[3 * (a + 3) + m] *
                    params.R[3 * m + b];

                OValue +=
                    Cp[3 * m + a] *
                    K[3 * (b + 3) + m];

                JValue +=
                    K[3 * (a + 3) + m] *
                    Cp[3 * b + m];
            }

            lambda[tid] = lambdaValue;
            eta[tid] = etaValue;
            e[tid] = eValue;
            n[tid] = nValue;
            phi[tid] = phiValue;
            O[tid] = OValue;
            J[tid] = JValue;
        }

        __syncthreads();

        // Position-position A+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    lambda[3 * a + m] *
                    M[3 * b + m];

                value +=
                    eta[3 * a + m] *
                    K[3 * b + m];
            }

            Anew[tid] = value;
        }

        // Position-velocity C+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = 0.0;

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    M[3 * a + m] *
                    e[3 * m + b];

                value +=
                    eta[3 * a + m] *
                    K[3 * (b + 3) + m];
            }

            Cnew[tid] = value;
        }

        // Velocity-velocity D+.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            double value = Dp[tid];

            for (int m = 0; m < 3; ++m)
            {
                value +=
                    n[3 * a + m] *
                    K[3 * (b + 3) + m];

                value +=
                    phi[3 * a + m] *
                    K[3 * (b + 3) + m];
            }

            value =
                negative_sum(value, O[tid]);

            value =
                negative_sum(value, J[tid]);

            Dnew[tid] = value;
        }

        __syncthreads();

        // Store symmetric A+ and D+.
        // Store general C+ without imposing symmetry.
        if (tid < 9)
        {
            const int a = tid / 3;
            const int b = tid % 3;

            const int symmetricIndex =
                (a <= b) ? tid : (3 * b + a);

            tracks[trackId].P[tid] =
                Anew[symmetricIndex];

            tracks[trackId].P[9 + tid] =
                Cnew[tid];

            tracks[trackId].P[18 + tid] =
                Cnew[3 * b + a];

            tracks[trackId].P[27 + tid] =
                Dnew[symmetricIndex];
        }

        if (tid < 6)
            tracks[trackId].x[tid] = x[tid];

        if (tid == 0)
            trackStatus[trackId] = 0;
    }

} // namespace upgraded_lkf_gpu


// ============================================================
// HOST INTERFACE
//
// Input and output arrays use the Track, Meas and KFParams
// definitions in common/lkf_conventional.h.
//
// Return:
//   true  = CUDA execution completed successfully
//   false = invalid arguments or CUDA failure
//
// trackStatus:
//    0 = corrected track
//    1 = prediction only (invalid measurement)
//   -1 = gain solver failed; prediction retained
// ============================================================

bool lkf_upgraded_gpu_step(
    Track* tracks,
    const Meas* measurements,
    int numberOfTracks,
    const KFParams* params,
    int* trackStatus)
{
    if (tracks == nullptr ||
        measurements == nullptr ||
        params == nullptr ||
        trackStatus == nullptr ||
        numberOfTracks <= 0)
    {
        return false;
    }

    Track* d_tracks = nullptr;
    Meas* d_measurements = nullptr;
    int* d_status = nullptr;

    bool success = false;

    cudaError_t error = cudaSuccess;

    const size_t trackBytes =
        sizeof(Track) * static_cast<size_t>(numberOfTracks);

    const size_t measurementBytes =
        sizeof(Meas) * static_cast<size_t>(numberOfTracks);

    const size_t statusBytes =
        sizeof(int) * static_cast<size_t>(numberOfTracks);

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_tracks),
        trackBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_measurements),
        measurementBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMalloc(
        reinterpret_cast<void**>(&d_status),
        statusBytes);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        d_tracks,
        tracks,
        trackBytes,
        cudaMemcpyHostToDevice);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        d_measurements,
        measurements,
        measurementBytes,
        cudaMemcpyHostToDevice);

    if (error != cudaSuccess)
        goto cleanup;

    {
        const dim3 grid(numberOfTracks);
        const dim3 block(upgraded_lkf_gpu::THREADS);

        upgraded_lkf_gpu::upgraded_lkf_kernel
            <<<grid, block>>>(
                d_tracks,
                d_measurements,
                *params,
                numberOfTracks,
                d_status);
    }

    error = cudaGetLastError();

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        tracks,
        d_tracks,
        trackBytes,
        cudaMemcpyDeviceToHost);

    if (error != cudaSuccess)
        goto cleanup;

    error = cudaMemcpy(
        trackStatus,
        d_status,
        statusBytes,
        cudaMemcpyDeviceToHost);

    if (error != cudaSuccess)
        goto cleanup;

    success = true;

cleanup:

    if (d_status != nullptr)
        cudaFree(d_status);

    if (d_measurements != nullptr)
        cudaFree(d_measurements);

    if (d_tracks != nullptr)
        cudaFree(d_tracks);

    return success;
}
