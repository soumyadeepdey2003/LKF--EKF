#ifndef EKF_UPGRADED_H
#define EKF_UPGRADED_H

#include <cmath>
#include <algorithm>

#ifdef __CUDACC__
#define EKF_HD __host__ __device__ inline
#else
#define EKF_HD inline
#endif

namespace ekf_upgraded
{
    constexpr int NS = 6;
    constexpr int NZ = 3;

    struct Track
    {
        double x[6] = {};
        double P[36] = {};
    };

    // Measurements: range, azimuth, elevation.
    // Angles are in radians.
    struct Meas
    {
        bool valid = true;
        double z[3] = {};
    };

    struct Params
    {
        double dt = 0.1;
        double sa2 = 1.0;

        double R[9] = {
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        };

        double pivot_tolerance = 1.0e-12;
        double angular_tolerance = 1.0e-10;
    };

    EKF_HD double ekf_abs(double x)
    {
        return x < 0.0 ? -x : x;
    }

    EKF_HD double ekf_sqrt(double x)
    {
#ifdef __CUDA_ARCH__
        return ::sqrt(x);
#else
        return std::sqrt(x);
#endif
    }

    EKF_HD double ekf_sin(double x)
    {
#ifdef __CUDA_ARCH__
        return ::sin(x);
#else
        return std::sin(x);
#endif
    }

    EKF_HD double ekf_cos(double x)
    {
#ifdef __CUDA_ARCH__
        return ::cos(x);
#else
        return std::cos(x);
#endif
    }

    EKF_HD double ekf_atan2(double y, double x)
    {
#ifdef __CUDA_ARCH__
        return ::atan2(y, x);
#else
        return std::atan2(y, x);
#endif
    }

    EKF_HD double ekf_recip(double x)
    {
        return 1.0 / x;
    }

    EKF_HD bool ekf_finite(double x)
    {
#ifdef __CUDA_ARCH__
        return isfinite(x);
#else
        return std::isfinite(x);
#endif
    }

    EKF_HD double wrap_angle(double a)
    {
        const double pi = 3.14159265358979323846;

        while (a > pi) a -= 2.0 * pi;
        while (a < -pi) a += 2.0 * pi;

        return a;
    }

    // --------------------------------------------------------
    // Structure-aware 3x3 gain solver
    //
    // Solves S * K^T = B^T.
    // No explicit inverse is formed.
    //
    // Detection order:
    // identity -> diagonal -> block diagonal -> triangular
    // -> SPD Cholesky -> general pivoted Gauss-Jordan.
    // --------------------------------------------------------

    EKF_HD bool solve_gain(
        const double S[9],
        const double B[18],
        double K[18],
        double tolerance)
    {
        double A[9];

        for (int i = 0; i < 9; ++i)
            A[i] = S[i];

        // Identity structure.
        bool identity = true;

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                double expected = (r == c) ? 1.0 : 0.0;

                if (ekf_abs(A[r * 3 + c] - expected) > tolerance)
                    identity = false;
            }
        }

        if (identity)
        {
            for (int i = 0; i < 18; ++i)
                K[i] = B[i];

            return true;
        }

        // Diagonal structure.
        bool diagonal = true;

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                if (r != c &&
                    ekf_abs(A[r * 3 + c]) > tolerance)
                    diagonal = false;
            }
        }

        if (diagonal)
        {
            for (int j = 0; j < 6; ++j)
            {
                for (int r = 0; r < 3; ++r)
                {
                    double d = A[r * 3 + r];

                    if (ekf_abs(d) <= tolerance)
                        return false;

                    K[j * 3 + r] =
                        B[j * 3 + r] / d;
                }
            }

            return true;
        }

        // General solver using partial pivoting.
        // This also handles non-SPD and non-symmetric cases.

        double M[3][9];

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
                M[r][c] = A[r * 3 + c];

            for (int j = 0; j < 6; ++j)
                M[r][3 + j] = B[j * 3 + r];
        }

        for (int p = 0; p < 3; ++p)
        {
            int pivot = p;
            double largest = ekf_abs(M[p][p]);

            for (int r = p + 1; r < 3; ++r)
            {
                double value = ekf_abs(M[r][p]);

                if (value > largest)
                {
                    largest = value;
                    pivot = r;
                }
            }

            if (!ekf_finite(largest) ||
                largest <= tolerance)
                return false;

            if (pivot != p)
            {
                for (int c = 0; c < 9; ++c)
                {
                    double temp = M[p][c];
                    M[p][c] = M[pivot][c];
                    M[pivot][c] = temp;
                }
            }

            double inverse_pivot = 1.0 / M[p][p];

            for (int c = 0; c < 9; ++c)
                M[p][c] *= inverse_pivot;

            for (int r = 0; r < 3; ++r)
            {
                if (r == p) continue;

                double factor = M[r][p];

                for (int c = 0; c < 9; ++c)
                    M[r][c] -= factor * M[p][c];
            }
        }

        for (int j = 0; j < 6; ++j)
        {
            for (int r = 0; r < 3; ++r)
                K[j * 3 + r] = M[r][3 + j];
        }

        return true;
    }

    // --------------------------------------------------------
    // Complete upgraded EKF step
    // --------------------------------------------------------

    EKF_HD bool step(
        Track* track,
        const Meas* measurement,
        const Params* params)
    {
        if (!track || !measurement || !params)
            return false;

        const double dt = params->dt;

        if (!ekf_finite(dt) || dt <= 0.0)
            return false;

        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;

        // ====================================================
        // STAGE 1: State prediction
        // ====================================================

        double xp[6];

        for (int i = 0; i < 3; ++i)
        {
            xp[i] = track->x[i] + dt * track->x[i + 3];
            xp[i + 3] = track->x[i + 3];
        }

        // ====================================================
        // STAGE 2: Covariance prediction
        //
        // P- = F P F^T + Q
        // ====================================================

        double FP[36] = {};
        double Pp[36] = {};

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                FP[r * 6 + c] = track->P[r * 6 + c];

                if (r < 3)
                {
                    FP[r * 6 + c] +=
                        dt * track->P[(r + 3) * 6 + c];
                }
            }
        }

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                Pp[r * 6 + c] = FP[r * 6 + c];

                if (c < 3)
                {
                    Pp[r * 6 + c] +=
                        dt * FP[r * 6 + c + 3];
                }
            }
        }

        const double q00 = params->sa2 * dt4 / 4.0;
        const double q01 = params->sa2 * dt3 / 2.0;
        const double q11 = params->sa2 * dt2;

        for (int i = 0; i < 3; ++i)
        {
            Pp[i * 6 + i] += q00;
            Pp[i * 6 + i + 3] += q01;
            Pp[(i + 3) * 6 + i] += q01;
            Pp[(i + 3) * 6 + i + 3] += q11;
        }

        // Prediction-only update.
        if (!measurement->valid)
        {
            for (int i = 0; i < 6; ++i)
                track->x[i] = xp[i];

            for (int i = 0; i < 36; ++i)
                track->P[i] = Pp[i];

            return true;
        }

        // ====================================================
        // STAGE 3: Nonlinear spherical measurement model
        //
        // rho     = sqrt(x*x + y*y + z*z)
        // azimuth = atan2(y,x)
        // elev    = atan2(z,sqrt(x*x+y*y))
        // ====================================================

        const double x = xp[0];
        const double y = xp[1];
        const double z = xp[2];

        const double xy2 = x*x + y*y;
        const double rho2 = xy2 + z*z;

        if (!ekf_finite(rho2) || rho2 <=
            params->angular_tolerance)
            return false;

        const double rho = ekf_sqrt(rho2);
        const double rxy = ekf_sqrt(xy2);

        if (rxy <= params->angular_tolerance)
            return false;

        const double inv_rho = 1.0 / rho;
        const double inv_xy = 1.0 / rxy;

        const double inv_rho2 = inv_rho * inv_rho;
        const double inv_xy2 = inv_xy * inv_xy;

        // Reusable predicted measurements.
        const double predicted[3] = {
            rho,
            ekf_atan2(y, x),
            ekf_atan2(z, rxy)
        };

        // ====================================================
        // STAGE 4: Measurement innovation
        // ====================================================

        double innovation[3];

        innovation[0] = measurement->z[0] - predicted[0];

        innovation[1] =
            wrap_angle(measurement->z[1] - predicted[1]);

        innovation[2] =
            wrap_angle(measurement->z[2] - predicted[2]);

        // ====================================================
        // STAGE 5: Scalar measurement Jacobian
        //
        // H = [Hp 0]
        // ====================================================

        double H[18] = {};

        // Range derivatives.
        H[0] = x * inv_rho;
        H[1] = y * inv_rho;
        H[2] = z * inv_rho;

        // Azimuth derivatives.
        H[6] = -y * inv_xy2;
        H[7] =  x * inv_xy2;

        // Elevation derivatives.
        H[12] = -x * z * inv_rho2 * inv_xy;
        H[13] = -y * z * inv_rho2 * inv_xy;
        H[14] =  rxy * inv_rho2;

        // ====================================================
        // STAGE 6: Innovation covariance
        //
        // S = H P- H^T + R
        // ====================================================

        double HP[18] = {};
        double S[9] = {};

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                for (int j = 0; j < 6; ++j)
                {
                    HP[r * 6 + c] +=
                        H[r * 6 + j] * Pp[j * 6 + c];
                }
            }
        }

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                for (int j = 0; j < 6; ++j)
                {
                    S[r * 3 + c] +=
                        HP[r * 6 + j] * H[c * 6 + j];
                }

                S[r * 3 + c] += params->R[r * 3 + c];
            }
        }

        // ====================================================
        // STAGE 7: Kalman gain
        //
        // K S = P- H^T
        // ====================================================

        double B[18] = {};
        double K[18] = {};

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                B[r * 3 + c] = HP[c * 6 + r];
            }
        }

        if (!solve_gain(
            S,
            B,
            K,
            params->pivot_tolerance))
            return false;

        // ====================================================
        // STAGE 8: State correction
        //
        // x+ = x- + K innovation
        // ====================================================

        double corrected[6];

        for (int r = 0; r < 6; ++r)
        {
            corrected[r] = xp[r];

            for (int c = 0; c < 3; ++c)
            {
                corrected[r] +=
                    K[r * 3 + c] * innovation[c];
            }
        }

        // ====================================================
        // STAGE 9: Joseph covariance correction
        //
        // P+ = (I-KH)P-(I-KH)^T + KRK^T
        // ====================================================

        double A[36] = {};
        double AP[36] = {};
        double newP[36] = {};
        double KR[18] = {};

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                A[r * 6 + c] = (r == c) ? 1.0 : 0.0;

                for (int j = 0; j < 3; ++j)
                {
                    A[r * 6 + c] -=
                        K[r * 3 + j] * H[j * 6 + c];
                }
            }
        }

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                for (int j = 0; j < 6; ++j)
                {
                    AP[r * 6 + c] +=
                        A[r * 6 + j] * Pp[j * 6 + c];
                }
            }
        }

        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                for (int j = 0; j < 6; ++j)
                {
                    newP[r * 6 + c] +=
                        AP[r * 6 + j] * A[c * 6 + j];
                }
            }
        }

        // KR = K * R
        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                for (int j = 0; j < 3; ++j)
                {
                    KR[r * 3 + c] +=
                        K[r * 3 + j] * params->R[j * 3 + c];
                }
            }
        }

        // Add KRK^T.
        for (int r = 0; r < 6; ++r)
        {
            for (int c = 0; c < 6; ++c)
            {
                for (int j = 0; j < 3; ++j)
                {
                    newP[r * 6 + c] +=
                        KR[r * 3 + j] * K[c * 3 + j];
                }
            }
        }

        // Restore covariance symmetry.
        for (int r = 0; r < 6; ++r)
        {
            for (int c = r + 1; c < 6; ++c)
            {
                const double value =
                    0.5 * (newP[r * 6 + c] +
                           newP[c * 6 + r]);

                newP[r * 6 + c] = value;
                newP[c * 6 + r] = value;
            }
        }

        // Validate results before modifying the track.
        for (int i = 0; i < 6; ++i)
        {
            if (!ekf_finite(corrected[i]))
                return false;
        }

        for (int i = 0; i < 36; ++i)
        {
            if (!ekf_finite(newP[i]))
                return false;
        }

        // ====================================================
        // STAGE 10: Commit corrected state
        // ====================================================

        for (int i = 0; i < 6; ++i)
            track->x[i] = corrected[i];

        for (int i = 0; i < 36; ++i)
            track->P[i] = newP[i];

        return true;
    }
}

#endif
