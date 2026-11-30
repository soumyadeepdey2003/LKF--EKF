#include <cmath>
#include <cstddef>
#include <algorithm>

#include "../common/lkf_conventional.h"

// OpenMP is optional at compile time. Without OpenMP, the pragmas are
// ignored by ordinary C++ compilers and this function remains correct.
namespace lkf_upgraded_cpu_detail
{
    constexpr double STRUCTURE_TOLERANCE = 1.0e-12;
    constexpr double PIVOT_TOLERANCE = 1.0e-12;

    enum class SolverType
    {
        Identity,
        Diagonal,
        BlockDiagonal,
        LowerTriangular,
        UpperTriangular,
        Cholesky,
        General,
        Invalid
    };

    inline bool near_zero(double value, double tolerance)
    {
        return std::abs(value) <= tolerance;
    }

    inline bool near_one(double value, double tolerance)
    {
        return std::abs(value + (-1.0)) <= tolerance;
    }

    inline bool is_symmetric(const double S[3][3], double tolerance)
    {
        return near_zero(S[0][1] + (-S[1][0]), tolerance) &&
               near_zero(S[0][2] + (-S[2][0]), tolerance) &&
               near_zero(S[1][2] + (-S[2][1]), tolerance);
    }

    inline bool is_identity(const double S[3][3], double tolerance)
    {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double expected = (r == c) ? 1.0 : 0.0;
                if (!near_zero(S[r][c] + (-expected), tolerance))
                    return false;
            }
        return true;
    }

    inline bool is_diagonal(const double S[3][3], double tolerance)
    {
        return near_zero(S[0][1], tolerance) &&
               near_zero(S[0][2], tolerance) &&
               near_zero(S[1][0], tolerance) &&
               near_zero(S[1][2], tolerance) &&
               near_zero(S[2][0], tolerance) &&
               near_zero(S[2][1], tolerance);
    }

    // Return the coupled pair (p,q) and independent index h.
    inline bool detect_block_diagonal(
        const double S[3][3],
        double tolerance,
        int& p,
        int& q,
        int& h)
    {
        const int pairs[3][3] = {
            {0, 1, 2},
            {0, 2, 1},
            {1, 2, 0}
        };

        for (int k = 0; k < 3; ++k)
        {
            const int a = pairs[k][0];
            const int b = pairs[k][1];
            const int independent = pairs[k][2];

            const bool row_zero =
                near_zero(S[independent][a], tolerance) &&
                near_zero(S[independent][b], tolerance);

            const bool column_zero =
                near_zero(S[a][independent], tolerance) &&
                near_zero(S[b][independent], tolerance);

            const bool pair_is_coupled =
                !near_zero(S[a][b], tolerance) ||
                !near_zero(S[b][a], tolerance);

            if (row_zero && column_zero && pair_is_coupled)
            {
                p = a;
                q = b;
                h = independent;
                return true;
            }
        }
        return false;
    }

    inline SolverType detect_solver(
        const double S[3][3],
        double tolerance,
        int& block_p,
        int& block_q,
        int& block_h)
    {
        // Required detection order from the report:
        // identity -> diagonal -> block diagonal -> triangular -> SPD -> general.
        if (is_identity(S, tolerance))
            return SolverType::Identity;

        if (is_diagonal(S, tolerance))
            return SolverType::Diagonal;

        if (detect_block_diagonal(
                S, tolerance, block_p, block_q, block_h))
            return SolverType::BlockDiagonal;

        const bool lower =
            near_zero(S[0][1], tolerance) &&
            near_zero(S[0][2], tolerance) &&
            near_zero(S[1][2], tolerance);

        const bool upper =
            near_zero(S[1][0], tolerance) &&
            near_zero(S[2][0], tolerance) &&
            near_zero(S[2][1], tolerance);

        if (lower)
            return SolverType::LowerTriangular;

        if (upper)
            return SolverType::UpperTriangular;

        if (is_symmetric(S, tolerance))
            return SolverType::Cholesky;

        return SolverType::General;
    }

    inline bool solve_gain(
        const double inputS[3][3],
        const double B[3][6],
        double U[3][6],
        SolverType& selected_solver,
        double structure_tolerance,
        double pivot_tolerance)
    {
        double S[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                S[r][c] = inputS[r][c];

        int block_p = -1;
        int block_q = -1;
        int block_h = -1;

        selected_solver = detect_solver(
            S, structure_tolerance, block_p, block_q, block_h);

        // Case 1: identity.
        if (selected_solver == SolverType::Identity)
        {
            for (int r = 0; r < 3; ++r)
                for (int j = 0; j < 6; ++j)
                    U[r][j] = B[r][j];
            return true;
        }

        // Case 2: diagonal.
        if (selected_solver == SolverType::Diagonal)
        {
            for (int r = 0; r < 3; ++r)
            {
                if (std::abs(S[r][r]) <= pivot_tolerance)
                    return false;

                const double denominator = S[r][r];
                #pragma omp simd
                for (int j = 0; j < 6; ++j)
                    U[r][j] = B[r][j] / denominator;
            }
            return true;
        }

        // Case 3: one coupled 2x2 block plus one independent scalar.
        if (selected_solver == SolverType::BlockDiagonal)
        {
            const int p = block_p;
            const int q = block_q;
            const int h = block_h;

            const double product_pq = S[p][q] * S[q][p];
            const double Delta_pq = S[p][p] * S[q][q] + (-product_pq);

            if (std::abs(Delta_pq) <= pivot_tolerance ||
                std::abs(S[h][h]) <= pivot_tolerance)
                return false;

            const double inv_delta = 1.0 / Delta_pq;
            const double inv_h = 1.0 / S[h][h];

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term_p = S[q][q] * B[p][j];
                const double term_q = S[p][q] * B[q][j];
                U[p][j] = (term_p + (-term_q)) * inv_delta;

                const double term_r = S[p][p] * B[q][j];
                const double term_s = S[q][p] * B[p][j];
                U[q][j] = (term_r + (-term_s)) * inv_delta;

                U[h][j] = B[h][j] * inv_h;
            }
            return true;
        }

        // Case 4a: lower-triangular forward substitution.
        if (selected_solver == SolverType::LowerTriangular)
        {
            if (std::abs(S[0][0]) <= pivot_tolerance ||
                std::abs(S[1][1]) <= pivot_tolerance ||
                std::abs(S[2][2]) <= pivot_tolerance)
                return false;

            const double inv00 = 1.0 / S[0][0];
            const double inv11 = 1.0 / S[1][1];
            const double inv22 = 1.0 / S[2][2];

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
                U[0][j] = B[0][j] * inv00;

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double correction = S[1][0] * U[0][j];
                U[1][j] = (B[1][j] + (-correction)) * inv11;
            }

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term1 = S[2][0] * U[0][j];
                const double term2 = S[2][1] * U[1][j];
                U[2][j] = (B[2][j] + (-term1) + (-term2)) * inv22;
            }
            return true;
        }

        // Case 4b: upper-triangular backward substitution.
        if (selected_solver == SolverType::UpperTriangular)
        {
            if (std::abs(S[0][0]) <= pivot_tolerance ||
                std::abs(S[1][1]) <= pivot_tolerance ||
                std::abs(S[2][2]) <= pivot_tolerance)
                return false;

            const double inv00 = 1.0 / S[0][0];
            const double inv11 = 1.0 / S[1][1];
            const double inv22 = 1.0 / S[2][2];

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
                U[2][j] = B[2][j] * inv22;

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double correction = S[1][2] * U[2][j];
                U[1][j] = (B[1][j] + (-correction)) * inv11;
            }

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term1 = S[0][1] * U[1][j];
                const double term2 = S[0][2] * U[2][j];
                U[0][j] = (B[0][j] + (-term1) + (-term2)) * inv00;
            }
            return true;
        }

        // Case 5: symmetric positive-definite scalar Cholesky.
        if (selected_solver == SolverType::Cholesky)
        {
            const double l11_sq = S[0][0];
            if (!(l11_sq > pivot_tolerance))
                return false;

            const double l11 = std::sqrt(l11_sq);
            const double l21 = S[1][0] / l11;
            const double l31 = S[2][0] / l11;

            const double l22_sq =
                S[1][1] + (-(l21 * l21));

            if (!(l22_sq > pivot_tolerance))
                return false;

            const double l22 = std::sqrt(l22_sq);
            const double l32_product = l31 * l21;
            const double l32 = (S[2][1] + (-l32_product)) / l22;

            const double l33_sq =
                S[2][2] + (-(l31 * l31)) + (-(l32 * l32));

            if (!(l33_sq > pivot_tolerance))
                return false;

            const double l33 = std::sqrt(l33_sq);

            double w[3][6];

            // Forward solve. The six RHS columns are independent.
            #pragma omp simd
            for (int j = 0; j < 6; ++j)
                w[0][j] = B[0][j] / l11;

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term = l21 * w[0][j];
                w[1][j] = (B[1][j] + (-term)) / l22;
            }

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term1 = l31 * w[0][j];
                const double term2 = l32 * w[1][j];
                w[2][j] = (B[2][j] + (-term1) + (-term2)) / l33;
            }

            // Backward solve.
            #pragma omp simd
            for (int j = 0; j < 6; ++j)
                U[2][j] = w[2][j] / l33;

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term = l32 * U[2][j];
                U[1][j] = (w[1][j] + (-term)) / l22;
            }

            #pragma omp simd
            for (int j = 0; j < 6; ++j)
            {
                const double term1 = l21 * U[1][j];
                const double term2 = l31 * U[2][j];
                U[0][j] = (w[0][j] + (-term1) + (-term2)) / l11;
            }
            return true;
        }

        // Case 6: general nonsingular matrix, pivoted scalar Gauss-Jordan.
        // S and B are scalar storage arrays; no inverse is formed.
        if (selected_solver == SolverType::General)
        {
            // The Gauss-Jordan fallback operates on a working copy of B.
            // Initialise U from B before applying row swaps and elimination.
            for (int r = 0; r < 3; ++r)
                for (int j = 0; j < 6; ++j)
                    U[r][j] = B[r][j];

            for (int k = 0; k < 3; ++k)
            {
                int pivot_row = k;
                double largest = std::abs(S[k][k]);

                for (int r = k + 1; r < 3; ++r)
                {
                    const double candidate = std::abs(S[r][k]);
                    if (candidate > largest)
                    {
                        largest = candidate;
                        pivot_row = r;
                    }
                }

                if (largest <= pivot_tolerance)
                    return false;

                if (pivot_row != k)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        const double temp = S[k][c];
                        S[k][c] = S[pivot_row][c];
                        S[pivot_row][c] = temp;
                    }

                    for (int j = 0; j < 6; ++j)
                    {
                        const double temp = U[k][j];
                        U[k][j] = U[pivot_row][j];
                        U[pivot_row][j] = temp;
                    }
                }

                const double pivot = S[k][k];
                if (std::abs(pivot) <= pivot_tolerance)
                    return false;

                const double inv_pivot = 1.0 / pivot;

                for (int c = 0; c < 3; ++c)
                    S[k][c] = S[k][c] * inv_pivot;

                for (int j = 0; j < 6; ++j)
                    U[k][j] = U[k][j] * inv_pivot;

                for (int r = 0; r < 3; ++r)
                {
                    if (r == k)
                        continue;

                    const double factor_r = S[r][k];

                    for (int c = 0; c < 3; ++c)
                    {
                        const double product = factor_r * S[k][c];
                        S[r][c] = S[r][c] + (-product);
                    }

                    for (int j = 0; j < 6; ++j)
                    {
                        const double product = factor_r * U[k][j];
                        U[r][j] = U[r][j] + (-product);
                    }

                    S[r][k] = 0.0;
                }
            }
            return true;
        }

        selected_solver = SolverType::Invalid;
        return false;
    }

    inline bool process_one_track(
        Track& track,
        const Meas& measurement,
        const KFParams& params)
    {
        // Unpack the covariance into the report's A, C, D blocks.
        double A[3][3], C[3][3], D[3][3];

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                A[r][c] = track.P[r * NS + c];
                C[r][c] = track.P[r * NS + (c + 3)];
                D[r][c] = track.P[(r + 3) * NS + (c + 3)];
            }
        }

        // A and D are defined as symmetric in the supplied algorithm.
        // Use their stored upper-triangle values to enforce that representation.
        for (int r = 0; r < 3; ++r)
        {
            for (int c = r + 1; c < 3; ++c)
            {
                A[c][r] = A[r][c];
                D[c][r] = D[r][c];
            }
        }

        const double dt = params.dt;
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;

        const double q_pp = params.sa2 * dt4 / 4.0;
        const double q_pv = params.sa2 * dt3 / 2.0;
        const double q_vv = params.sa2 * dt2;

        // ----------------------------------------------------
        // Stage 1: scalar state prediction.
        // ----------------------------------------------------
        double t_pred[3];
        double x_pred[6];

        #pragma omp simd
        for (int a = 0; a < 3; ++a)
            t_pred[a] = dt * track.x[a + 3];

        #pragma omp simd
        for (int a = 0; a < 3; ++a)
        {
            x_pred[a] = track.x[a] + t_pred[a];
            x_pred[a + 3] = track.x[a + 3];
        }

        // ----------------------------------------------------
        // Stage 2: scalar covariance prediction.
        // ----------------------------------------------------
        double tC1[3][3], tC2[3][3], tD2[3][3], tD1[3][3];
        double A_pred[3][3], C_pred[3][3], D_pred[3][3];

        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                tC1[r][c] = dt * C[r][c];
                tC2[r][c] = dt * C[c][r];
                tD2[r][c] = dt2 * D[r][c];
                tD1[r][c] = dt * D[r][c];
            }

        for (int r = 0; r < 3; ++r)
        {
            for (int c = r; c < 3; ++c)
            {
                const double q_pp_rc = (r == c) ? q_pp : 0.0;
                const double value =
                    A[r][c] + tC1[r][c] + tC2[r][c] +
                    tD2[r][c] + q_pp_rc;

                A_pred[r][c] = value;
                A_pred[c][r] = value;
            }
        }

        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double q_pv_rc = (r == c) ? q_pv : 0.0;
                C_pred[r][c] = C[r][c] + tD1[r][c] + q_pv_rc;
            }

        for (int r = 0; r < 3; ++r)
        {
            for (int c = r; c < 3; ++c)
            {
                const double q_vv_rc = (r == c) ? q_vv : 0.0;
                const double value = D[r][c] + q_vv_rc;
                D_pred[r][c] = value;
                D_pred[c][r] = value;
            }
        }

        // Missing measurement: keep prediction only.
        if (!measurement.valid)
        {
            for (int a = 0; a < 6; ++a)
                track.x[a] = x_pred[a];

            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                {
                    track.P[r * NS + c] = A_pred[r][c];
                    track.P[r * NS + (c + 3)] = C_pred[r][c];
                    track.P[(r + 3) * NS + c] = C_pred[c][r];
                    track.P[(r + 3) * NS + (c + 3)] = D_pred[r][c];
                }
            return true;
        }

        // ----------------------------------------------------
        // Stage 3: negative-summation innovation.
        // ----------------------------------------------------
        double neg_pred[3];
        double y[3];

        #pragma omp simd
        for (int a = 0; a < 3; ++a)
            neg_pred[a] = -x_pred[a];

        #pragma omp simd
        for (int a = 0; a < 3; ++a)
            y[a] = measurement.z[a] + neg_pred[a];

        // ----------------------------------------------------
        // Stage 4: scalar innovation covariance.
        // ----------------------------------------------------
        double S[3][3];

        for (int r = 0; r < 3; ++r)
        {
            for (int c = r; c < 3; ++c)
            {
                const double value = A_pred[r][c] + params.R[r * 3 + c];
                S[r][c] = value;
                S[c][r] = value;
            }
        }

        // ----------------------------------------------------
        // Stage 5: scalar gain system S*U=B.
        // ----------------------------------------------------
        double B[3][6];
        double U[3][6] = {};
        double K[6][3] = {};

        for (int r = 0; r < 3; ++r)
        {
            B[r][0] = A_pred[r][0];
            B[r][1] = A_pred[r][1];
            B[r][2] = A_pred[r][2];
            B[r][3] = C_pred[r][0];
            B[r][4] = C_pred[r][1];
            B[r][5] = C_pred[r][2];
        }

        SolverType selected_solver = SolverType::Invalid;

        if (!solve_gain(
                S, B, U, selected_solver,
                STRUCTURE_TOLERANCE, PIVOT_TOLERANCE))
            return false;

        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 3; ++c)
                K[r][c] = U[c][r];

        // ----------------------------------------------------
        // Stage 6: scalar state correction.
        // ----------------------------------------------------
        double g[6][3];
        double delta_x[6];
        double x_new[6];

        #pragma omp simd collapse(2)
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 3; ++c)
                g[r][c] = K[r][c] * y[c];

        #pragma omp simd
        for (int r = 0; r < 6; ++r)
        {
            delta_x[r] = g[r][0] + g[r][1] + g[r][2];
            x_new[r] = x_pred[r] + delta_x[r];
        }

        // ----------------------------------------------------
        // Stage 7: scalar Joseph covariance correction.
        // Every intermediate below is stored and reused.
        // ----------------------------------------------------
        double Kp[3][3], Kv[3][3], M[3][3];
        double Fv[3][3], E[3][3], Gp[3][3], Gv[3][3];
        double T[3][3], U_A[3][3];
        double Npp[3][3], Npv[3][3], Nvv[3][3];
        double T_C[3][3], L[3][3], V[3][3], W[3][3];
        double A_new[3][3], C_new[3][3], D_new[3][3];

        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                Kp[r][c] = K[r][c];
                Kv[r][c] = K[r + 3][c];

                const double delta_rc = (r == c) ? 1.0 : 0.0;
                M[r][c] = delta_rc + (-Kp[r][c]);
            }

        // Fv = A_pred * Kv^T, scalar-expanded.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double f1 = A_pred[r][0] * Kv[c][0];
                const double f2 = A_pred[r][1] * Kv[c][1];
                const double f3 = A_pred[r][2] * Kv[c][2];
                Fv[r][c] = f1 + f2 + f3;
                E[r][c] = C_pred[r][c] + (-Fv[r][c]);
            }

        // Gp = R*Kp^T and Gv = R*Kv^T.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double gp1 = params.R[r * 3 + 0] * Kp[c][0];
                const double gp2 = params.R[r * 3 + 1] * Kp[c][1];
                const double gp3 = params.R[r * 3 + 2] * Kp[c][2];
                Gp[r][c] = gp1 + gp2 + gp3;

                const double gv1 = params.R[r * 3 + 0] * Kv[c][0];
                const double gv2 = params.R[r * 3 + 1] * Kv[c][1];
                const double gv3 = params.R[r * 3 + 2] * Kv[c][2];
                Gv[r][c] = gv1 + gv2 + gv3;
            }

        // T = M*A_pred.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double t1 = M[r][0] * A_pred[0][c];
                const double t2 = M[r][1] * A_pred[1][c];
                const double t3 = M[r][2] * A_pred[2][c];
                T[r][c] = t1 + t2 + t3;
            }

        // U_A = T*M^T.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double u1 = T[r][0] * M[c][0];
                const double u2 = T[r][1] * M[c][1];
                const double u3 = T[r][2] * M[c][2];
                U_A[r][c] = u1 + u2 + u3;
            }

        // Reusable noise contributions.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double pp1 = Kp[r][0] * Gp[0][c];
                const double pp2 = Kp[r][1] * Gp[1][c];
                const double pp3 = Kp[r][2] * Gp[2][c];
                Npp[r][c] = pp1 + pp2 + pp3;

                const double pv1 = Kp[r][0] * Gv[0][c];
                const double pv2 = Kp[r][1] * Gv[1][c];
                const double pv3 = Kp[r][2] * Gv[2][c];
                Npv[r][c] = pv1 + pv2 + pv3;

                const double vv1 = Kv[r][0] * Gv[0][c];
                const double vv2 = Kv[r][1] * Gv[1][c];
                const double vv3 = Kv[r][2] * Gv[2][c];
                Nvv[r][c] = vv1 + vv2 + vv3;
            }

        // Position-position block: calculate unique upper triangle.
        for (int r = 0; r < 3; ++r)
        {
            for (int c = r; c < 3; ++c)
            {
                const double value = U_A[r][c] + Npp[r][c];
                A_new[r][c] = value;
                A_new[c][r] = value;
            }
        }

        // T_C = M*E, then C_new = T_C + Npv.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double tc1 = M[r][0] * E[0][c];
                const double tc2 = M[r][1] * E[1][c];
                const double tc3 = M[r][2] * E[2][c];
                T_C[r][c] = tc1 + tc2 + tc3;
                C_new[r][c] = T_C[r][c] + Npv[r][c];
            }

        // L, V and W are stored separately and reused in D_new.
        #pragma omp simd collapse(2)
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                const double l1 = Kv[r][0] * Fv[0][c];
                const double l2 = Kv[r][1] * Fv[1][c];
                const double l3 = Kv[r][2] * Fv[2][c];
                L[r][c] = l1 + l2 + l3;

                const double v1 = C_pred[0][r] * Kv[c][0];
                const double v2 = C_pred[1][r] * Kv[c][1];
                const double v3 = C_pred[2][r] * Kv[c][2];
                V[r][c] = v1 + v2 + v3;

                const double w1 = Kv[r][0] * C_pred[0][c];
                const double w2 = Kv[r][1] * C_pred[1][c];
                const double w3 = Kv[r][2] * C_pred[2][c];
                W[r][c] = w1 + w2 + w3;
            }

        // Velocity-velocity block: calculate unique upper triangle.
        for (int r = 0; r < 3; ++r)
        {
            for (int c = r; c < 3; ++c)
            {
                const double value =
                    L[r][c] + (-V[r][c]) + (-W[r][c]) +
                    D_pred[r][c] + Nvv[r][c];

                D_new[r][c] = value;
                D_new[c][r] = value;
            }
        }

        // Commit state and covariance only after the full update succeeds.
        for (int a = 0; a < 6; ++a)
            track.x[a] = x_new[a];

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                track.P[r * NS + c] = A_new[r][c];
                track.P[r * NS + (c + 3)] = C_new[r][c];
                track.P[(r + 3) * NS + c] = C_new[c][r];
                track.P[(r + 3) * NS + (c + 3)] = D_new[r][c];
            }
        }

        return true;
    }
}

// ============================================================
// Public function: upgraded scalar-expanded LKF on CPU.
//
// One OpenMP iteration processes one independent object track.
// Within each track, independent scalar outputs are marked with
// OpenMP SIMD directives. Stage dependencies remain ordered.
// ============================================================

bool lkf_upgraded_cpu_step(
    Track* tracks,
    const Meas* measurements,
    int number_of_tracks,
    const KFParams& params)
{
    if (tracks == nullptr || measurements == nullptr ||
        number_of_tracks <= 0)
        return false;

    if (!std::isfinite(params.dt) ||
        !std::isfinite(params.sa2) ||
        params.dt <= 0.0 ||
        params.sa2 < 0.0)
        return false;

    for (int i = 0; i < 9; ++i)
        if (!std::isfinite(params.R[i]))
            return false;

    int all_ok = 1;

    // Independent tracks are distributed across CPU threads.
    // The reduction safely combines per-track success states.
    #pragma omp parallel for schedule(static) reduction(&:all_ok)
    for (int track_id = 0; track_id < number_of_tracks; ++track_id)
    {
        Track local_track = tracks[track_id];

        const bool ok =
            lkf_upgraded_cpu_detail::process_one_track(
                local_track, measurements[track_id], params);

        if (ok)
            tracks[track_id] = local_track;
        else
            all_ok = 0;
    }

    return all_ok != 0;
}
