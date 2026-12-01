/*
 * ============================================================
 * ORIGINAL EXTENDED KALMAN FILTER (EKF)
 * Sequential CPU Implementation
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
 * Conventional floating-point arithmetic
 * Sequential CPU execution
 * Gaussian elimination with partial pivoting
 * Joseph covariance correction
 *
 * No CUDA, OpenMP, CORDIC or lightweight approximations.
 * ============================================================
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <array>
#include <vector>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>
#include <string>

namespace OriginalEKF {

constexpr int NX = 6;
constexpr int NZ = 3;

constexpr double PI =
    3.1415926535897932384626433832795;

using State = std::array<double, NX>;
using Measurement = std::array<double, NZ>;

using Matrix6 = std::array<double, NX * NX>;
using Matrix3 = std::array<double, NZ * NZ>;
using Gain = std::array<double, NX * NZ>;
using Jacobian = std::array<double, NZ * NX>;

struct Track {
    State x{};
    Matrix6 P{};
};

struct Parameters {
    double dt = 0.1;
    double acceleration_noise = 1.0;

    Matrix3 R = {
        4.0, 0.0, 0.0,
        0.0, 0.0004, 0.0,
        0.0, 0.0, 0.0004
    };
};

inline double& at(Matrix6& A, int r, int c) {
    return A[r * NX + c];
}

inline double at(const Matrix6& A, int r, int c) {
    return A[r * NX + c];
}

inline double& at3(Matrix3& A, int r, int c) {
    return A[r * NZ + c];
}

inline double at3(const Matrix3& A, int r, int c) {
    return A[r * NZ + c];
}

inline double& atH(Jacobian& H, int r, int c) {
    return H[r * NX + c];
}

inline double atH(const Jacobian& H, int r, int c) {
    return H[r * NX + c];
}

inline double& atK(Gain& K, int r, int c) {
    return K[r * NZ + c];
}

inline double atK(const Gain& K, int r, int c) {
    return K[r * NZ + c];
}

// ------------------------------------------------------------
// 1. Angle wrapping
// ------------------------------------------------------------

double wrap_angle(double angle) {
    while (angle > PI)
        angle -= 2.0 * PI;

    while (angle < -PI)
        angle += 2.0 * PI;

    return angle;
}

// ------------------------------------------------------------
// 2. State prediction
//
// X- = F X+
//
// State ordering:
// [x, y, z, vx, vy, vz]
// ------------------------------------------------------------

void predict_state(Track& track, double dt) {

    State predicted = track.x;

    predicted[0] = track.x[0] + dt * track.x[3];
    predicted[1] = track.x[1] + dt * track.x[4];
    predicted[2] = track.x[2] + dt * track.x[5];

    predicted[3] = track.x[3];
    predicted[4] = track.x[4];
    predicted[5] = track.x[5];

    track.x = predicted;
}

// ------------------------------------------------------------
// 3. Covariance prediction
//
// P- = F P+ F^T + Q
//
// Constant-velocity model with white acceleration noise.
// ------------------------------------------------------------

void predict_covariance(Track& track,
                        double dt,
                        double sigma_a) {

    Matrix6 F{};

    for (int i = 0; i < NX; ++i)
        at(F, i, i) = 1.0;

    at(F, 0, 3) = dt;
    at(F, 1, 4) = dt;
    at(F, 2, 5) = dt;

    Matrix6 FP{};
    Matrix6 predicted{};

    // FP = F * P
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += at(F, i, k) * at(track.P, k, j);

            at(FP, i, j) = sum;
        }
    }

    // P- = FP * F^T
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += at(FP, i, k) * at(F, j, k);

            at(predicted, i, j) = sum;
        }
    }

    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;

    const double qpp =
        sigma_a * sigma_a * dt4 / 4.0;

    const double qpv =
        sigma_a * sigma_a * dt3 / 2.0;

    const double qvv =
        sigma_a * sigma_a * dt2;

    for (int axis = 0; axis < 3; ++axis) {

        at(predicted, axis, axis) += qpp;

        at(predicted, axis, axis + 3) += qpv;

        at(predicted, axis + 3, axis) += qpv;

        at(predicted, axis + 3, axis + 3) += qvv;
    }

    track.P = predicted;
}

// ------------------------------------------------------------
// 4. Nonlinear spherical measurement function
//
// h(X) = [range, azimuth, elevation]
//
// Range    = sqrt(x*x + y*y + z*z)
// Azimuth  = atan2(y,x)
// Elevation= atan2(z,sqrt(x*x+y*y))
// ------------------------------------------------------------

Measurement measurement_function(const State& X) {

    const double x = X[0];
    const double y = X[1];
    const double z = X[2];

    const double horizontal =
        std::sqrt(x*x + y*y);

    const double range =
        std::sqrt(x*x + y*y + z*z);

    if (range < 1e-10)
        throw std::runtime_error(
            "Invalid measurement model: zero range."
        );

    Measurement predicted{};

    predicted[0] = range;

    predicted[1] = std::atan2(y, x);

    predicted[2] = std::atan2(z, horizontal);

    return predicted;
}

// ------------------------------------------------------------
// 5. Measurement Jacobian
//
// H = dh(X)/dX
//
// Evaluated at the predicted state.
// ------------------------------------------------------------

Jacobian measurement_jacobian(const State& X) {

    Jacobian H{};

    const double x = X[0];
    const double y = X[1];
    const double z = X[2];

    const double horizontal2 = x*x + y*y;

    const double horizontal =
        std::sqrt(horizontal2);

    const double range2 =
        horizontal2 + z*z;

    const double range =
        std::sqrt(range2);

    if (range < 1e-10 || horizontal < 1e-10)
        throw std::runtime_error(
            "Singular spherical measurement Jacobian."
        );

    // Range derivatives
    atH(H, 0, 0) = x / range;
    atH(H, 0, 1) = y / range;
    atH(H, 0, 2) = z / range;

    // Azimuth derivatives
    atH(H, 1, 0) = -y / horizontal2;
    atH(H, 1, 1) =  x / horizontal2;

    // Elevation derivatives
    atH(H, 2, 0) =
        -x * z / (range2 * horizontal);

    atH(H, 2, 1) =
        -y * z / (range2 * horizontal);

    atH(H, 2, 2) =
        horizontal / range2;

    // Velocity derivatives remain zero.

    return H;
}

// ------------------------------------------------------------
// 6. Innovation calculation
//
// nu = Z - h(X-)
// ------------------------------------------------------------

Measurement calculate_innovation(
    const Measurement& observed,
    const Measurement& predicted
) {

    Measurement innovation{};

    innovation[0] =
        observed[0] - predicted[0];

    innovation[1] =
        wrap_angle(observed[1] - predicted[1]);

    innovation[2] =
        wrap_angle(observed[2] - predicted[2]);

    return innovation;
}

// ------------------------------------------------------------
// 7. Innovation covariance
//
// S = H P- H^T + R
// ------------------------------------------------------------

Matrix3 innovation_covariance(
    const Matrix6& P,
    const Jacobian& H,
    const Matrix3& R
) {

    std::array<double, NZ * NX> HP{};

    Matrix3 S{};

    // HP = H * P
    for (int i = 0; i < NZ; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += atH(H, i, k) * at(P, k, j);

            HP[i * NX + j] = sum;
        }
    }

    // S = HP * H^T + R
    for (int i = 0; i < NZ; ++i) {
        for (int j = 0; j < NZ; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += HP[i * NX + k] * atH(H, j, k);

            at3(S, i, j) = sum + at3(R, i, j);
        }
    }

    return S;
}

// ------------------------------------------------------------
// 8. Conventional Gaussian elimination
//
// Solves:
// S * X = B
//
// Partial pivoting is used.
// No explicit matrix inverse is formed.
// ------------------------------------------------------------

bool solve_linear_system(
    Matrix3 A,
    std::array<double, NZ * NX> B,
    std::array<double, NZ * NX>& X
) {

    const int RHS = NX;

    for (int k = 0; k < NZ; ++k) {

        int pivot = k;

        double largest =
            std::fabs(at3(A, k, k));

        for (int r = k + 1; r < NZ; ++r) {

            const double value =
                std::fabs(at3(A, r, k));

            if (value > largest) {
                largest = value;
                pivot = r;
            }
        }

        if (largest < 1e-12)
            return false;

        if (pivot != k) {

            for (int j = 0; j < NZ; ++j)
                std::swap(
                    at3(A, k, j),
                    at3(A, pivot, j)
                );

            for (int j = 0; j < RHS; ++j)
                std::swap(
                    B[k * RHS + j],
                    B[pivot * RHS + j]
                );
        }

        const double diagonal = at3(A, k, k);

        for (int j = k; j < NZ; ++j)
            at3(A, k, j) /= diagonal;

        for (int j = 0; j < RHS; ++j)
            B[k * RHS + j] /= diagonal;

        for (int r = 0; r < NZ; ++r) {

            if (r == k)
                continue;

            const double factor = at3(A, r, k);

            for (int j = k; j < NZ; ++j)
                at3(A, r, j) -=
                    factor * at3(A, k, j);

            for (int j = 0; j < RHS; ++j)
                B[r * RHS + j] -=
                    factor * B[k * RHS + j];
        }
    }

    X = B;

    return true;
}

// ------------------------------------------------------------
// 9. Kalman gain
//
// K = P- H^T S^-1
//
// Computed by solving:
// S * K^T = H * P-
// ------------------------------------------------------------

Gain calculate_gain(
    const Matrix6& P,
    const Jacobian& H,
    const Matrix3& S
) {

    std::array<double, NZ * NX> RHS{};

    std::array<double, NZ * NX> solution{};

    // RHS = H * P
    for (int i = 0; i < NZ; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += atH(H, i, k) * at(P, k, j);

            RHS[i * NX + j] = sum;
        }
    }

    if (!solve_linear_system(S, RHS, solution))
        throw std::runtime_error(
            "Innovation covariance is singular."
        );

    Gain K{};

    // Transpose the solved matrix to obtain K.
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NZ; ++j)
            atK(K, i, j) = solution[j * NX + i];
    }

    return K;
}

// ------------------------------------------------------------
// 10. State correction
//
// X+ = X- + K * innovation
// ------------------------------------------------------------

void correct_state(
    Track& track,
    const Gain& K,
    const Measurement& innovation
) {

    State corrected = track.x;

    for (int i = 0; i < NX; ++i) {

        double correction = 0.0;

        for (int j = 0; j < NZ; ++j)
            correction += atK(K, i, j) * innovation[j];

        corrected[i] += correction;
    }

    track.x = corrected;
}

// ------------------------------------------------------------
// 11. Joseph covariance correction
//
// P+ = (I-KH)P-(I-KH)^T + KRK^T
// ------------------------------------------------------------

void correct_covariance(
    Track& track,
    const Gain& K,
    const Jacobian& H,
    const Matrix3& R
) {

    Matrix6 M{};

    Matrix6 MP{};

    Matrix6 posterior{};

    // M = I - K*H
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = (i == j) ? 1.0 : 0.0;

            for (int k = 0; k < NZ; ++k)
                sum -= atK(K, i, k) * atH(H, k, j);

            at(M, i, j) = sum;
        }
    }

    // MP = M * P-
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += at(M, i, k) * at(track.P, k, j);

            at(MP, i, j) = sum;
        }
    }

    // First Joseph term:
    // MP * M^T
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int k = 0; k < NX; ++k)
                sum += at(MP, i, k) * at(M, j, k);

            at(posterior, i, j) = sum;
        }
    }

    // Second Joseph term:
    // K * R * K^T
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NX; ++j) {

            double sum = 0.0;

            for (int a = 0; a < NZ; ++a) {
                for (int b = 0; b < NZ; ++b) {

                    sum +=
                        atK(K, i, a) *
                        at3(R, a, b) *
                        atK(K, j, b);
                }
            }

            at(posterior, i, j) += sum;
        }
    }

    // Remove minor floating-point asymmetry.
    for (int i = 0; i < NX; ++i) {
        for (int j = i; j < NX; ++j) {

            const double value =
                0.5 * (
                    at(posterior, i, j) +
                    at(posterior, j, i)
                );

            at(posterior, i, j) = value;
            at(posterior, j, i) = value;
        }
    }

    track.P = posterior;
}

// ------------------------------------------------------------
// 12. Complete EKF step
// ------------------------------------------------------------

bool ekf_step(
    Track& track,
    const Measurement& measurement,
    const Parameters& parameters
) {

    try {

        // Stage 1: State prediction
        predict_state(track, parameters.dt);

        // Stage 2: Covariance prediction
        predict_covariance(
            track,
            parameters.dt,
            parameters.acceleration_noise
        );

        // Stage 3: Nonlinear measurement prediction
        const Measurement predicted =
            measurement_function(track.x);

        // Stage 4: Measurement Jacobian
        const Jacobian H =
            measurement_jacobian(track.x);

        // Stage 5: Innovation
        const Measurement innovation =
            calculate_innovation(measurement, predicted);

        // Stage 6: Innovation covariance
        const Matrix3 S =
            innovation_covariance(
                track.P, H, parameters.R
            );

        // Stage 7: Kalman gain
        const Gain K =
            calculate_gain(track.P, H, S);

        // Stage 8: State correction
        correct_state(track, K, innovation);

        // Stage 9: Joseph covariance correction
        correct_covariance(track, K, H, parameters.R);

        return true;

    } catch (const std::exception& e) {

        std::cerr << "EKF update failed: "
                  << e.what() << '\n';

        return false;
    }
}

// ------------------------------------------------------------
// 13. Synthetic measurement generator
//
// Temporary testing only.
// Replace this input generator with the actual dataset
// measurement loader during dataset integration.
// ------------------------------------------------------------

Measurement generate_measurement(
    const State& truth,
    int frame
) {

    Measurement Z =
        measurement_function(truth);

    const double noise = static_cast<double>(frame);

    Z[0] += 0.3 * std::sin(noise * 0.13);

    Z[1] += 0.001 * std::sin(noise * 0.17);

    Z[2] += 0.001 * std::cos(noise * 0.11);

    return Z;
}

// ------------------------------------------------------------
// 14. Track initialization
// ------------------------------------------------------------

Track initialize_track() {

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
        at(track.P, i, i) = (i < 3) ? 25.0 : 10.0;

    return track;
}

// ------------------------------------------------------------
// 15. Main program
// ------------------------------------------------------------

} // namespace OriginalEKF

int main(int argc, char* argv[]) {

    using namespace OriginalEKF;

    int object_count = 100;
    int frames = 100;

    if (argc >= 2)
        object_count = std::atoi(argv[1]);

    if (argc >= 3)
        frames = std::atoi(argv[2]);

    if (object_count <= 0 || frames <= 0) {

        std::cerr << "Usage: " << argv[0]
                  << " [object_count] [frames]\n";

        return 1;
    }

    Parameters parameters;

    std::vector<Track> tracks(object_count);

    std::vector<State> truth(object_count);

    // Initialize objects sequentially.
    for (int i = 0; i < object_count; ++i) {

        tracks[i] = initialize_track();

        tracks[i].x[0] += i * 5.0;

        truth[i] = tracks[i].x;
    }

    std::cout << "\n========================================\n";
    std::cout << " ORIGINAL EKF - SEQUENTIAL CPU\n";
    std::cout << "========================================\n";

    std::cout << "Objects: " << object_count << '\n';
    std::cout << "Frames : " << frames << '\n';

    std::cout << "Execution: Sequential CPU\n";
    std::cout << "Measurement: Range / Azimuth / Elevation\n";

    std::cout << "========================================\n";

    int failed_updates = 0;

    for (int frame = 0; frame < frames; ++frame) {

        for (int object = 0;
             object < object_count;
             ++object) {

            // Generate the next synthetic truth position.
            truth[object][0] +=
                parameters.dt * truth[object][3];

            truth[object][1] +=
                parameters.dt * truth[object][4];

            truth[object][2] +=
                parameters.dt * truth[object][5];

            const Measurement Z =
                generate_measurement(truth[object], frame);

            if (!ekf_step(
                    tracks[object],
                    Z,
                    parameters)) {

                ++failed_updates;
            }
        }
    }

    std::cout << "\n============= FINAL RESULTS =============\n";

    std::cout << "Failed updates: "
              << failed_updates << '\n';

    std::cout << std::fixed << std::setprecision(6);

    if (!tracks.empty()) {

        std::cout << "\nFirst tracked object:\n";

        std::cout << "x  = " << tracks[0].x[0] << '\n';
        std::cout << "y  = " << tracks[0].x[1] << '\n';
        std::cout << "z  = " << tracks[0].x[2] << '\n';

        std::cout << "vx = " << tracks[0].x[3] << '\n';
        std::cout << "vy = " << tracks[0].x[4] << '\n';
        std::cout << "vz = " << tracks[0].x[5] << '\n';
    }

    std::cout << "\nExecution completed.\n";

    std::cout << "==========================================\n";

    return failed_updates == 0 ? 0 : 1;
}
