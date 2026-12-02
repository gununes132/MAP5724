#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>
#include <limits>


int main() {
    std::ofstream csv("res/imp6c.csv");
    csv << "h,M,omega,dimensao_matriz,iteracoes,tempo_seg\n";

    std::vector<int> M_vals = {20, 40, 80, 160, 320};
    std::vector<double> omega_vals = {0.8, 1.0, 1.5, 1.8, 1.9, 1.95, 1.97, 2.0};

    const long max_iter = 200000; // limite para evitar loop infinito

    for (int M : M_vals) {
        double h = 1.0 / M;
        int n = M + 1;
        long N_interior = M - 1;
        long dim = N_interior * N_interior;

        for (double omega : omega_vals) {

            std::vector<double> u(n * n, 0.0);
            auto idx = [n](int i, int j) { return i * n + j; };

            // Preenche o contorno (permanece fixo durante toda a iteração)
            for (int i = 0; i < n; ++i) {
                double x = i * h;
                u[idx(i, 0)] = (x - 1.0) * std::sin(x); // y = 0
                u[idx(i, M)] = x * (2.0 - x);           // y = 1
            }
            for (int j = 0; j < n; ++j) {
                double y = j * h;
                u[idx(0, j)] = 0.0; // x = 0
                u[idx(M, j)] = y;   // x = 1
            }

            long iter = 0;
            double norm_num, norm_den;
            bool convergiu = false;

            auto t0 = std::chrono::high_resolution_clock::now();

            do {
                norm_num = 0.0;
                norm_den = 0.0;

                // Standard row ordering, igual ao Gauss-Seidel do item (b)
                for (int i = 1; i < M; ++i) {
                    for (int j = 1; j < M; ++j) {
                        double u_old = u[idx(i, j)];

                        double u_gs = 0.25 * ( u[idx(i-1, j)] + u[idx(i+1, j)]
                                              + u[idx(i, j-1)] + u[idx(i, j+1)] );

                        // Passo de relaxacao (SOR): omega=1 recupera Gauss-Seidel
                        double u_novo = u_old + omega * (u_gs - u_old);

                        double diff = u_novo - u_old;
                        norm_num += diff * diff;
                        norm_den += u_novo * u_novo;

                        u[idx(i, j)] = u_novo;
                    }
                }

                ++iter;

                // Guarda de segurança: se diverge (ex: omega=2.0) ou estoura
                // range numerico, interrompe sem travar o programa.
                if (!std::isfinite(norm_num) || !std::isfinite(norm_den) || iter >= max_iter) {
                    break;
                }

            } while (std::sqrt(norm_num) / std::sqrt(norm_den) >= 1e-8);

            convergiu = std::isfinite(norm_num) && std::isfinite(norm_den)
                        && (std::sqrt(norm_num) / std::sqrt(norm_den) < 1e-8);

            auto t1 = std::chrono::high_resolution_clock::now();
            double tempo = std::chrono::duration<double>(t1 - t0).count();

            std::cout << "h=1/" << M << " omega=" << omega << " -> "
                      << (convergiu ? std::to_string(iter) : "NAO CONVERGIU") << "\n";

            csv << h << "," << M << "," << omega << "," << dim << ","
                << (convergiu ? iter : -1) << "," << tempo << "\n";
        }
    }

    csv.close();
    std::cout << "Implementacao 6c concluida.\n";
    return 0;
}