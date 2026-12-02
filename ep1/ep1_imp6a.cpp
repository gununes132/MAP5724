#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>

// Contorno g(x,y) do problema (8.1.8) - Exemplo 8.2.8
//   g(0,y) = 0
//   g(1,y) = y
//   g(x,0) = (x-1) sin(x)
//   g(x,1) = x (2 - x)

int main() {
    std::ofstream csv("res/imp6a.csv");
    csv << "h,M,dimensao_matriz,iteracoes,tempo_seg\n";

    std::vector<int> M_vals = {20, 40, 80, 160, 320};
    // M_vals.push_back(320); 
    for (int M : M_vals) {
        double h = 1.0 / M;
        int n = M + 1;                     // pontos por lado (0..M), incluindo contorno
        long N_interior = M - 1;           // pontos interiores por lado
        long dim = N_interior * N_interior; // dimensão do sistema (incógnitas)

        std::vector<double> u(n * n, 0.0), u_new(n * n, 0.0);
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
        u_new = u; // contorno copiado também para u_new

        long iter = 0;
        double norm_num, norm_den;

        auto t0 = std::chrono::high_resolution_clock::now();

        do {
            // Atualização de Jacobi: media dos 4 vizinhos (f = 0)
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < M; ++j) {
                    u_new[idx(i, j)] = 0.25 * ( u[idx(i-1, j)] + u[idx(i+1, j)]
                                               + u[idx(i, j-1)] + u[idx(i, j+1)] );
                }
            }

            // Critério de parada: ||u^(k+1) - u^(k)||_2 / ||u^(k+1)||_2 < 1e-8
            norm_num = 0.0;
            norm_den = 0.0;
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < M; ++j) {
                    double diff = u_new[idx(i, j)] - u[idx(i, j)];
                    norm_num += diff * diff;
                    norm_den += u_new[idx(i, j)] * u_new[idx(i, j)];
                }
            }

            std::swap(u, u_new);
            ++iter;

        } while (std::sqrt(norm_num) / std::sqrt(norm_den) >= 1e-8);

        auto t1 = std::chrono::high_resolution_clock::now();
        double tempo = std::chrono::duration<double>(t1 - t0).count();

        csv << h << "," << M << "," << dim << "," << iter << "," << tempo << "\n";
    }

    csv.close();
    std::cout << "Implementacao 6a concluida.\n";
    return 0;
}