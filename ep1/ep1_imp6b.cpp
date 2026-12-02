#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>

// Contorno g(x,y) do problema (8.1.8) - Exemplo 8.2.17
//   g(0,y) = 0
//   g(1,y) = y
//   g(x,0) = (x-1) sin(x)
//   g(x,1) = x (2 - x)

int main() {
    std::ofstream csv("res/imp6b.csv");
    csv << "h,M,dimensao_matriz,iteracoes,tempo_seg\n";

    std::vector<int> M_vals = {20, 40, 80, 160, 320};

    for (int M : M_vals) {
        double h = 1.0 / M;
        int n = M + 1;                      // pontos por lado (0..M), incluindo contorno
        long N_interior = M - 1;            // pontos interiores por lado
        long dim = N_interior * N_interior; // dimensão do sistema (incógnitas)

        // Gauss-Seidel usa UM ÚNICO vetor: a atualização é feita in-place,
        // reaproveitando dentro da mesma varredura os valores já recalculados
        // (diferença fundamental em relação ao Jacobi do item a, que usava
        // dois vetores u/u_new para nunca misturar iterações).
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

        auto t0 = std::chrono::high_resolution_clock::now();

        do {
            norm_num = 0.0;
            norm_den = 0.0;

            // Standard row ordering: varre i de baixo para cima, j da
            // esquerda para a direita -- exatamente como o Exemplo 8.2.17
            // especifica.
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < M; ++j) {
                    double u_old = u[idx(i, j)];

                    // u[idx(i-1,j)] e u[idx(i,j-1)] já foram atualizados
                    // nesta mesma varredura (Gauss-Seidel); u[idx(i+1,j)]
                    // e u[idx(i,j+1)] ainda são da iteração anterior.
                    double u_novo = 0.25 * ( u[idx(i-1, j)] + u[idx(i+1, j)]
                                            + u[idx(i, j-1)] + u[idx(i, j+1)] );

                    double diff = u_novo - u_old;
                    norm_num += diff * diff;
                    norm_den += u_novo * u_novo;

                    u[idx(i, j)] = u_novo;
                }
            }

            ++iter;

        } while (std::sqrt(norm_num) / std::sqrt(norm_den) >= 1e-8);

        auto t1 = std::chrono::high_resolution_clock::now();
        double tempo = std::chrono::duration<double>(t1 - t0).count();

        csv << h << "," << M << "," << dim << "," << iter << "," << tempo << "\n";
    }

    csv.close();
    std::cout << "Implementacao 6b concluida.\n";
    return 0;
}