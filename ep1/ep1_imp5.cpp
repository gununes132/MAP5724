#define _USE_MATH_DEFINES
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <Eigen/Dense>
#include <iostream>
#include <string>

// Monta a matriz A das implementações anteriores
// tipo = 0: Dirichlet-Dirichlet (Implementações 2 e 3), tamanho m, h = 1/(m+1)
// tipo = 1: Neumann progressiva (ordem 1) - Dirichlet (Implementação 4a), tamanho N, h = 1/N
// tipo = 2: Neumann centrada   (ordem 2) - Dirichlet (Implementação 4b), tamanho N, h = 1/N
Eigen::MatrixXd montar_A_densa(int n, double h, int tipo) {
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);

    // Bloco tridiagonal padrão (igual em todos os casos, exceto a linha 0)
    for (int i = 0; i < n; ++i) {
        A(i, i) = -2.0 / (h * h);
        if (i > 0)     A(i, i - 1) = 1.0 / (h * h);
        if (i < n - 1) A(i, i + 1) = 1.0 / (h * h);
    }

    if (tipo == 1) {
        // linha 0: diferença progressiva, ordem 1: (u1 - u0)/h = sigma
        A(0, 0) = -1.0 / h;
        A(0, 1) =  1.0 / h;
    } else if (tipo == 2) {
        // linha 0: diferença centrada (ponto fantasma), ordem 2
        A(0, 0) = -2.0 / (h * h);
        A(0, 1) =  2.0 / (h * h);
    }
    // tipo == 0: mantém a estrutura padrão (Dirichlet nos dois lados)

    return A;
}

int main() {
    std::ofstream csv("res/imp5.csv");
    csv << "caso,N,h,Norma2_Ainv,NormaInf_Ainv\n";
    csv << std::scientific << std::setprecision(6);

    std::vector<std::pair<int, std::string>> casos = {
        {0, "imp2_imp3"},  // Dirichlet-Dirichlet
        {1, "imp4a"},      // Neumann progressiva - Dirichlet
        {2, "imp4b"}       // Neumann centrada - Dirichlet
    };


    int n_max = 1024;

    for (auto& caso : casos) {
        int tipo = caso.first;
        std::string nome = caso.second;

        for (int n = 2; n <= n_max; n *= 2) {
            double h = (tipo == 0) ? 1.0 / (n + 1) : 1.0 / n;

            Eigen::MatrixXd A = montar_A_densa(n, h, tipo);

            // Norma 2 de A^-1 = 1 / (menor valor singular de A)
            Eigen::BDCSVD<Eigen::MatrixXd> svd(A);
            double sigma_min = svd.singularValues().minCoeff();
            double norma2_Ainv = 1.0 / sigma_min;

            // Norma infinito de A^-1 = maior soma em módulo de linha de A^-1
            Eigen::MatrixXd A_inv = A.inverse();
            double normaInf_Ainv = A_inv.lpNorm<Eigen::Infinity>();

            csv << nome << "," << n << "," << h << ","
                << norma2_Ainv << "," << normaInf_Ainv << "\n";

            std::cout << nome << " n=" << n << " concluido\n";
        }
    }

    csv.close();
    return 0;
}