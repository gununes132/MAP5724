#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <Eigen/Dense>
#include <iostream>

// Solução exata
double u(double x) {
    return std::sin(M_PI * x);
}

// Termo de fonte
double f(double x) {
    return -(M_PI * M_PI) * std::sin(M_PI * x);
}

// Aprox. Centrada de 2 ordem 
double d2_aprox(double u_ant, double u_atual, double u_prox, double h) {
    return (u_ant - 2.0 * u_atual + u_prox) / (h * h);
}


// Estrutura para representar A
struct MatrizTridiagonal {
    std::vector<double> sub;   // Diagonal Inferior (tamanho m-1)
    std::vector<double> diag;  // Diagonal principal (tamanho m)
    std::vector<double> sup;   // Diagonal Superior (tamanho m - 1)
};

// Vetor F
std::vector<double> montar_F(int m, double alpha, double beta, double (*func_f)(double)) {
    double h = 1.0 / (m + 1);
    std::vector<double> F(m);

    for (int i = 0; i < m; ++i) {
        double xi = (i + 1) * h;
        F[i] = func_f(xi);
    }
    // Cond de fronteiras
    F[0]     -= alpha / (h * h); // u(0) = alpha
    F[m - 1] -= beta  / (h * h); // u(1) = beta

    return F;
}

//Matriz A
MatrizTridiagonal montar_A(int m) {
    double h = 1.0 / (m + 1);
    MatrizTridiagonal A;
    A.sub.assign(m - 1, 1.0 / (h * h));
    A.diag.assign(m,   -2.0 / (h * h)); 
    A.sup.assign(m - 1, 1.0 / (h * h));

    return A;
}

// Resolve o sistema linear
std::vector<double> solve_ls(const MatrizTridiagonal& A, const std::vector<double>& F) {
    int m = F.size();

    Eigen::SparseMatrix<double> A_eigen(m, m);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(3 * m);

    for (int i = 0; i < m; ++i) {
        triplets.emplace_back(i, i, A.diag[i]);
        if (i > 0)     triplets.emplace_back(i, i - 1, A.sub[i - 1]);
        if (i < m - 1) triplets.emplace_back(i, i + 1, A.sup[i]);
    }
    A_eigen.setFromTriplets(triplets.begin(), triplets.end());

    Eigen::VectorXd F_eigen = Eigen::Map<const Eigen::VectorXd>(F.data(), m);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    solver.compute(A_eigen);
    Eigen::VectorXd U_eigen = solver.solve(F_eigen);

    return std::vector<double>(U_eigen.data(), U_eigen.data() + m);
}



int main() {
    double beta  = 0.0;

    std::ofstream csv("res/imp3.csv");
    csv << "p,h,Norma_Inf,Norma_1,Norma_2\n";
    csv << std::scientific << std::setprecision(4);

    for (int p = 0; p <= 2; ++p) {
        for (int m = 2; m <= 10e4; m *= 2) {
            double h = 1.0 / (m + 1);
            double alpha = std::pow(h, p); // u(0) = h^p
            std::cout << m << "\n";
            MatrizTridiagonal A = montar_A(m);
            std::vector<double> F = montar_F(m, alpha, beta, f);
            std::vector<double> U = solve_ls(A, F);

            double norm_inf = 0.0;
            double soma_1 = 0.0;
            double soma_2 = 0.0;

            for (int i = 0; i < m; ++i) {
                double erro = std::abs(U[i] - u((i + 1) * h));
                if (erro > norm_inf) {
                    norm_inf = erro;
                }
                soma_1 += erro;
                soma_2 += erro * erro;
            }

            double norm_1 = h * soma_1;
            double norm_2 = std::sqrt(h * soma_2);

            csv << p << "," << h << "," << norm_inf << "," << norm_1 << "," << norm_2 << "\n";
        }
    }

    csv.close();
    return 0;
}