#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <Eigen/Dense>
#include <iostream>
#include <string>

// Caso A
double f_a(double x) {
    return -(M_PI * M_PI) * std::sin(M_PI * x);
}
double u_a(double x) {
    return std::sin(M_PI * x);
}

// Caso B
double f_b(double x) {
    return -(M_PI * M_PI) * (std::sin(M_PI * x) + 0.25 * std::cos(M_PI * x / 2.0));
}
double u_b(double x) {
    return std::sin(M_PI * x) + std::cos(M_PI * x / 2.0);
}

// Estrutura para representar A
struct MatrizTridiagonal {
    std::vector<double> sub;   
    std::vector<double> diag;  
    std::vector<double> sup;   
};


MatrizTridiagonal montar_A(int N, double h, int scheme) {
    MatrizTridiagonal A;
    A.sub.assign(N - 1, 1.0 / (h * h));
    A.diag.assign(N,   -2.0 / (h * h));
    A.sup.assign(N - 1, 1.0 / (h * h));

    if (scheme == 1) {
        // para frente ordem 1
        A.diag[0] = -1.0 / h;
        A.sup[0]  =  1.0 / h;
    } else {
        // centrada ordem 2
        A.diag[0] = -2.0 / (h * h);
        A.sup[0]  =  2.0 / (h * h);
    }
    return A;
}

std::vector<double> montar_F(int N, double h, double sigma, double beta,
                              int scheme, double (*func_f)(double)) {
    std::vector<double> F(N);
    for (int i = 0; i < N; ++i) {
        double xi = i * h;
        F[i] = func_f(xi);
    }

    if (scheme == 1) {
        F[0] = sigma;                          // (u1-u0)/h = sigma
    } else {
        F[0] = func_f(0.0) + 2.0 * sigma / h;
    }

    F[N - 1] -= beta / (h * h); // u(1) = beta

    return F;
}

std::vector<double> solve_ls(const MatrizTridiagonal& A, const std::vector<double>& F) {
    int N = F.size();
    Eigen::SparseMatrix<double> A_eigen(N, N);
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(3 * N);

    for (int i = 0; i < N; ++i) {
        triplets.emplace_back(i, i, A.diag[i]);
        if (i > 0)     triplets.emplace_back(i, i - 1, A.sub[i - 1]);
        if (i < N - 1) triplets.emplace_back(i, i + 1, A.sup[i]);
    }
    A_eigen.setFromTriplets(triplets.begin(), triplets.end());

    Eigen::VectorXd F_eigen = Eigen::Map<const Eigen::VectorXd>(F.data(), N);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    solver.compute(A_eigen);
    Eigen::VectorXd U_eigen = solver.solve(F_eigen);

    return std::vector<double>(U_eigen.data(), U_eigen.data() + N);
}

void rodar_caso(const std::string& nome_csv,
                double (*func_f)(double), double (*func_u)(double)) {
    double sigma = M_PI;
    double beta  = 0.0;

    std::ofstream csv(nome_csv);
    csv << "scheme,N,h,Norma_Inf,Norma_1,Norma_2\n";
    csv << std::scientific << std::setprecision(6);

    for (int scheme = 1; scheme <= 2; ++scheme) {
        for (int N = 2; N <= 8192; N *= 2) {
            double h = 1.0 / N;

            MatrizTridiagonal A = montar_A(N, h, scheme);
            std::vector<double> F = montar_F(N, h, sigma, beta, scheme, func_f);
            std::vector<double> U = solve_ls(A, F);

            double norm_inf = 0.0;
            double soma_1 = 0.0;
            double soma_2 = 0.0;

            for (int i = 0; i < N; ++i) {
                double erro = std::abs(U[i] - func_u(i * h));
                if (erro > norm_inf) norm_inf = erro;
                soma_1 += erro;
                soma_2 += erro * erro;
            }

            double norm_1 = h * soma_1;
            double norm_2 = std::sqrt(h * soma_2);

            csv << scheme << "," << N << "," << h << ","
                << norm_inf << "," << norm_1 << "," << norm_2 << "\n";
        }
    }
    csv.close();
}

int main() {
    rodar_caso("res/imp4a.csv", f_a, u_a);
    rodar_caso("res/imp4b.csv", f_b, u_b);
    return 0;
}