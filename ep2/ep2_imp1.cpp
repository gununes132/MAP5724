#include <iostream>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <vector>
 
using namespace std;
 
 
const double PI = 3.14159265358979323846;
const double alpha = 1.0;
const double T = 0.5;
 
double u0(double x) {
    return sin(PI * x);
}
 
double exata(double x, double t) {
    return exp(-alpha * PI * PI * t) * sin(PI * x);
}
 
// AU = A * U  (U contém só os nós interiores, U[0..m-1])
void aplicaA(const vector<double>& U, vector<double>& AU, double r) {
    int m = U.size();
    for (int j = 0; j < m; j++) {
        double esq = (j > 0) ? U[j - 1] : 0.0;      // u(0,t) = 0
        double dir = (j < m - 1) ? U[j + 1] : 0.0;  // u(1,t) = 0
        AU[j] = r * (esq - 2.0 * U[j] + dir);
    }
}
 
// Resolve (I - c*A) X = B, com A = r*tridiag(1,-2,1)
// Matriz tridiagonal: diagonal 1 + 2cr, sub/super diagonal -cr (algoritmo de Thomas)
void resolveImplicito(const vector<double>& B, vector<double>& X, double r, double c) {
    int m = B.size();
    double diag = 1.0 + 2.0 * c * r;
    double off = -c * r;
    vector<double> cp(m), dp(m);
 
    cp[0] = off / diag;
    dp[0] = B[0] / diag;
    for (int j = 1; j < m; j++) {
        double den = diag - off * cp[j - 1];
        cp[j] = off / den;
        dp[j] = (B[j] - off * dp[j - 1]) / den;
    }
    X[m - 1] = dp[m - 1];
    for (int j = m - 2; j >= 0; j--) {
        X[j] = dp[j] - cp[j] * X[j + 1];
    }
}
 
// Condição inicial nos nós interiores
vector<double> condInicial(int N) {
    double h = 1.0 / N;
    vector<double> U(N - 1);
    for (int j = 0; j < N - 1; j++) U[j] = u0((j + 1) * h);
    return U;
}
 
// Erro máximo em t = T
double erroMax(const vector<double>& U, int N) {
    double h = 1.0 / N;
    double erro = 0.0;
    for (int j = 0; j < N - 1; j++) {
        double e = fabs(U[j] - exata((j + 1) * h, T));
        if (!(e <= erro)) erro = e;  // propaga nan/inf se o método explodir
    }
    return erro;
}
 
// c.1) Euler explícito:  U^{n+1} = U^n + dt * A U^n
vector<double> eulerExplicito(int N, double dt, int nt) {
    double h = 1.0 / N, r = alpha / (h * h);
    vector<double> U = condInicial(N), AU(N - 1);
    for (int n = 0; n < nt; n++) {
        aplicaA(U, AU, r);
        for (int j = 0; j < N - 1; j++) U[j] += dt * AU[j];
    }
    return U;
}
 
// c.2) Euler implícito:  (I - dt A) U^{n+1} = U^n
vector<double> eulerImplicito(int N, double dt, int nt) {
    double h = 1.0 / N, r = alpha / (h * h);
    vector<double> U = condInicial(N), Unovo(N - 1);
    for (int n = 0; n < nt; n++) {
        resolveImplicito(U, Unovo, r, dt);
        U = Unovo;
    }
    return U;
}
 
// c.5) Adams-Bashforth 2:  U^{n+1} = U^n + dt/2 * (3 A U^n - A U^{n-1})
// Partida: 1 passo de Euler explícito
vector<double> adamsBashforth2(int N, double dt, int nt) {
    double h = 1.0 / N, r = alpha / (h * h);
    vector<double> U = condInicial(N), Fant(N - 1), F(N - 1);
 
    aplicaA(U, Fant, r);
    for (int j = 0; j < N - 1; j++) U[j] += dt * Fant[j];
 
    for (int n = 1; n < nt; n++) {
        aplicaA(U, F, r);
        for (int j = 0; j < N - 1; j++) U[j] += 0.5 * dt * (3.0 * F[j] - Fant[j]);
        Fant = F;
    }
    return U;
}
 
// c.7) BDF2:  (I - (2/3) dt A) U^{n+1} = (4/3) U^n - (1/3) U^{n-1}
// Partida: 1 passo de Euler implícito
vector<double> bdf2(int N, double dt, int nt) {
    double h = 1.0 / N, r = alpha / (h * h);
    vector<double> Uant = condInicial(N), U(N - 1), B(N - 1), Unovo(N - 1);
 
    resolveImplicito(Uant, U, r, dt);
 
    for (int n = 1; n < nt; n++) {
        for (int j = 0; j < N - 1; j++) B[j] = (4.0 / 3.0) * U[j] - (1.0 / 3.0) * Uant[j];
        resolveImplicito(B, Unovo, r, 2.0 * dt / 3.0);
        Uant = U;
        U = Unovo;
    }
    return U;
}
 
int main() {
 
    // ---------------- Experimento 1: h fixo, variando dt ----------------
    int N = 20;
    double h = 1.0 / N;
    double dt_vals[] = {5.0e-4, 6.25e-4, 1.25e-3, 1.4e-3, 5.0e-3, 2.5e-2};
    int n = 6;
 
    ofstream arquivo("res/imp4_dt.csv");
 
    // Cabeçalho do CSV
    arquivo << "dt,EulerExp,EulerImp,AB2,BDF2\n";
    arquivo << scientific << setprecision(8);
 
    cout << "Experimento 1: h = " << h
         << "  (limite Euler exp: dt <= " << h * h / (2.0 * alpha)
         << ", limite AB2: dt <= " << h * h / (4.0 * alpha) << ")" << endl;
 
    for (int i = 0; i < n; i++) {
        int nt = (int) round(T / dt_vals[i]);
        double dt = T / nt;   // ajusta dt para terminar exatamente em T
 
        double err_ee = erroMax(eulerExplicito(N, dt, nt), N);
        double err_ei = erroMax(eulerImplicito(N, dt, nt), N);
        double err_ab = erroMax(adamsBashforth2(N, dt, nt), N);
        double err_bd = erroMax(bdf2(N, dt, nt), N);
 
        arquivo << dt << ","
                << err_ee << ","
                << err_ei << ","
                << err_ab << ","
                << err_bd << "\n";
    }
    arquivo.close();
 
    // ---------- Experimento 2: implícitos com dt = h (variando h) ----------
    int N_vals[] = {10, 20, 40, 80, 160};
    int nN = 5;
 
    arquivo.open("res/imp4_implicitos.csv");
    arquivo << "h,dt,EulerImp,BDF2\n";
    arquivo << scientific << setprecision(8);
 
    for (int i = 0; i < nN; i++) {
        int Ni = N_vals[i];
        double hi = 1.0 / Ni;
        double dt = hi;
        int nt = (int) round(T / dt);
 
        double err_ei = erroMax(eulerImplicito(Ni, dt, nt), Ni);
        double err_bd = erroMax(bdf2(Ni, dt, nt), Ni);
 
        arquivo << hi << "," << dt << "," << err_ei << "," << err_bd << "\n";
    }
    arquivo.close();
 
    // ------- Experimento 3: explícitos com dt = 0.2 h^2 (variando h) -------
    arquivo.open("res/imp4_explicitos.csv");
    arquivo << "h,dt,EulerExp,AB2\n";
    arquivo << scientific << setprecision(8);
 
    for (int i = 0; i < 4; i++) {
        int Ni = N_vals[i];
        double hi = 1.0 / Ni;
        int nt = (int) round(T / (0.2 * hi * hi));
        double dt = T / nt;
 
        double err_ee = erroMax(eulerExplicito(Ni, dt, nt), Ni);
        double err_ab = erroMax(adamsBashforth2(Ni, dt, nt), Ni);
 
        arquivo << hi << "," << dt << "," << err_ee << "," << err_ab << "\n";
    }
    arquivo.close();
 
    // ------------- Perfil da solução em t = T (h = 1/20, dt = 5e-4) -------------
    double dt = 5.0e-4;
    int nt = (int) round(T / dt);
    vector<double> Uee = eulerExplicito(N, dt, nt);
    vector<double> Uei = eulerImplicito(N, dt, nt);
    vector<double> Uab = adamsBashforth2(N, dt, nt);
    vector<double> Ubd = bdf2(N, dt, nt);
 
    arquivo.open("res/imp4_perfil.csv");
    arquivo << "x,Exata,EulerExp,EulerImp,AB2,BDF2\n";
    arquivo << scientific << setprecision(8);
 
    for (int j = 0; j <= N; j++) {
        double x = j * h;
        bool borda = (j == 0 || j == N);
        arquivo << x << ","
                << exata(x, T) << ","
                << (borda ? 0.0 : Uee[j - 1]) << ","
                << (borda ? 0.0 : Uei[j - 1]) << ","
                << (borda ? 0.0 : Uab[j - 1]) << ","
                << (borda ? 0.0 : Ubd[j - 1]) << "\n";
    }
    arquivo.close();
 
    cout << "Resultados salvos com sucesso na pasta 'res/'." << endl;
 
    return 0;
}
 