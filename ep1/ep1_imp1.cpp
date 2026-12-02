#include <iostream>
#include <fstream>
#include <cmath>
#include <iomanip>

using namespace std;

double u(double x) {
    return sin(x);
}

double du(double x) {
    return cos(x);
}

int main() {
    
    double x = 1.0; 
    double exact = du(x);
    
    double h_vals[] = {1.0e-1, 5.0e-2, 1.0e-2, 5.0e-3, 1.0e-3};
    int n = 5;

    ofstream arquivo("res/imp1.csv");

    // Cabeçalho do CSV
    arquivo << "h,D+u(x),D-u(x),D0u(x),D3u(x)\n";

    arquivo << scientific << setprecision(8);

    for (int i = 0; i < n; i++) {
        double h = h_vals[i];

        // Aprox
        double d_plus = (u(x + h) - u(x)) / h;
        double d_minus = (u(x) - u(x - h)) / h;
        double d_zero = (u(x + h) - u(x - h)) / (2.0 * h);
        double d_3 = (2.0 * u(x + h) + 3.0 * u(x) - 6.0 * u(x - h) + u(x - 2.0 * h)) / (6.0 * h);

        // Erros
        double err_plus = d_plus - exact;
        double err_minus = d_minus - exact;
        double err_zero = d_zero - exact;
        double err_3 = d_3 - exact;

        // Escreve CSV
        arquivo << h << "," 
                << err_plus << "," 
                << err_minus << "," 
                << err_zero << "," 
                << err_3 << "\n";
    }

    arquivo.close();
    cout << "Resultados salvos com sucesso no arquivo 'resultados.csv'." << endl;

    return 0;
}