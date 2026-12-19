#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>
#include <omp.h>

using Real = long double;
struct Point { Real x, y; };


bool solve(int d, const Real s[], const Real b[], Real a[]) {
    Real m[4][5] = {};
    for (int i = 0; i <= d; ++i) {
        for (int j = 0; j <= d; ++j)
            m[i][j] = s[i+j];
        m[i][d+1] = b[i];
    }

    for (int k = 0; k <= d; ++k) {
        int pivot = k;
        for (int i = k+1; i <= d; ++i)
            if (std::abs(m[i][k]) > std::abs(m[pivot][k])) pivot = i;
        if (std::abs(m[pivot][k]) <= 64 * std::numeric_limits<Real>::epsilon() * s[0])
            return false;
        std::swap(m[k], m[pivot]);
        for (int i = k+1; i <= d; ++i) {
            Real factor = m[i][k] / m[k][k];
            for (int j = k; j <= d+1; ++j)
                m[i][j] -= factor * m[k][j];
        }
    }
    for (int i = d; i >= 0; --i) {
        Real value = m[i][d+1];
        for (int j = i+1; j <= d; ++j) value -= m[i][j] * a[j];
        a[i] = value / m[i][i];
    }
    return true;
}

int main(int argc, char** argv) {
    int degree = 3, threads = omp_get_max_threads();
    auto integer = [](const char* str, int& v) {
        std::istringstream input(str);
        return (input >> v) && input.eof();
    };
    if (argc > 4 || (argc > 2 && !integer(argv[2], degree)) ||
        (argc > 3 && !integer(argv[3], threads)) ||
        degree < 0 || degree > 3 || threads < 1) {
        std::cerr << "Запуск: ./mnk [файл] [степень 0..3] [число потоков > 0]\n";
        return 1;
    }
    std::ifstream in(argc > 1 ? argv[1] : "data.txt");
    int n;
    if (!(in >> n) || n < 1) {
        std::cerr << "Проверьте файл и количество точек.\n";
        return 1;
    }
    std::vector<Point> points;
    Real lo = 0, hi = 0;
    for (int i = 0; i < n; ++i) {
        Point p;
        if (!(in >> p.x >> p.y) || !std::isfinite(p.x) || !std::isfinite(p.y)) {
            std::cerr << "Ошибка чтения точки " << i+1 << '\n';
            return 1;
        }
        points.push_back(p);
        lo = i == 0 ? p.x : std::min(lo, p.x);
        hi = i == 0 ? p.x : std::max(hi, p.x);
    }

    Real center = lo/2 + hi/2;
    Real scale = hi == lo ? 1 : std::max(hi-center, center-lo);
    Real s[7] = {}, b[4] = {}, a[4] = {};
    int used = 1;
    omp_set_num_threads(threads);
    double start = omp_get_wtime();


    #pragma omp parallel for schedule(static) reduction(+:s[:7],b[:4])
    for (int i = 0; i < n; ++i) {
        if (i == 0) used = omp_get_num_threads();
        Real t = (points[i].x - center) / scale;
        Real power = 1;
        for (int k = 0; k <= 2*degree; ++k) {
            s[k] += power;
            if (k <= degree) b[k] += points[i].y * power;
            power *= t;
        }
    }

    int d = degree;
    while (d > 0 && !solve(d, s, b, a)) --d;
    if (d == 0) a[0] = b[0] / s[0];
    if (d < degree)
        std::cerr << "Система вырождена или плохо обусловлена. Степень снижена до " << d << '\n';

    Real sse = 0;
    #pragma omp parallel for schedule(static) reduction(+:sse)
    for (int i = 0; i < n; ++i) {
        Real t = (points[i].x - center) / scale;
        Real y = a[d];
        for (int j = d-1; j >= 0; --j) y = y*t + a[j];
        Real error = y - points[i].y;
        sse += error * error;
    }
    double elapsed = omp_get_wtime() - start;

    Real c[4] = {a[d]};
    for (int k = d-1; k >= 0; --k) {
        for (int j = d-k; j >= 1; --j)
            c[j] = (c[j-1] - center*c[j]) / scale;
        c[0] = a[k] - center*c[0] / scale;
    }
    std::cout << std::setprecision(12) << "Точек: " << n << ", потоков: " << used
              << "\nP(x) = " << c[0];
    for (int j = 1; j <= d; ++j) {
        std::cout << (c[j] < 0 ? " - " : " + ") << std::abs(c[j]) << "*x";
        if (j > 1) std::cout << '^' << j;
    }
    std::cout << "\nSSE = " << sse << "\nRMSE = " << std::sqrt(sse/n)
              << "\nВремя вычислений (с): " << elapsed << '\n';
}
