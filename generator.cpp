#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

int main(int argc, char** argv) {
    int n = 1000;
    double noise = 0.5;
    auto read = [](const char* str, auto& v) {
        std::istringstream input(str);
        return (input >> v) && input.eof();
    };
    if (argc > 4 || (argc > 1 && !read(argv[1], n)) ||
        (argc > 2 && !read(argv[2], noise)) || n < 1 ||
        !std::isfinite(noise) || noise < 0) {
        std::cerr << "Запуск: ./generator [число точек > 0] [шум >= 0] [файл]\n";
        return 1;
    }
    const char* file = argc > 3 ? argv[3] : "data.txt";
    std::ofstream out(file);
    if (!out) {
        std::cerr << "Не удалось создать файл.\n";
        return 1;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> random(-1, 1);
    out << n << '\n' << std::setprecision(17);
    for (int i = 0; i < n; ++i) {
        double x = n == 1 ? 0 : -5.0 + 10.0*i/(n-1);
        double y = 2 - 3*x + 0.5*x*x + 0.25*x*x*x + noise*random(rng);
        out << x << ' ' << y << '\n';
    }
    out.close();
    if (!out) {
        std::cerr << "Ошибка записи данных.\n";
        return 1;
    }
    std::cout << "Создан файл " << file << ", точек: " << n << '\n';
}
