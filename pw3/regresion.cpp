#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using Data = std::pair<std::vector<double>, std::vector<double>>;

// Параболическое ядро: K(u) = 0.75 * (1 - u^2) при |u| <= 1
double parabolic_kernel(double u) noexcept {
    return std::abs(u) <= 1.0 ? 0.75 * (1.0 - u * u) : 0.0;
}

// Оценка Надарая–Ватсона по обучающей выборке
double nadaraya_watson(std::span<const double> x, std::span<const double> y, double x0, double c) noexcept {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double w = parabolic_kernel((x0 - x[i]) / c);
        num += w * y[i];
        den += w;
    }
    return den != 0.0 ? num / den : 0.0;
}

// Скользящий экзамен (LOO) - только на обучающей выборке
double loo_mse(std::span<const double> x, 
               std::span<const double> y, 
               double c) noexcept {
    double total = 0.0;
    for (std::size_t j = 0; j < x.size(); ++j) {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (i == j) continue;
            const double w = parabolic_kernel((x[j] - x[i]) / c);
            num += w * y[i];
            den += w;
        }
        const double pred = den != 0.0 ? num / den : 0.0;
        total += (pred - y[j]) * (pred - y[j]);
    }
    return total / static_cast<double>(x.size());
}

// MSE на тестовой выборке
double holdout_mse(std::span<const double> tr_x, std::span<const double> tr_y,
                   std::span<const double> te_x, std::span<const double> te_y,
                   double c) noexcept {
    double total = 0.0;
    for (std::size_t j = 0; j < te_x.size(); ++j) {
        const double pred = nadaraya_watson(tr_x, tr_y, te_x[j], c);
        total += (pred - te_y[j]) * (pred - te_y[j]);
    }
    return total / static_cast<double>(te_x.size());
}

// ---------- Данные ----------
Data generate_part1() {
    constexpr std::size_t n = 1000;
    std::mt19937 rng{42};
    std::normal_distribution<double> norm{1.0, 0.05};
    Data data;
    data.first.reserve(n);
    data.second.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (static_cast<double>(i) + 1.0) * 0.1;
        const double y = std::sin(x) + x / 10.0
                       + 50.0 / std::log(x + 10.0) * norm(rng);
        data.first.push_back(x);
        data.second.push_back(y);
    }
    return data;
}

std::optional<Data> read_csv(std::string_view path) {
    std::ifstream in{std::string(path)};
    if (!in) return std::nullopt;
    Data data;
    std::string line;
    std::getline(in, line); // заголовок
    while (std::getline(in, line)) {
        const auto pos = line.find(',');
        if (pos == std::string::npos) continue;
        try {
            data.first.push_back(std::stod(line.substr(0, pos)));
            data.second.push_back(std::stod(line.substr(pos + 1)));
        } catch (...) {}
    }
    return data;
}

// ---------- Train/test split ----------
struct Split {
    Data train;
    Data test;
    std::vector<std::size_t> test_idx; // индексы тестовых точек в исходной выборке
};

Split train_test_split(const Data& data, double test_frac, std::uint32_t seed) {
    const std::size_t n = data.first.size();
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::mt19937 rng{seed};
    std::shuffle(idx.begin(), idx.end(), rng);
    const std::size_t n_test =
        static_cast<std::size_t>(std::llround(static_cast<double>(n) * test_frac));

    Split s;
    s.train.first.reserve(n - n_test);
    s.train.second.reserve(n - n_test);
    s.test.first.reserve(n_test);
    s.test.second.reserve(n_test);
    s.test_idx.reserve(n_test);

    for (std::size_t i = 0; i < n - n_test; ++i) {
        s.train.first.push_back(data.first[idx[i]]);
        s.train.second.push_back(data.second[idx[i]]);
    }
    for (std::size_t i = n - n_test; i < n; ++i) {
        s.test.first.push_back(data.first[idx[i]]);
        s.test.second.push_back(data.second[idx[i]]);
        s.test_idx.push_back(idx[i]);
    }
    return s;
}

// Логарифмическая сетка кандидатов
std::vector<double> logspace(double lo, double hi, int n) {
    std::vector<double> v(static_cast<std::size_t>(n));
    const double a = std::log10(lo), b = std::log10(hi);
    for (int i = 0; i < n; ++i)
        v[static_cast<std::size_t>(i)] = std::pow(10.0, a + (b - a) * i / (n - 1));
    return v;
}

struct Result { double c; double loo; double test; };

// c выбирается по LOO на train, holdout MSE считается один раз - на test
Result find_best(std::span<const double> tr_x, std::span<const double> tr_y,
                 std::span<const double> te_x, std::span<const double> te_y,
                 std::span<const double> candidates,
                 std::string_view loo_csv_path) {
    std::ofstream loo_out{std::string(loo_csv_path)};
    if (!loo_out) {
        std::cerr << "Не удалось открыть " << loo_csv_path << " для записи\n";
    }
    loo_out << "c,loo_mse\n";

    Result best{candidates.front(),
                loo_mse(tr_x, tr_y, candidates.front()),
                holdout_mse(tr_x, tr_y, te_x, te_y, candidates.front())};
    loo_out << candidates.front() << ',' << best.loo << '\n';

    for (double c : candidates | std::views::drop(1)) {
        const double m = loo_mse(tr_x, tr_y, c);
        loo_out << c << ',' << m << '\n';
        if (m < best.loo)
            best = {c, m, holdout_mse(tr_x, tr_y, te_x, te_y, c)};
    }
    return best;
}

// Предсказание для всех исходных точек по модели, обученной только на train.
// Флаг is_test = 1 для test точек.
void save_csv(std::string_view path, const Data& all, const Split& s, double c) {
    std::vector<bool> is_test(all.first.size(), false);
    for (auto i : s.test_idx) is_test[i] = true;

    std::ofstream out{std::string(path)};
    out << "x,y_true,y_pred,is_test\n";
    for (std::size_t i = 0; i < all.first.size(); ++i) {
        const double pred = nadaraya_watson(s.train.first, s.train.second,
                                            all.first[i], c);
        out << all.first[i] << ',' << all.second[i] << ',' << pred
            << ',' << (is_test[i] ? 1 : 0) << '\n';
    }
}

int main() {
    // ---------- Часть 1: синтетика (1000 точек -> 800 train / 200 test) ----------
    const auto data1  = generate_part1();
    const auto split1 = train_test_split(data1, 0.2, /*seed=*/12345u);
    const auto cand1  = logspace(0.05, 5.0, 1000);
    const auto best1  = find_best(split1.train.first, split1.train.second,
                                  split1.test.first,  split1.test.second,
                                  cand1, "pw3/part1_loo.csv");
    std::cout << "=== Part 1 ===\n"
              << "train = " << split1.train.first.size()
              << ", test = " << split1.test.first.size() << '\n'
              << "c* = " << best1.c << '\n'
              << "LOO MSE (train)    = " << best1.loo  << '\n'
              << "Holdout MSE (test) = " << best1.test << '\n';
    save_csv("pw3/part1_predictions.csv", data1, split1, best1.c);

    // ---------- Часть 2: автомобили (50 точек -> 40 train / 10 test) ----------
    if (const auto data2 = read_csv("pw3/cars_data.csv")) {
        const auto split2 = train_test_split(*data2, 0.2, /*seed=*/54321u);
        const auto cand2  = logspace(1'000.0, 100'000.0, 1000);
        const auto best2  = find_best(split2.train.first, split2.train.second,
                                      split2.test.first,  split2.test.second,
                                      cand2, "pw3/part2_loo.csv");
        std::cout << "=== Part 2 ===\n"
                  << "train = " << split2.train.first.size()
                  << ", test = " << split2.test.first.size() << '\n'
                  << "c* = " << best2.c << '\n'
                  << "LOO MSE (train)    = " << best2.loo  << '\n'
                  << "Holdout MSE (test) = " << best2.test << '\n';
        save_csv("pw3/part2_predictions.csv", *data2, split2, best2.c);
    } else {
        std::cerr << "Не удалось прочитать cars_data.csv\n";
    }
    return 0;
}