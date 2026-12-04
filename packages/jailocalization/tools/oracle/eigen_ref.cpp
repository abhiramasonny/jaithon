// Reference results of the Eigen operations robot_localization uses, built with the exact oracle's
// flags. Each case: int64 kind, ar, ac, bc, then the inputs and the output as row-major doubles.
// kind 0: a*b, 1: c += a*b, 2: c -= a*b, 3: inverse(a), 4: llt(a).matrixL(), 5: a*x (VectorXd).
#include <Eigen/Dense>
#include <cstdint>
#include <cstdio>
#include <random>

using Eigen::MatrixXd;
using Eigen::VectorXd;

static std::mt19937_64 rng(1234);
static double rnd()
{
  double u = std::uniform_real_distribution<double>(-1.0, 1.0)(rng);
  int e = std::uniform_int_distribution<int>(-3, 3)(rng);
  return u * std::pow(10.0, e);
}
static MatrixXd rm(int r, int c)
{
  MatrixXd m(r, c);
  for (int i = 0; i < r; ++i) {for (int j = 0; j < c; ++j) {m(i, j) = rnd();}}
  return m;
}
static void put(std::FILE * f, int64_t v) {std::fwrite(&v, 8, 1, f);}
static void put(std::FILE * f, const MatrixXd & m)
{
  for (int i = 0; i < m.rows(); ++i) {for (int j = 0; j < m.cols(); ++j) {double v = m(i, j); std::fwrite(&v, 8, 1, f);}}
}
static void head(std::FILE * f, int64_t k, int64_t ar, int64_t ac, int64_t bc)
{
  put(f, k); put(f, ar); put(f, ac); put(f, bc);
}

int main(int argc, char ** argv)
{
  std::FILE * f = std::fopen(argv[1], "wb");
  int dims[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15};
  for (int t = 0; t < 3; ++t) {
    for (int ar : dims) {
      for (int ac : dims) {
        for (int bc : dims) {
          if (ar == 1 && ac + ar + bc >= 20) {continue;}
          MatrixXd a = rm(ar, ac), b = rm(ac, bc), c = rm(ar, bc);
          head(f, 0, ar, ac, bc); put(f, a); put(f, b); MatrixXd p = a * b; put(f, p);
          MatrixXd c1 = c; c1.noalias() += a * b;
          head(f, 1, ar, ac, bc); put(f, a); put(f, b); put(f, c); put(f, c1);
          MatrixXd c2 = c; c2.noalias() -= a * b;
          head(f, 2, ar, ac, bc); put(f, a); put(f, b); put(f, c); put(f, c2);
        }
      }
    }
  }
  for (int n = 1; n <= 15; ++n) {
    for (int t = 0; t < 40; ++t) {
      MatrixXd a = rm(n, n);
      if (t % 2) {a = (a * a.transpose()).eval() + MatrixXd::Identity(n, n) * 1e-3;}
      head(f, 3, n, n, n); put(f, a); MatrixXd inv = a.inverse(); put(f, inv);
      MatrixXd s = rm(n, n);
      s = (s * s.transpose()).eval();
      if (t % 5 == 0) {s(n - 1, n - 1) = -1.0;}
      head(f, 4, n, n, n); put(f, s); MatrixXd l = s.llt().matrixL(); put(f, l);
      VectorXd x = rm(n, 1);
      head(f, 5, n, n, 1); put(f, a); put(f, MatrixXd(x)); VectorXd y = a * x; put(f, MatrixXd(y));
    }
  }
  std::fclose(f);
  return 0;
}
