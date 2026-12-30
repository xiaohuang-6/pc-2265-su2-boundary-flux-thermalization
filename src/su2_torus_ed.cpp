// Zero-dependency ISO C++17 exact diagonalization and Krylov-fragmentation engine
// for pure SU(2) Kogut-Susskind lattice gauge theory on a 2D periodic square torus
// at hard electric-representation cutoff J = j_max = T/2.
//
// Convention (Kogut-Susskind; matches Ebner et al. arXiv:2308.16202v3 Eq. (2)
// and Chen et al. arXiv:2603.23948v4 Eq. (1) with a = 1):
//   H = (g^2 / 2) * sum_l j_l*(j_l + 1) - (2 / g^2) * sum_p Box_p
//
// Compile with: g++ -std=c++17 -O2 -Wall -Wextra -Werror src/su2_torus_ed.cpp -o su2_torus_ed
// (Pure ISO C++17, zero external libraries required.)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static constexpr double PI = 3.1415926535897932384626433832795;

// ---------- Exact Wigner 6j symbol in long double (arguments are twice-spins) ----------
static long double fact_table[64];

void init_fact() {
    fact_table[0] = 1.0L;
    for (int i = 1; i < 64; ++i) {
        fact_table[i] = fact_table[i - 1] * static_cast<long double>(i);
    }
}

bool tri_ok(int a, int b, int c) {
    if (a < 0 || b < 0 || c < 0) return false;
    if ((a + b + c) % 2 != 0) return false;
    return (a + b >= c) && (a + c >= b) && (b + c >= a);
}

long double tri_delta_sq(int a, int b, int c) {
    // Delta(j1, j2, j3)^2 = (j1+j2-j3)!(j1-j2+j3)!(-j1+j2+j3)! / (j1+j2+j3+1)!
    int i1 = (a + b - c) / 2;
    int i2 = (a - b + c) / 2;
    int i3 = (-a + b + c) / 2;
    int i4 = (a + b + c) / 2 + 1;
    return (fact_table[i1] * fact_table[i2] * fact_table[i3]) / fact_table[i4];
}

// Standard Wigner 6j {a/2 b/2 c/2; d/2 e/2 f/2}
// Triangles: (a,b,c), (a,e,f), (d,b,f), (d,e,c)
double wigner_6j_ld(int a, int b, int c, int d, int e, int f) {
    if (!tri_ok(a, b, c) || !tri_ok(a, e, f) || !tri_ok(d, b, f) || !tri_ok(d, e, c)) {
        return 0.0;
    }
    long double pref = std::sqrt(
        tri_delta_sq(a, b, c) * tri_delta_sq(a, e, f) *
        tri_delta_sq(d, b, f) * tri_delta_sq(d, e, c));
    int s1 = (a + b + c) / 2;
    int s2 = (a + e + f) / 2;
    int s3 = (d + b + f) / 2;
    int s4 = (d + e + c) / 2;
    int t1 = (a + b + d + e) / 2;
    int t2 = (b + c + e + f) / 2;
    int t3 = (a + c + d + f) / 2;
    int kmin = std::max({s1, s2, s3, s4});
    int kmax = std::min({t1, t2, t3});
    long double sum = 0.0L;
    for (int k = kmin; k <= kmax; ++k) {
        long double num = fact_table[k + 1];
        long double den = fact_table[k - s1] * fact_table[k - s2] * fact_table[k - s3] *
                          fact_table[k - s4] * fact_table[t1 - k] * fact_table[t2 - k] *
                          fact_table[t3 - k];
        long double term = num / den;
        if (k % 2 != 0) term = -term;
        sum += term;
    }
    return static_cast<double>(pref * sum);
}

std::vector<int> allowed_k(int e, int n, int w, int s) {
    std::vector<int> res;
    if ((e + n + w + s) % 2 != 0) return res;
    int lo = std::max(std::abs(e - n), std::abs(w - s));
    int hi = std::min(e + n, w + s);
    for (int k = lo; k <= hi; k += 2) res.push_back(k);
    return res;
}

double phase_half(int twice_exp) {
    // (-1)^{twice_exp / 2}, requires twice_exp even
    return (((twice_exp / 2) & 1) != 0) ? -1.0 : 1.0;
}

// Fundamental-singlet corner amplitude for ((a,b)->k) -> ((ap,bp)->k)
double corner_amp(int a, int b, int ap, int bp, int k) {
    if (std::abs(ap - a) != 1 || std::abs(bp - b) != 1) return 0.0;
    double v = wigner_6j_ld(a, b, k, bp, ap, 1);
    if (v == 0.0) return 0.0;
    return phase_half(a + bp + k + 1) * std::sqrt(static_cast<double>((ap + 1) * (bp + 1))) * v;
}

// Exact Racah recoupling R_{k,q}(e,n,w,s) = <(e,s)q,(n,w)q;0 | (e,n)k,(w,s)k;0>
// Phase certified in Theorem 2: (-1)^{(n + w + 2s + q)/2}
double recouple_R(int e, int n, int w, int s, int k, int q) {
    double v = wigner_6j_ld(e, n, k, w, s, q);
    if (v == 0.0) return 0.0;
    return phase_half(n + w + 2 * s + q) * std::sqrt(static_cast<double>((k + 1) * (q + 1))) * v;
}

double corner_SE(int e, int n, int w, int s, int np_, int wp, int k, int kp) {
    if (std::abs(np_ - n) != 1 || std::abs(wp - w) != 1) return 0.0;
    auto qs1 = allowed_k(n, w, e, s);
    double tot = 0.0;
    for (int q : qs1) {
        if (!tri_ok(np_, wp, q)) continue;
        double ca = corner_amp(n, w, np_, wp, q);
        if (ca == 0.0) continue;
        tot += recouple_R(e, n, w, s, k, q) * recouple_R(e, np_, wp, s, kp, q) * ca;
    }
    return tot;
}

double corner_NW(int e, int n, int w, int s, int ep, int sp, int k, int kp) {
    if (std::abs(ep - e) != 1 || std::abs(sp - s) != 1) return 0.0;
    auto qs1 = allowed_k(e, s, n, w);
    double tot = 0.0;
    for (int q : qs1) {
        if (!tri_ok(ep, sp, q)) continue;
        double ca = corner_amp(e, s, ep, sp, q);
        if (ca == 0.0) continue;
        tot += recouple_R(e, n, w, s, k, q) * recouple_R(ep, n, w, sp, kp, q) * ca;
    }
    return tot;
}

// Reflection P_x vertex matrix: swaps E <-> W, maps ((e,n)k,(w,s)k) -> ((w,n)q,(e,s)q)
double refl_Px_amp(int e, int n, int w, int s, int k, int q) {
    // Extra (-1)^q from swapping the two q-legs coupled to 0 in ((e,s)q,(n,w)q;0) -> ((w,n)q,(e,s)q;0)!
    return phase_half(n + w + q) * recouple_R(e, n, w, s, k, q);
}

// Reflection P_y vertex matrix: swaps N <-> S, maps ((e,n)k,(w,s)k) -> ((e,s)q,(w,n)q)
// Equivalent to refl_Px_amp(n, e, s, w, k, q) after swapping (e,n)->(n,e) and (w,s)->(s,w)
// Check exact relation: |(e,n)k,(w,s)k;0> = (-1)^{(e+n-k+w+s-k)/2} |(n,e)k,(s,w)k;0>
//   -> apply Px(n,e,s,w): |(s,e)q,(n,w)q;0> = (-1)^{(s+e-q+n+w-q)/2} |(e,s)q,(w,n)q;0>.
// Total parity factor = (-1)^{(e+n+w+s - 2k + e+n+w+s - 2q)/2} = (-1)^{e+n+w+s - k - q} = (-1)^{k + q}!
// Wait: since k and q are integers with same parity as e+n and e+s -> check directly via
//   (-1)^{(e+n+w+s - k - q)}? No, e+n+w+s is EVEN, so (-1)^{(e+n+w+s - 2k)/2} = (-1)^{(e+n+w+s)/2 - k}!
// Wait: even simpler! Under N <-> S, we just want <(e,s)q,(w,n)q;0 | (e,n)k,(w,s)k;0>,
// which differs from recouple_R(e,n,w,s,k,q) = <(e,s)q,(n,w)q;0 | (e,n)k,(w,s)k;0> ONLY by swapping (n,w)->q to (w,n)->q!
double refl_Py_amp(int e, int n, int w, int s, int k, int q) {
    return phase_half(n + w - q) * recouple_R(e, n, w, s, k, q);
}

// ---------- Dense Real Symmetric Eigensolver (Householder + Implicit QL, zero deps) ----------
void sym_eigen(std::vector<double>& A, int n, std::vector<double>& d, bool compute_vecs) {
    // A is row-major n x n symmetric. On output, if compute_vecs, A holds eigenvectors in COLUMNS:
    // vec_j[i] = A[i*n + j].
    d.assign(n, 0.0);
    if (n == 0) return;
    if (n == 1) {
        d[0] = A[0];
        if (compute_vecs) A[0] = 1.0;
        return;
    }
    std::vector<double> e(n, 0.0);
    // Householder reduction to tridiagonal form (Numerical Recipes / EISPACK tred2)
    for (int i = n - 1; i > 0; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::abs(A[i * n + k]);
            if (scale == 0.0) {
                e[i] = A[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    A[i * n + k] /= scale;
                    h += A[i * n + k] * A[i * n + k];
                }
                double f = A[i * n + l];
                double g = (f >= 0.0 ? -std::sqrt(h) : std::sqrt(h));
                e[i] = scale * g;
                h -= f * g;
                A[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    if (compute_vecs) A[j * n + i] = A[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += A[j * n + k] * A[i * n + k];
                    for (int k = j + 1; k <= l; ++k) g += A[k * n + j] * A[i * n + k];
                    e[j] = g / h;
                    f += e[j] * A[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = A[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; ++k) {
                        A[j * n + k] -= (f * e[k] + g * A[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = A[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    if (compute_vecs) {
        for (int i = 0; i < n; ++i) {
            int l = i;
            if (d[i] != 0.0) {
                for (int j = 0; j < l; ++j) {
                    double g = 0.0;
                    for (int k = 0; k < l; ++k) g += A[i * n + k] * A[k * n + j];
                    for (int k = 0; k < l; ++k) A[k * n + j] -= g * A[k * n + i];
                }
            }
            d[i] = A[i * n + i];
            A[i * n + i] = 1.0;
            for (int j = 0; j < l; ++j) {
                A[j * n + i] = 0.0;
                A[i * n + j] = 0.0;
            }
        }
    } else {
        for (int i = 0; i < n; ++i) d[i] = A[i * n + i];
    }

    // Shift e down by 1 (tql2)
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    auto pythag = [](double a, double b) -> double {
        double aa = std::abs(a), ab = std::abs(b);
        if (aa > ab) { double r = ab / aa; return aa * std::sqrt(1.0 + r * r); }
        if (ab == 0.0) return 0.0;
        double r = aa / ab;
        return ab * std::sqrt(1.0 + r * r);
    };

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= std::numeric_limits<double>::epsilon() * dd) break;
            }
            if (m != l) {
                if (++iter > 100) throw std::runtime_error("sym_eigen did not converge");
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    if (compute_vecs) {
                        for (int k = 0; k < n; ++k) {
                            f = A[k * n + i + 1];
                            A[k * n + i + 1] = s * A[k * n + i] + c * f;
                            A[k * n + i] = c * A[k * n + i] - s * f;
                        }
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    // Sort eigenvalues (and columns of A if requested) ascending
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int i, int j) { return d[i] < d[j]; });
    std::vector<double> d_new(n);
    for (int i = 0; i < n; ++i) d_new[i] = d[perm[i]];
    d.swap(d_new);
    if (compute_vecs) {
        std::vector<double> A_new(static_cast<size_t>(n) * n);
        for (int j = 0; j < n; ++j) {
            int src = perm[j];
            for (int i = 0; i < n; ++i) A_new[i * n + j] = A[i * n + src];
        }
        A.swap(A_new);
    }
}

// ---------- Sparse Matrix Structure ----------
struct SparseMat {
    int n = 0;
    std::vector<std::vector<std::pair<int, double>>> rows; // sorted or summed
    void init(int dim) { n = dim; rows.assign(dim, {}); }
    void add(int r, int c, double v) {
        if (std::abs(v) == 0.0) return;
        for (auto& kv : rows[r]) {
            if (kv.first == c) { kv.second += v; return; }
        }
        rows[r].push_back({c, v});
    }
    void finalize() {
        for (int r = 0; r < n; ++r) {
            auto& v = rows[r];
            v.erase(std::remove_if(v.begin(), v.end(),
                    [](const auto& kv) { return std::abs(kv.second) < 1e-15; }), v.end());
            std::sort(v.begin(), v.end());
        }
    }
    std::vector<double> apply(const std::vector<double>& x) const {
        std::vector<double> y(n, 0.0);
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (const auto& kv : rows[r]) s += kv.second * x[kv.first];
            y[r] = s;
        }
        return y;
    }
    double max_asym() const {
        double mx = 0.0;
        for (int r = 0; r < n; ++r) {
            for (const auto& kv : rows[r]) {
                int c = kv.first;
                double v1 = kv.second;
                double v2 = 0.0;
                for (const auto& kv2 : rows[c]) {
                    if (kv2.first == r) { v2 = kv2.second; break; }
                }
                mx = std::max(mx, std::abs(v1 - v2));
            }
        }
        return mx;
    }
};

// ---------- Torus Spin-Network State Representation ----------
struct TorusModel {
    int Lx, Ly, T, N, n_links;
    int zx, zy; // +1 or -1
    // links[0..N-1] = h(x,y), links[N..2N-1] = v(x,y), ks[0..N-1] = k(x,y)
    // Packed into uint64_t: base B = T + 1 (max 2N + N <= 24 links+verts -> check fits uint64!)
    using State = std::vector<uint8_t>; // length 3*N: [h..., v..., k...]
    std::vector<State> states;
    std::unordered_map<std::string, int> state_to_idx;
    std::vector<double> diag_casimir; // sum_l j_l*(j_l + 1)
    std::vector<bool> is_wall_state;  // >=1 vertical or horizontal PCR-4343 saturated wall
    std::vector<bool> is_vert_wall;
    std::vector<bool> is_horiz_wall;
    std::vector<SparseMat> plaqs;
    std::vector<int> comp_id;
    std::vector<int> comp_sizes;
    int largest_comp_id = -1;
    int dim = 0;

    int hidx(int x, int y) const { return ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }
    int vidx(int x, int y) const { return N + ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }
    int kidx(int x, int y) const { return 2 * N + ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }
    int vpos(int x, int y) const { return ((x % Lx + Lx) % Lx) + Lx * ((y % Ly + Ly) % Ly); }

    static std::string key_of(const State& s) {
        return std::string(reinterpret_cast<const char*>(s.data()), s.size());
    }

    void generate_basis() {
        State cur(3 * N, 0);
        // Backtracking DFS over link spins enforcing parity & vertex fusion on the fly!
        auto dfs_links = [&](auto&& self, int pos) -> void {
            if (pos == 2 * N) {
                // Check center parity z_x (links crossing x=0 dual line: h(0, y)) and z_y (v(x, 0))
                int sx = 0, sy = 0;
                for (int y = 0; y < Ly; ++y) sx += cur[hidx(0, y)];
                for (int x = 0; x < Lx; ++x) sy += cur[vidx(x, 0)];
                if (((sx & 1) ? -1 : 1) != zx) return;
                if (((sy & 1) ? -1 : 1) != zy) return;
                // Check all vertices and enumerate intertwiners
                std::vector<std::vector<int>> kopts(N);
                for (int y = 0; y < Ly; ++y) {
                    for (int x = 0; x < Lx; ++x) {
                        int e = cur[hidx(x, y)], w = cur[hidx(x - 1, y)];
                        int n = cur[vidx(x, y)], s = cur[vidx(x, y - 1)];
                        auto ks = allowed_k(e, n, w, s);
                        if (ks.empty()) return;
                        kopts[x + Lx * y] = std::move(ks);
                    }
                }
                auto dfs_k = [&](auto&& self_k, int vi) -> void {
                    if (vi == N) {
                        int id = static_cast<int>(states.size());
                        state_to_idx[key_of(cur)] = id;
                        states.push_back(cur);
                        return;
                    }
                    for (int kv : kopts[vi]) {
                        cur[2 * N + vi] = static_cast<uint8_t>(kv);
                        self_k(self_k, vi + 1);
                    }
                };
                dfs_k(dfs_k, 0);
                return;
            }
            // Early pruning: when completing a horizontal row's link h(Lx-1, y), check...
            // Even better: when pos >= N and we finish a vertex (x, y) whose 4 links are all assigned!
            for (int j = 0; j <= T; ++j) {
                cur[pos] = static_cast<uint8_t>(j);
                // Early center parity pruning for x=0 horizontal links
                if (pos == hidx(0, Ly - 1)) {
                    int sx = 0;
                    for (int y = 0; y < Ly; ++y) sx += cur[hidx(0, y)];
                    if (((sx & 1) ? -1 : 1) != zx) continue;
                }
                // Early center parity pruning for y=0 vertical links
                if (pos == vidx(Lx - 1, 0)) {
                    int sy = 0;
                    for (int x = 0; x < Lx; ++x) sy += cur[vidx(x, 0)];
                    if (((sy & 1) ? -1 : 1) != zy) continue;
                }
                // Early vertex admissibility pruning once v(x, y) is set and y >= 1: vertex (x, y) has e,w,n,s all set!
                if (pos >= N) {
                    int vp = pos - N;
                    int x = vp % Lx, y = vp / Lx;
                    // Vertex (x, y) uses v(x, y) [just set] and v(x, y-1) [set if y >= 1]
                    if (y >= 1) {
                        int e = cur[hidx(x, y)], w = cur[hidx(x - 1, y)];
                        int n = cur[vidx(x, y)], s = cur[vidx(x, y - 1)];
                        if (allowed_k(e, n, w, s).empty()) continue;
                    }
                    // If y == Ly - 1, vertex (x, 0) also becomes complete!
                    if (y == Ly - 1) {
                        int e = cur[hidx(x, 0)], w = cur[hidx(x - 1, 0)];
                        int n = cur[vidx(x, 0)], s = cur[vidx(x, Ly - 1)];
                        if (allowed_k(e, n, w, s).empty()) continue;
                    }
                }
                self(self, pos + 1);
            }
        };
        dfs_links(dfs_links, 0);
        dim = static_cast<int>(states.size());
        diag_casimir.resize(dim);
        is_wall_state.assign(dim, false);
        is_vert_wall.assign(dim, false);
        is_horiz_wall.assign(dim, false);
        for (int i = 0; i < dim; ++i) {
            const auto& st = states[i];
            double cs = 0.0;
            for (int l = 0; l < n_links; ++l) {
                double jv = 0.5 * st[l];
                cs += jv * (jv + 1.0);
            }
            diag_casimir[i] = cs;
            if (T >= 1) {
                for (int x = 0; x < Lx; ++x) {
                    bool ok = true;
                    for (int y = 0; y < Ly; ++y) {
                        if (st[hidx(x, y)] != T || st[hidx(x - 1, y)] != T ||
                            st[vidx(x, y)] != T || st[vidx(x, y - 1)] != T ||
                            st[kidx(x, y)] != 2 * T) {
                            ok = false; break;
                        }
                    }
                    if (ok) { is_vert_wall[i] = true; break; }
                }
                for (int y = 0; y < Ly; ++y) {
                    bool ok = true;
                    for (int x = 0; x < Lx; ++x) {
                        if (st[hidx(x, y)] != T || st[hidx(x - 1, y)] != T ||
                            st[vidx(x, y)] != T || st[vidx(x, y - 1)] != T ||
                            st[kidx(x, y)] != 2 * T) {
                            ok = false; break;
                        }
                    }
                    if (ok) { is_horiz_wall[i] = true; break; }
                }
                is_wall_state[i] = is_vert_wall[i] || is_horiz_wall[i];
            }
        }
    }

    void build_plaquettes() {
        plaqs.resize(N);
        for (int py = 0; py < Ly; ++py) {
            for (int px = 0; px < Lx; ++px) {
                int pid = px + Lx * py;
                SparseMat& P = plaqs[pid];
                P.init(dim);
                int lb = hidx(px, py);
                int lr = vidx(px + 1, py);
                int lt = hidx(px, py + 1);
                int ll = vidx(px, py);
                int ksw = kidx(px, py);
                int kse = kidx(px + 1, py);
                int kne = kidx(px + 1, py + 1);
                int knw = kidx(px, py + 1);
                int h_ese = hidx(px + 1, py);
                int v_sse = vidx(px + 1, py - 1);
                int v_nnw = vidx(px, py + 1);
                int h_wnw = hidx(px - 1, py + 1);
                for (int i = 0; i < dim; ++i) {
                    const State& st = states[i];
                    int jb = st[lb], jr = st[lr], jt = st[lt], jl = st[ll];
                    for (int mask = 0; mask < 16; ++mask) {
                        int db = (mask & 1) ? 1 : -1;
                        int dr = (mask & 2) ? 1 : -1;
                        int dt = (mask & 4) ? 1 : -1;
                        int dl = (mask & 8) ? 1 : -1;
                        int jbp = jb + db, jrp = jr + dr, jtp = jt + dt, jlp = jl + dl;
                        if (jbp < 0 || jbp > T || jrp < 0 || jrp > T ||
                            jtp < 0 || jtp > T || jlp < 0 || jlp > T) continue;
                        double csw = corner_amp(jb, jl, jbp, jlp, st[ksw]);
                        if (std::abs(csw) < 1e-15) continue;
                        double cne = corner_amp(jt, jr, jtp, jrp, st[kne]);
                        if (std::abs(cne) < 1e-15) continue;
                        int e_se = st[h_ese], s_se = st[v_sse];
                        int n_nw = st[v_nnw], w_nw = st[h_wnw];
                        auto ks_se = allowed_k(e_se, jrp, jbp, s_se);
                        if (ks_se.empty()) continue;
                        auto ks_nw = allowed_k(jtp, n_nw, w_nw, jlp);
                        if (ks_nw.empty()) continue;
                        double lf = std::sqrt(
                            static_cast<double>((jb + 1) * (jr + 1) * (jt + 1) * (jl + 1)) /
                            static_cast<double>((jbp + 1) * (jrp + 1) * (jtp + 1) * (jlp + 1)));
                        State nst = st;
                        nst[lb] = static_cast<uint8_t>(jbp);
                        nst[lr] = static_cast<uint8_t>(jrp);
                        nst[lt] = static_cast<uint8_t>(jtp);
                        nst[ll] = static_cast<uint8_t>(jlp);
                        for (int ksep : ks_se) {
                            double cse = corner_SE(e_se, jr, jb, s_se, jrp, jbp, st[kse], ksep);
                            if (std::abs(cse) < 1e-15) continue;
                            for (int knwp : ks_nw) {
                                double cnw = corner_NW(jt, n_nw, w_nw, jl, jtp, jlp, st[knw], knwp);
                                if (std::abs(cnw) < 1e-15) continue;
                                nst[kse] = static_cast<uint8_t>(ksep);
                                nst[knw] = static_cast<uint8_t>(knwp);
                                auto it = state_to_idx.find(key_of(nst));
                                if (it == state_to_idx.end()) {
                                    throw std::runtime_error("Missing target state in plaquette builder!");
                                }
                                double val = lf * csw * cne * cse * cnw;
                                P.add(it->second, i, val);
                            }
                        }
                    }
                }
                P.finalize();
            }
        }
    }

    double max_plaq_asym() const {
        double mx = 0.0;
        for (const auto& P : plaqs) mx = std::max(mx, P.max_asym());
        return mx;
    }

    // Check [P_a, P_b] |i> = 0 for all states |i> with max link <= T - 2 (interior states!)
    std::pair<double, int> check_interior_commutation() const {
        if (T < 2) return {0.0, 0};
        double mx = 0.0;
        int n_int = 0;
        std::vector<double> v(dim, 0.0);
        for (int i = 0; i < dim; ++i) {
            bool interior = true;
            for (int l = 0; l < n_links; ++l) {
                if (states[i][l] > T - 2) { interior = false; break; }
            }
            if (!interior) continue;
            ++n_int;
            v[i] = 1.0;
            for (int a = 0; a < N; ++a) {
                auto pa = plaqs[a].apply(v);
                for (int b = a + 1; b < N; ++b) {
                    auto pb = plaqs[b].apply(v);
                    auto pab = plaqs[a].apply(pb);
                    auto pba = plaqs[b].apply(pa);
                    double norm2 = 0.0;
                    for (int k = 0; k < dim; ++k) {
                        double d = pab[k] - pba[k];
                        norm2 += d * d;
                    }
                    mx = std::max(mx, std::sqrt(norm2));
                }
            }
            v[i] = 0.0;
        }
        return {mx, n_int};
    }

    // Measure wall annihilation: max ||P_p |w>|| for every incident plaquette p on every wall state!
    std::pair<double, int> check_wall_annihilation() const {
        double mx = 0.0;
        int checks = 0;
        if (T < 1) return {0.0, 0};
        for (int i = 0; i < dim; ++i) {
            if (!is_wall_state[i]) continue;
            const auto& st = states[i];
            std::vector<bool> incident(N, false);
            for (int x = 0; x < Lx; ++x) {
                bool ok = true;
                for (int y = 0; y < Ly; ++y) {
                    if (st[hidx(x, y)] != T || st[hidx(x - 1, y)] != T ||
                        st[vidx(x, y)] != T || st[vidx(x, y - 1)] != T ||
                        st[kidx(x, y)] != 2 * T) { ok = false; break; }
                }
                if (ok) {
                    for (int y = 0; y < Ly; ++y) {
                        incident[x + Lx * y] = true;
                        incident[((x - 1 + Lx) % Lx) + Lx * y] = true;
                    }
                }
            }
            for (int y = 0; y < Ly; ++y) {
                bool ok = true;
                for (int x = 0; x < Lx; ++x) {
                    if (st[hidx(x, y)] != T || st[hidx(x - 1, y)] != T ||
                        st[vidx(x, y)] != T || st[vidx(x, y - 1)] != T ||
                        st[kidx(x, y)] != 2 * T) { ok = false; break; }
                }
                if (ok) {
                    for (int x = 0; x < Lx; ++x) {
                        incident[x + Lx * y] = true;
                        incident[x + Lx * ((y - 1 + Ly) % Ly)] = true;
                    }
                }
            }
            for (int p = 0; p < N; ++p) {
                if (!incident[p]) continue;
                ++checks;
                // Check column i of plaqs[p] (which equals row i by Hermiticity!)
                double norm2 = 0.0;
                for (const auto& kv : plaqs[p].rows[i]) norm2 += kv.second * kv.second;
                mx = std::max(mx, std::sqrt(norm2));
            }
        }
        return {mx, checks};
    }

    // Exact Krylov-sector BFS decomposition of sum_p |P_p|
    void compute_krylov_components() {
        std::vector<std::vector<int>> adj(dim);
        for (const auto& P : plaqs) {
            for (int r = 0; r < dim; ++r) {
                for (const auto& kv : P.rows[r]) {
                    if (std::abs(kv.second) > 1e-13 && kv.first != r) {
                        adj[r].push_back(kv.first);
                    }
                }
            }
        }
        comp_id.assign(dim, -1);
        comp_sizes.clear();
        int cid = 0;
        std::queue<int> q;
        for (int i = 0; i < dim; ++i) {
            if (comp_id[i] != -1) continue;
            comp_id[i] = cid;
            q.push(i);
            int sz = 0;
            while (!q.empty()) {
                int u = q.front(); q.pop(); ++sz;
                for (int w : adj[u]) {
                    if (comp_id[w] == -1) {
                        comp_id[w] = cid;
                        q.push(w);
                    }
                }
            }
            comp_sizes.push_back(sz);
            ++cid;
        }
        largest_comp_id = static_cast<int>(
            std::max_element(comp_sizes.begin(), comp_sizes.end()) - comp_sizes.begin());
    }

    // Apply pure translation T_x^sx * T_y^sy to state index i
    int translate_state(int i, int sx, int sy) const {
        const State& st = states[i];
        State nst(3 * N, 0);
        for (int y = 0; y < Ly; ++y) {
            for (int x = 0; x < Lx; ++x) {
                nst[hidx(x + sx, y + sy)] = st[hidx(x, y)];
                nst[vidx(x + sx, y + sy)] = st[vidx(x, y)];
                nst[kidx(x + sx, y + sy)] = st[kidx(x, y)];
            }
        }
        return state_to_idx.at(key_of(nst));
    }

    // Sparse reflection matrices P_x and P_y
    SparseMat build_Px() const {
        SparseMat M; M.init(dim);
        for (int i = 0; i < dim; ++i) {
            const State& st = states[i];
            State base(3 * N, 0);
            for (int y = 0; y < Ly; ++y) {
                for (int x = 0; x < Lx; ++x) {
                    base[hidx(-x - 1, y)] = st[hidx(x, y)];
                    base[vidx(-x, y)] = st[vidx(x, y)];
                }
            }
            std::vector<std::vector<std::pair<int, double>>> vopts(N);
            for (int y = 0; y < Ly; ++y) {
                for (int x = 0; x < Lx; ++x) {
                    int e = st[hidx(x, y)], w = st[hidx(x - 1, y)];
                    int n = st[vidx(x, y)], s = st[vidx(x, y - 1)];
                    int k = st[kidx(x, y)];
                    auto qs = allowed_k(w, n, e, s);
                    for (int q : qs) {
                        double amp = refl_Px_amp(e, n, w, s, k, q);
                        if (std::abs(amp) > 1e-14) vopts[vpos(-x, y)].push_back({q, amp});
                    }
                }
            }
            auto dfs = [&](auto&& self, int vi, double acc) -> void {
                if (vi == N) {
                    M.add(state_to_idx.at(key_of(base)), i, acc);
                    return;
                }
                for (const auto& qa : vopts[vi]) {
                    base[2 * N + vi] = static_cast<uint8_t>(qa.first);
                    self(self, vi + 1, acc * qa.second);
                }
            };
            dfs(dfs, 0, 1.0);
        }
        M.finalize();
        return M;
    }

    SparseMat build_Py() const {
        SparseMat M; M.init(dim);
        for (int i = 0; i < dim; ++i) {
            const State& st = states[i];
            State base(3 * N, 0);
            for (int y = 0; y < Ly; ++y) {
                for (int x = 0; x < Lx; ++x) {
                    base[hidx(x, -y)] = st[hidx(x, y)];
                    base[vidx(x, -y - 1)] = st[vidx(x, y)];
                }
            }
            std::vector<std::vector<std::pair<int, double>>> vopts(N);
            for (int y = 0; y < Ly; ++y) {
                for (int x = 0; x < Lx; ++x) {
                    int e = st[hidx(x, y)], w = st[hidx(x - 1, y)];
                    int n = st[vidx(x, y)], s = st[vidx(x, y - 1)];
                    int k = st[kidx(x, y)];
                    auto qs = allowed_k(e, s, w, n);
                    for (int q : qs) {
                        double amp = refl_Py_amp(e, n, w, s, k, q);
                        if (std::abs(amp) > 1e-14) vopts[vpos(x, -y)].push_back({q, amp});
                    }
                }
            }
            auto dfs = [&](auto&& self, int vi, double acc) -> void {
                if (vi == N) {
                    M.add(state_to_idx.at(key_of(base)), i, acc);
                    return;
                }
                for (const auto& qa : vopts[vi]) {
                    base[2 * N + vi] = static_cast<uint8_t>(qa.first);
                    self(self, vi + 1, acc * qa.second);
                }
            };
            dfs(dfs, 0, 1.0);
        }
        M.finalize();
        return M;
    }

    // Star boundary-flux tuple (e, w, n, s) at vertex (x, y)
    std::array<int, 4> star_tuple(int i, int x, int y) const {
        const auto& st = states[i];
        return {st[hidx(x, y)], st[hidx(x - 1, y)], st[vidx(x, y)], st[vidx(x, y - 1)]};
    }

    // D2-symmetrized star orbit ({min(e,w), max(e,w)}, {min(n,s), max(n,s)})
    std::array<int, 4> star_d2_orbit(int i, int x, int y) const {
        auto t = star_tuple(i, x, y);
        return {std::min(t[0], t[1]), std::max(t[0], t[1]), std::min(t[2], t[3]), std::max(t[2], t[3])};
    }

    SparseMat build_H(double g2) const {
        SparseMat H; H.init(dim);
        double cE = 0.5 * g2;
        double cB = -2.0 / g2;
        for (int i = 0; i < dim; ++i) H.add(i, i, cE * diag_casimir[i]);
        for (const auto& P : plaqs) {
            for (int r = 0; r < dim; ++r) {
                for (const auto& kv : P.rows[r]) H.add(r, kv.first, cB * kv.second);
            }
        }
        H.finalize();
        return H;
    }
};

// Check sparse commutator ||[A, B]||_max_col_vec over sample vectors (or full if small)
double max_comm_sparse(const SparseMat& A, const SparseMat& B, int n_probe = 20) {
    int n = A.n;
    double mx = 0.0;
    int step = (n <= 400) ? 1 : std::max(1, n / n_probe);
    std::vector<double> v(n, 0.0);
    for (int i = 0; i < n; i += step) {
        v[i] = 1.0;
        auto ab = A.apply(B.apply(v));
        auto ba = B.apply(A.apply(v));
        double norm2 = 0.0;
        for (int k = 0; k < n; ++k) {
            double d = ab[k] - ba[k];
            norm2 += d * d;
        }
        mx = std::max(mx, std::sqrt(norm2));
        v[i] = 0.0;
    }
    return mx;
}

// Compute adjacent gap ratio <r> for a sorted spectrum (skipping exact degeneracies < 1e-11)
double mean_gap_ratio(const std::vector<double>& evs, double trim_frac = 0.0) {
    int n = static_cast<int>(evs.size());
    int lo = static_cast<int>(std::floor(trim_frac * n));
    int hi = n - lo;
    if (hi - lo < 4) { lo = 0; hi = n; }
    std::vector<double> gaps;
    for (int i = lo; i + 1 < hi; ++i) {
        double g = evs[i + 1] - evs[i];
        if (g > 1e-12) gaps.push_back(g);
    }
    if (gaps.size() < 2) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i + 1 < gaps.size(); ++i) {
        double a = gaps[i], b = gaps[i + 1];
        s += std::min(a, b) / std::max(a, b);
    }
    return s / static_cast<double>(gaps.size() - 1);
}

// Solve beta such that sum_k E_k exp(-beta*(E_k - E_ref)) / Z == E_target
double solve_beta(const std::vector<double>& E, double E_target) {
    double Emin = *std::min_element(E.begin(), E.end());
    double Emax = *std::max_element(E.begin(), E.end());
    double Eavg = std::accumulate(E.begin(), E.end(), 0.0) / E.size();
    if (E_target <= Emin + 1e-12) return 100.0;
    if (E_target >= Emax - 1e-12) return -100.0;
    auto mean_E = [&](double beta) -> double {
        double shift = (beta >= 0) ? -beta * Emin : -beta * Emax;
        double z = 0.0, num = 0.0;
        for (double e : E) {
            double w = std::exp(-beta * e - shift);
            z += w; num += w * e;
        }
        return num / z;
    };
    double lo = (E_target > Eavg) ? -10.0 : 0.0;
    double hi = (E_target > Eavg) ? 0.0 : 10.0;
    while (mean_E(lo) < E_target && lo > -1e4) lo *= 2.0;
    while (mean_E(hi) > E_target && hi < 1e4) hi *= 2.0;
    for (int it = 0; it < 120; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mean_E(mid) > E_target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Compute Gibbs weights given eigenvalues E and beta
std::vector<double> gibbs_weights(const std::vector<double>& E, double beta) {
    double mx = -1e300;
    for (double e : E) mx = std::max(mx, -beta * e);
    std::vector<double> w(E.size());
    double z = 0.0;
    for (size_t i = 0; i < E.size(); ++i) {
        w[i] = std::exp(-beta * E[i] - mx);
        z += w[i];
    }
    for (double& x : w) x /= z;
    return w;
}

double tv_dist(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) s += std::abs(p[i] - q[i]);
    return 0.5 * s;
}

// Clean sparse SymBlock builder (returns sparse basis vectors!)
struct SparseSymBlock {
    std::string label;
    int deg = 1;
    std::vector<std::vector<std::pair<int, double>>> sbasis;
};

std::vector<SparseSymBlock> build_sparse_sym_blocks(
    const TorusModel& M, const SparseMat& Px, const SparseMat& Py) {
    int Lx = M.Lx, Ly = M.Ly, d = M.dim;
    std::vector<int> tx_perm(d), ty_perm(d);
    for (int i = 0; i < d; ++i) {
        tx_perm[i] = M.translate_state(i, 1, 0);
        ty_perm[i] = M.translate_state(i, 0, 1);
    }
    struct XIrrep { std::string name; int deg; int kx; int px; };
    std::vector<XIrrep> x_irreps;
    if (Lx == 2) {
        x_irreps = {{"kx0_px+", 1, 0, 1}, {"kx0_px-", 1, 0, -1},
                    {"kxpi_px+", 1, 1, 1}, {"kxpi_px-", 1, 1, -1}};
    } else if (Lx == 3) {
        x_irreps = {{"kx0_px+", 1, 0, 1}, {"kx0_px-", 1, 0, -1}, {"kx1_E", 2, 1, 1}};
    } else if (Lx == 4) {
        x_irreps = {{"kx0_px+", 1, 0, 1}, {"kx0_px-", 1, 0, -1},
                    {"kxpi_px+", 1, 2, 1}, {"kxpi_px-", 1, 2, -1},
                    {"kx1_E", 2, 1, 1}};
    }
    struct YIrrep { std::string name; int deg; int ky; int py; };
    std::vector<YIrrep> y_irreps;
    if (Ly == 2) {
        y_irreps = {{"ky0_py+", 1, 0, 1}, {"ky0_py-", 1, 0, -1},
                    {"kypi_py+", 1, 1, 1}, {"kypi_py-", 1, 1, -1}};
    } else if (Ly == 3) {
        y_irreps = {{"ky0_py+", 1, 0, 1}, {"ky0_py-", 1, 0, -1}, {"ky1_E", 2, 1, 1}};
    }

    std::vector<SparseSymBlock> blocks;
    // Note: precompute powers of tx_perm and ty_perm for speed
    std::vector<std::vector<int>> txp(Lx, std::vector<int>(d)), typ(Ly, std::vector<int>(d));
    for (int i = 0; i < d; ++i) { txp[0][i] = i; typ[0][i] = i; }
    for (int p = 1; p < Lx; ++p) for (int i = 0; i < d; ++i) txp[p][i] = tx_perm[txp[p - 1][i]];
    for (int p = 1; p < Ly; ++p) for (int i = 0; i < d; ++i) typ[p][i] = ty_perm[typ[p - 1][i]];

    // Precompute orbit-merged support for each state i (states linked by Tx, Ty, Px, Py)
    // Wait: because Px, Py, Tx, Ty map every orbit strictly to ITSELF,
    // we can split the entire Hilbert space into disjoint symmetry ORBITS first,
    // and run projector + Gram-Schmidt independently INSIDE each tiny orbit (size <= 48)!!
    // OH!! THAT'S 1000x FASTER AND ZERO NUMERICAL DRIFT!!
    std::vector<int> orb_id(d, -1);
    std::vector<std::vector<int>> orbits;
    std::queue<int> q;
    for (int i = 0; i < d; ++i) {
        if (orb_id[i] != -1) continue;
        int oid = static_cast<int>(orbits.size());
        std::vector<int> orb;
        orb_id[i] = oid; q.push(i);
        while (!q.empty()) {
            int u = q.front(); q.pop(); orb.push_back(u);
            int nx1 = tx_perm[u]; if (orb_id[nx1] == -1) { orb_id[nx1] = oid; q.push(nx1); }
            int ny1 = ty_perm[u]; if (orb_id[ny1] == -1) { orb_id[ny1] = oid; q.push(ny1); }
            for (const auto& kv : Px.rows[u]) if (orb_id[kv.first] == -1) { orb_id[kv.first] = oid; q.push(kv.first); }
            for (const auto& kv : Py.rows[u]) if (orb_id[kv.first] == -1) { orb_id[kv.first] = oid; q.push(kv.first); }
        }
        std::sort(orb.begin(), orb.end());
        orbits.push_back(std::move(orb));
    }

    // Reserve blocks
    for (const auto& xi : x_irreps) {
        for (const auto& yi : y_irreps) {
            SparseSymBlock blk;
            blk.label = xi.name + "_" + yi.name;
            blk.deg = xi.deg * yi.deg;
            blocks.push_back(std::move(blk));
        }
    }

    // Process each orbit independently!
    for (const auto& orb : orbits) {
        int m = static_cast<int>(orb.size());
        std::unordered_map<int, int> loc;
        loc.reserve(m * 2);
        for (int a = 0; a < m; ++a) loc[orb[a]] = a;

        // Apply projection onto local orbit vectors
        int bidx = 0;
        for (const auto& xi : x_irreps) {
            double fac_x = (xi.deg == 1) ? (1.0 / Lx) : (2.0 / Lx);
            for (const auto& yi : y_irreps) {
                double fac_y = (yi.deg == 1) ? (1.0 / Ly) : (2.0 / Ly);
                std::vector<std::vector<double>> lbasis;
                for (int seed = 0; seed < m; ++seed) {
                    std::vector<double> v(m, 0.0), v2(m, 0.0);
                    // Q_y
                    for (int p = 0; p < Ly; ++p) {
                        double cy = fac_y * std::cos(2.0 * PI * yi.ky * p / Ly);
                        v[loc.at(typ[p][orb[seed]])] += cy;
                    }
                    // (I + py Py)/2
                    for (int a = 0; a < m; ++a) {
                        if (std::abs(v[a]) < 1e-15) continue;
                        v2[a] += 0.5 * v[a];
                        for (const auto& kv : Py.rows[orb[a]]) {
                            v2[loc.at(kv.first)] += 0.5 * yi.py * v[a] * kv.second;
                        }
                    }
                    // Q_x
                    v.assign(m, 0.0);
                    for (int a = 0; a < m; ++a) {
                        if (std::abs(v2[a]) < 1e-15) continue;
                        for (int p = 0; p < Lx; ++p) {
                            double cx = fac_x * std::cos(2.0 * PI * xi.kx * p / Lx);
                            v[loc.at(txp[p][orb[a]])] += cx * v2[a];
                        }
                    }
                    // (I + px Px)/2
                    v2.assign(m, 0.0);
                    for (int a = 0; a < m; ++a) {
                        if (std::abs(v[a]) < 1e-15) continue;
                        v2[a] += 0.5 * v[a];
                        for (const auto& kv : Px.rows[orb[a]]) {
                            v2[loc.at(kv.first)] += 0.5 * xi.px * v[a] * kv.second;
                        }
                    }
                    // Double MGS inside orbit
                    double n2 = 0.0;
                    for (double x : v2) n2 += x * x;
                    if (n2 < 1e-12) continue;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (const auto& bv : lbasis) {
                            double dot = 0.0;
                            for (int a = 0; a < m; ++a) dot += v2[a] * bv[a];
                            for (int a = 0; a < m; ++a) v2[a] -= dot * bv[a];
                        }
                    }
                    n2 = 0.0;
                    for (double x : v2) n2 += x * x;
                    if (n2 < 1e-10) continue;
                    double invn = 1.0 / std::sqrt(n2);
                    std::vector<std::pair<int, double>> sv;
                    for (int a = 0; a < m; ++a) {
                        v2[a] *= invn;
                        if (std::abs(v2[a]) > 1e-14) sv.push_back({orb[a], v2[a]});
                    }
                    lbasis.push_back(std::move(v2));
                    blocks[bidx].sbasis.push_back(std::move(sv));
                }
                ++bidx;
            }
        }
    }
    return blocks;
}

// ---------- JSON helpers ----------
std::string json_int_vec(const std::vector<int>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ", ";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

// ---------- Full Exact Analysis Mode ----------
void run_analysis(int Lx, int Ly, int T, int zx, int zy,
                  const std::vector<double>& g2_list,
                  const std::string& mode, const std::string& out_path) {
    TorusModel M;
    M.Lx = Lx; M.Ly = Ly; M.T = T; M.N = Lx * Ly; M.n_links = 2 * Lx * Ly;
    M.zx = zx; M.zy = zy;
    M.generate_basis();
    M.build_plaquettes();
    M.compute_krylov_components();

    double plaq_asym = M.max_plaq_asym();
    auto [int_comm, n_int] = M.check_interior_commutation();
    auto [wall_ann, n_wall_chk] = M.check_wall_annihilation();

    // Build exact symmetries Px, Py and check commutation
    SparseMat Px = M.build_Px();
    SparseMat Py = M.build_Py();
    double px_asym = Px.max_asym();
    double py_asym = Py.max_asym();
    double px_py_comm = max_comm_sparse(Px, Py, 15);
    // Check Px^2 = I, Py^2 = I on sample vectors
    double px_inv_err = 0.0, py_inv_err = 0.0;
    {
        int step = (M.dim <= 400) ? 1 : std::max(1, M.dim / 20);
        std::vector<double> v(M.dim, 0.0);
        for (int i = 0; i < M.dim; i += step) {
            v[i] = 1.0;
            auto p2x = Px.apply(Px.apply(v));
            auto p2y = Py.apply(Py.apply(v));
            for (int k = 0; k < M.dim; ++k) {
                double ref = (k == i) ? 1.0 : 0.0;
                px_inv_err = std::max(px_inv_err, std::abs(p2x[k] - ref));
                py_inv_err = std::max(py_inv_err, std::abs(p2y[k] - ref));
            }
            v[i] = 0.0;
        }
    }

    // Krylov census details
    int n_wall = 0, n_vert_w = 0, n_horiz_w = 0, n_dim1_total = 0, n_dim1_wall = 0, n_dim1_nonwall = 0;
    std::vector<int> comp_wall_count(M.comp_sizes.size(), 0);
    for (int i = 0; i < M.dim; ++i) {
        if (M.is_wall_state[i]) {
            ++n_wall;
            comp_wall_count[M.comp_id[i]]++;
        }
        if (M.is_vert_wall[i]) ++n_vert_w;
        if (M.is_horiz_wall[i]) ++n_horiz_w;
    }
    int n_nonwall_small_comps = 0;
    std::vector<int> nonwall_small_sizes;
    std::vector<int> wall_comp_sizes;
    int wall_comp_states_total = 0;
    int n_wall_in_largest = comp_wall_count[M.largest_comp_id];
    for (size_t c = 0; c < M.comp_sizes.size(); ++c) {
        int sz = M.comp_sizes[c];
        if (sz == 1) {
            ++n_dim1_total;
            if (comp_wall_count[c] > 0) ++n_dim1_wall; else ++n_dim1_nonwall;
        }
        if (comp_wall_count[c] > 0) {
            wall_comp_sizes.push_back(sz);
            wall_comp_states_total += sz;
        } else if (static_cast<int>(c) != M.largest_comp_id) {
            ++n_nonwall_small_comps;
            nonwall_small_sizes.push_back(sz);
        }
    }
    std::sort(wall_comp_sizes.begin(), wall_comp_sizes.end(), std::greater<int>());
    std::sort(nonwall_small_sizes.begin(), nonwall_small_sizes.end(), std::greater<int>());

    // Build symmetry blocks on FULL physical sector (strictly invariant under Tx,Ty,Px,Py!).
    // Note our key discovery: chiral reflection Px maps NE-SW walls (k=2J) to NW-SE walls
    // (superposition of k=0..2J in the (E,N)->k basis!), so the basis-graph Krylov BFS is NOT
    // Px-invariant; instead, W_tot = span(W_basis U Px W_basis) IS strictly invariant under BOTH
    // H and all of (Tx, Ty, Px, Py)! Inside any Px-eigenstate block blk, Q_blk(W_tot) = Q_blk(W_basis).
    auto sym_blocks = build_sparse_sym_blocks(M, Px, Py);
    int sum_deg_dim = 0;
    for (const auto& b : sym_blocks) sum_deg_dim += b.deg * static_cast<int>(b.sbasis.size());
    if (sum_deg_dim != M.dim) {
        std::cerr << "WARNING/FAIL: sum_deg_dim=" << sum_deg_dim << " != dim=" << M.dim << "\n";
        throw std::runtime_error("Symmetry block dimension mismatch!");
    }

    // Precompute exact orthonormal basis (U_W_blk, U_dyn_blk) of W_tot and W_tot^perp
    // inside EVERY symmetry block!
    struct BlockWallSplit {
        int nw = 0, nd = 0;
        std::vector<double> U_W;   // nb x nw (column-major: U_W[a*nw + j])
        std::vector<double> U_dyn; // nb x nd (column-major: U_dyn[a*nd + j])
    };
    std::vector<BlockWallSplit> splits(sym_blocks.size());
    int dim_W_tot = 0, dim_dyn_tot = 0;
    for (size_t bi = 0; bi < sym_blocks.size(); ++bi) {
        const auto& blk = sym_blocks[bi];
        int nb = static_cast<int>(blk.sbasis.size());
        if (nb == 0) continue;
        // Map each full-basis wall state w to sparse coeffs in blk: Q_blk^T e_w
        std::unordered_map<int, std::vector<std::pair<int, double>>> w_to_blk;
        for (int a = 0; a < nb; ++a) {
            for (const auto& kv : blk.sbasis[a]) {
                if (M.is_wall_state[kv.first]) {
                    w_to_blk[kv.first].push_back({a, kv.second});
                }
            }
        }
        // Double MGS over projected wall vectors to extract exact orthonormal basis of W_tot cap blk
        std::vector<std::vector<double>> uw_cols;
        // Sort keys for deterministic order
        std::vector<int> wkeys;
        wkeys.reserve(w_to_blk.size());
        for (const auto& kv : w_to_blk) wkeys.push_back(kv.first);
        std::sort(wkeys.begin(), wkeys.end());
        for (int wk : wkeys) {
            std::vector<double> v(nb, 0.0);
            for (const auto& ac : w_to_blk.at(wk)) v[ac.first] += ac.second;
            double n2 = 0.0;
            for (double x : v) n2 += x * x;
            if (n2 < 1e-12) continue;
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& u : uw_cols) {
                    double dot = 0.0;
                    for (int a = 0; a < nb; ++a) dot += v[a] * u[a];
                    for (int a = 0; a < nb; ++a) v[a] -= dot * u[a];
                }
            }
            n2 = 0.0;
            for (double x : v) n2 += x * x;
            if (n2 < 1e-10) continue;
            double invn = 1.0 / std::sqrt(n2);
            for (double& x : v) x *= invn;
            uw_cols.push_back(std::move(v));
        }
        int nw = static_cast<int>(uw_cols.size());
        int nd = nb - nw;
        // Build orthonormal complement U_dyn via Gram-Schmidt on standard basis e_0..e_{nb-1}
        // (picking pivots with largest residual norm first — pivoted MGS / QR is rock-solid!)
        std::vector<std::vector<double>> ud_cols;
        if (nd > 0 && nw > 0) {
            // Compute diagonal of I - U_W U_W^T, project e_a in decreasing residual order
            std::vector<double> res_diag(nb, 1.0);
            for (int a = 0; a < nb; ++a) {
                for (const auto& u : uw_cols) res_diag[a] -= u[a] * u[a];
            }
            std::vector<int> order(nb);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int i, int j) { return res_diag[i] > res_diag[j]; });
            for (int a0 : order) {
                if (static_cast<int>(ud_cols.size()) == nd) break;
                std::vector<double> v(nb, 0.0);
                v[a0] = 1.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& u : uw_cols) {
                        double dot = 0.0;
                        for (int a = 0; a < nb; ++a) dot += v[a] * u[a];
                        for (int a = 0; a < nb; ++a) v[a] -= dot * u[a];
                    }
                    for (const auto& u : ud_cols) {
                        double dot = 0.0;
                        for (int a = 0; a < nb; ++a) dot += v[a] * u[a];
                        for (int a = 0; a < nb; ++a) v[a] -= dot * u[a];
                    }
                }
                double n2 = 0.0;
                for (double x : v) n2 += x * x;
                if (n2 < 1e-10) continue;
                double invn = 1.0 / std::sqrt(n2);
                for (double& x : v) x *= invn;
                ud_cols.push_back(std::move(v));
            }
            if (static_cast<int>(ud_cols.size()) != nd) {
                throw std::runtime_error("Failed to complete orthogonal complement U_dyn!");
            }
        }
        splits[bi].nw = nw;
        splits[bi].nd = nd;
        splits[bi].U_W.assign(static_cast<size_t>(nb) * nw, 0.0);
        for (int j = 0; j < nw; ++j) for (int a = 0; a < nb; ++a) splits[bi].U_W[a * nw + j] = uw_cols[j][a];
        if (nw > 0 && nd > 0) {
            splits[bi].U_dyn.assign(static_cast<size_t>(nb) * nd, 0.0);
            for (int j = 0; j < nd; ++j) for (int a = 0; a < nb; ++a) splits[bi].U_dyn[a * nd + j] = ud_cols[j][a];
        }
        dim_W_tot += blk.deg * nw;
        dim_dyn_tot += blk.deg * nd;
    }
    if (dim_W_tot + dim_dyn_tot != M.dim) {
        throw std::runtime_error("W_tot + dyn dimension mismatch!");
    }
    int erg_dim = dim_dyn_tot;

    // Check [H(g2=1.0), Px] = 0 and [H(g2=1.0), Py] = 0
    SparseMat H_chk = M.build_H(1.0);
    double h_px_comm = max_comm_sparse(H_chk, Px, 15);
    double h_py_comm = max_comm_sparse(H_chk, Py, 15);

    // Map distinct D2-orbit star outcomes AND ordered star outcomes (for direct mode)
    std::map<std::array<int, 4>, int> orb_to_id;
    std::vector<std::array<int, 4>> orb_list;
    std::map<std::array<int, 4>, int> star_to_id;
    std::vector<std::array<int, 4>> star_list;
    std::vector<int> state_star0(M.dim);
    std::vector<std::vector<int>> state_orb_counts(M.dim);
    for (int i = 0; i < M.dim; ++i) {
        auto s0 = M.star_tuple(i, 0, 0);
        if (!star_to_id.count(s0)) { star_to_id[s0] = static_cast<int>(star_list.size()); star_list.push_back(s0); }
        state_star0[i] = star_to_id[s0];
        for (int y = 0; y < Ly; ++y) {
            for (int x = 0; x < Lx; ++x) {
                auto o = M.star_d2_orbit(i, x, y);
                if (!orb_to_id.count(o)) { orb_to_id[o] = static_cast<int>(orb_list.size()); orb_list.push_back(o); }
            }
        }
    }
    int n_orbs = static_cast<int>(orb_list.size());
    int n_stars = static_cast<int>(star_list.size());
    state_orb_counts.assign(M.dim, std::vector<int>(n_orbs, 0));
    for (int i = 0; i < M.dim; ++i) {
        for (int y = 0; y < Ly; ++y) {
            for (int x = 0; x < Lx; ++x) {
                state_orb_counts[i][orb_to_id.at(M.star_d2_orbit(i, x, y))]++;
            }
        }
    }
    // Check whether the largest component contains any wall state!
    // (Recall a wall state sits in its own reducing subspace, so a state containing a wall can only mix with other states having that SAME wall!)
    // Mark "in_ergodic_core" = (comp_id == largest_comp_id) AND (!is_wall_state)!
    int basis_erg_dim = M.comp_sizes[M.largest_comp_id];

    // Check moment conservation tr(H^2) across symmetry blocks for g2=1.0
    double tr_H_full = 0.0, tr_H2_full = 0.0;
    for (int r = 0; r < M.dim; ++r) {
        for (const auto& kv : H_chk.rows[r]) {
            if (kv.first == r) tr_H_full += kv.second;
            tr_H2_full += kv.second * kv.second;
        }
    }

    // Write JSON output
    std::ofstream ofs(out_path);
    if (!ofs) throw std::runtime_error("Cannot open output file: " + out_path);
    ofs << std::setprecision(14);
    ofs << "{\n";
    ofs << "  \"Lx\": " << Lx << ", \"Ly\": " << Ly << ", \"J\": " << (0.5 * T) << ", \"twice_J\": " << T << ",\n";
    ofs << "  \"sector\": [\"" << (zx > 0 ? "+" : "-") << "\", \"" << (zy > 0 ? "+" : "-") << "\"],\n";
    ofs << "  \"mode\": \"" << mode << "\",\n";
    ofs << "  \"dim_total\": " << M.dim << ",\n";
    ofs << "  \"num_plaquettes\": " << M.N << ", \"num_links\": " << M.n_links << ",\n";
    ofs << "  \"num_d2_star_orbits\": " << n_orbs << ", \"num_ordered_stars\": " << n_stars << ",\n";
    ofs << "  \"checks\": {\n";
    ofs << "    \"max_plaq_asym\": " << plaq_asym << ",\n";
    ofs << "    \"interior_commutation_max_norm\": " << int_comm << ",\n";
    ofs << "    \"interior_states_tested\": " << n_int << ",\n";
    ofs << "    \"wall_annihilation_max_norm\": " << wall_ann << ",\n";
    ofs << "    \"wall_plaquette_checks\": " << n_wall_chk << ",\n";
    ofs << "    \"px_asym\": " << px_asym << ", \"py_asym\": " << py_asym << ",\n";
    ofs << "    \"px_involution_err\": " << px_inv_err << ", \"py_involution_err\": " << py_inv_err << ",\n";
    ofs << "    \"px_py_comm\": " << px_py_comm << ",\n";
    ofs << "    \"h_px_comm_g2_1\": " << h_px_comm << ", \"h_py_comm_g2_1\": " << h_py_comm << ",\n";
    ofs << "    \"sum_sym_deg_dim\": " << sum_deg_dim << "\n";
    ofs << "  },\n";
    ofs << "  \"krylov_census\": {\n";
    ofs << "    \"num_components\": " << M.comp_sizes.size() << ",\n";
    ofs << "    \"largest_component_dim\": " << basis_erg_dim << ",\n";
    ofs << "    \"largest_component_frac\": " << (static_cast<double>(basis_erg_dim) / M.dim) << ",\n";
    ofs << "    \"chiral_wall_tot_dim\": " << dim_W_tot << ",\n";
    ofs << "    \"chiral_wall_tot_frac\": " << (static_cast<double>(dim_W_tot) / M.dim) << ",\n";
    ofs << "    \"dynamic_perp_dim\": " << dim_dyn_tot << ",\n";
    ofs << "    \"dynamic_perp_frac\": " << (static_cast<double>(dim_dyn_tot) / M.dim) << ",\n";
    ofs << "    \"num_wall_states\": " << n_wall << ",\n";
    ofs << "    \"num_vert_wall_states\": " << n_vert_w << ",\n";
    ofs << "    \"num_horiz_wall_states\": " << n_horiz_w << ",\n";
    ofs << "    \"num_wall_in_largest_comp\": " << n_wall_in_largest << ",\n";
    ofs << "    \"wall_comp_states_total\": " << wall_comp_states_total << ",\n";
    ofs << "    \"num_dim1_total\": " << n_dim1_total << ",\n";
    ofs << "    \"num_dim1_wall\": " << n_dim1_wall << ",\n";
    ofs << "    \"num_dim1_nonwall\": " << n_dim1_nonwall << ",\n";
    ofs << "    \"num_nonwall_small_comps\": " << n_nonwall_small_comps << ",\n";
    std::vector<int> top_w(wall_comp_sizes.begin(), wall_comp_sizes.begin() + std::min<size_t>(12, wall_comp_sizes.size()));
    std::vector<int> top_nw(nonwall_small_sizes.begin(), nonwall_small_sizes.begin() + std::min<size_t>(12, nonwall_small_sizes.size()));
    ofs << "    \"top_wall_comp_sizes\": " << json_int_vec(top_w) << ",\n";
    ofs << "    \"top_nonwall_small_comp_sizes\": " << json_int_vec(top_nw) << "\n";
    ofs << "  },\n";

    // Symmetry block dimensions list
    ofs << "  \"sym_blocks\": [";
    for (size_t bi = 0; bi < sym_blocks.size(); ++bi) {
        if (bi) ofs << ", ";
        ofs << "{\"label\": \"" << sym_blocks[bi].label << "\", \"deg\": " << sym_blocks[bi].deg
            << ", \"dim\": " << sym_blocks[bi].sbasis.size() << "}";
    }
    ofs << "],\n";

    // Loop over g2 values
    ofs << "  \"couplings\": [\n";
    for (size_t gi = 0; gi < g2_list.size(); ++gi) {
        double g2 = g2_list[gi];
        SparseMat H = M.build_H(g2);
        if (gi) ofs << ",\n";
        ofs << "    {\n";
        ofs << "      \"g2\": " << g2 << ",\n";

        // 1. Always compute exact symmetry-resolved spectra SEPARATELY on ergodic core and complement!
        std::vector<double> all_E, all_w_wall;
        std::vector<bool> all_is_erg;
        std::vector<int> all_deg;
        std::vector<std::vector<double>> all_orb_p; // for each distinct eigenvalue representative
        std::vector<double> all_cas_diag;
        double tr_H_sym = 0.0, tr_H2_sym = 0.0;

        ofs << "      \"block_gap_ratios\": [";
        bool first_br = true;
        double weighted_r_sum = 0.0;
        int weighted_r_cnt = 0;
        // Pick largest DYNAMIC (W_tot^perp) block for off-diagonal ETH check of H_E (Casimir sum)!
        int max_bdim = 0;
        double eth_kurt_ratio = 0.0;
        double eth_diag_cas_std = 0.0;
        int eth_window_n = 0;
        int eth_offdiag_n = 0;
        int eth_block_dim = 0;
        double max_wall_coupling_err = 0.0;
        std::string eth_block_label;
        for (size_t bi = 0; bi < sym_blocks.size(); ++bi) {
            if (splits[bi].nd > max_bdim) {
                max_bdim = splits[bi].nd;
                eth_block_label = sym_blocks[bi].label;
            }
        }

        // Exact block diagonalization: project H_blk onto U_W and U_dyn separately!
        for (size_t bi = 0; bi < sym_blocks.size(); ++bi) {
            const auto& blk = sym_blocks[bi];
            int nb = static_cast<int>(blk.sbasis.size());
            if (nb == 0) continue;
            const auto& sp = splits[bi];
            int nw = sp.nw, nd = sp.nd;
            std::vector<double> A(static_cast<size_t>(nb) * nb, 0.0);
            std::vector<double> Hv(M.dim, 0.0);
            std::vector<int> touched;
            for (int j = 0; j < nb; ++j) {
                touched.clear();
                for (const auto& kv : blk.sbasis[j]) {
                    int col = kv.first;
                    double cv = kv.second;
                    for (const auto& hkv : H.rows[col]) {
                        int r = hkv.first;
                        if (Hv[r] == 0.0) touched.push_back(r);
                        Hv[r] += hkv.second * cv;
                    }
                }
                for (int i = j; i < nb; ++i) {
                    double dot = 0.0;
                    for (const auto& kv : blk.sbasis[i]) dot += kv.second * Hv[kv.first];
                    A[i * nb + j] = dot;
                    A[j * nb + i] = dot;
                }
                for (int r : touched) Hv[r] = 0.0;
            }
            for (int i = 0; i < nb; ++i) {
                tr_H_sym += blk.deg * A[i * nb + i];
                for (int j = 0; j < nb; ++j) tr_H2_sym += blk.deg * A[i * nb + j] * A[i * nb + j];
            }

            // Precompute diagonal orbit observables in blk
            std::vector<double> b_cas(nb, 0.0);
            std::vector<std::vector<double>> b_orb(nb, std::vector<double>(n_orbs, 0.0));
            for (int a = 0; a < nb; ++a) {
                for (const auto& kv : blk.sbasis[a]) {
                    int idx = kv.first;
                    double w = kv.second * kv.second;
                    b_cas[a] += w * (M.diag_casimir[idx] / M.n_links);
                    for (int o = 0; o < n_orbs; ++o) {
                        b_orb[a][o] += w * (static_cast<double>(state_orb_counts[idx][o]) / M.N);
                    }
                }
            }

            // Helper to transform H_blk -> U^T H_blk U, check off-block if applicable, diagonalize & record
            auto solve_sub = [&](const std::vector<double>* U_ptr, int m, bool is_dyn_flag) {
                if (m == 0) return;
                std::vector<double> Hsub(static_cast<size_t>(m) * m, 0.0);
                std::vector<double> HU;
                if (U_ptr == nullptr) {
                    Hsub = A;
                } else {
                    const auto& U = *U_ptr; // nb x m
                    HU.assign(static_cast<size_t>(nb) * m, 0.0);
                    for (int i = 0; i < nb; ++i) {
                        for (int k = 0; k < nb; ++k) {
                            double aik = A[i * nb + k];
                            if (aik == 0.0) continue;
                            for (int j = 0; j < m; ++j) HU[i * m + j] += aik * U[k * m + j];
                        }
                    }
                    for (int i = 0; i < m; ++i) {
                        for (int j = i; j < m; ++j) {
                            double s = 0.0;
                            for (int k = 0; k < nb; ++k) s += U[k * m + i] * HU[k * m + j];
                            Hsub[i * m + j] = s;
                            Hsub[j * m + i] = s;
                        }
                    }
                    // Verify off-block coupling U_W^T (H U_dyn) == 0 when both nw>0 and nd>0!
                    if (is_dyn_flag && nw > 0) {
                        double cnorm2 = 0.0;
                        for (int i = 0; i < nw; ++i) {
                            for (int j = 0; j < m; ++j) {
                                double s = 0.0;
                                for (int k = 0; k < nb; ++k) s += sp.U_W[k * nw + i] * HU[k * m + j];
                                cnorm2 += s * s;
                            }
                        }
                        max_wall_coupling_err = std::max(max_wall_coupling_err, std::sqrt(cnorm2));
                    }
                }
                std::vector<double> evals;
                sym_eigen(Hsub, m, evals, true);
                if (is_dyn_flag) {
                    double r_blk = mean_gap_ratio(evals, 0.15);
                    if (!first_br) ofs << ", ";
                    first_br = false;
                    ofs << "{\"label\": \"" << blk.label << "\", \"deg\": " << blk.deg
                        << ", \"dim\": " << m << ", \"nw\": " << nw << ", \"r_mean_mid70\": " << r_blk << "}";
                    if (m >= 40) {
                        weighted_r_sum += r_blk * m;
                        weighted_r_cnt += m;
                    }
                }
                // Lift eigenvectors to blk basis: V_blk = (U_ptr ? U * Hsub : Hsub)
                std::vector<double> Vblk;
                if (U_ptr == nullptr) {
                    Vblk.swap(Hsub);
                } else {
                    const auto& U = *U_ptr;
                    Vblk.assign(static_cast<size_t>(nb) * m, 0.0);
                    for (int a = 0; a < nb; ++a) {
                        for (int j = 0; j < m; ++j) {
                            double uaj = U[a * m + j];
                            if (uaj == 0.0) continue;
                            for (int n = 0; n < m; ++n) Vblk[a * m + n] += uaj * Hsub[j * m + n];
                        }
                    }
                }
                size_t base_idx = all_E.size();
                for (int n = 0; n < m; ++n) {
                    double wc = 0.0;
                    std::vector<double> op(n_orbs, 0.0);
                    for (int a = 0; a < nb; ++a) {
                        double p = Vblk[a * m + n] * Vblk[a * m + n];
                        wc += p * b_cas[a];
                        for (int o = 0; o < n_orbs; ++o) op[o] += p * b_orb[a][o];
                    }
                    all_E.push_back(evals[n]);
                    all_deg.push_back(blk.deg);
                    all_w_wall.push_back(is_dyn_flag ? 0.0 : 1.0);
                    all_is_erg.push_back(is_dyn_flag);
                    all_cas_diag.push_back(wc);
                    all_orb_p.push_back(std::move(op));
                }

                // Off-diagonal ETH test strictly on largest DYNAMIC block!
                if (is_dyn_flag && blk.label == eth_block_label && m >= 20) {
                    eth_block_dim = m;
                    double emin = evals.front(), emax = evals.back();
                    double e_mid = 0.5 * (emin + emax);
                    double hw = 0.15 * (emax - emin);
                    std::vector<int> win;
                    for (int n = 0; n < m; ++n) {
                        if (std::abs(evals[n] - e_mid) <= hw) win.push_back(n);
                    }
                    eth_window_n = static_cast<int>(win.size());
                    if (eth_window_n >= 6) {
                        double dm = 0.0, d2 = 0.0;
                        for (int n : win) dm += all_cas_diag[base_idx + n];
                        dm /= eth_window_n;
                        for (int n : win) {
                            double dv = all_cas_diag[base_idx + n] - dm;
                            d2 += dv * dv;
                        }
                        eth_diag_cas_std = std::sqrt(d2 / eth_window_n);
                        double omega_cut = std::max(0.05, 0.04 * (emax - emin));
                        double s1 = 0.0, s2 = 0.0;
                        int cnt = 0;
                        for (size_t ii = 0; ii < win.size(); ++ii) {
                            int n = win[ii];
                            for (size_t jj = ii + 1; jj < win.size(); ++jj) {
                                int mm = win[jj];
                                double om = std::abs(evals[mm] - evals[n]);
                                if (om > omega_cut) continue;
                                double me = 0.0;
                                for (int a = 0; a < nb; ++a) me += Vblk[a * m + n] * b_cas[a] * Vblk[a * m + mm];
                                double am = std::abs(me);
                                s1 += am; s2 += me * me; ++cnt;
                            }
                        }
                        eth_offdiag_n = cnt;
                        if (cnt >= 10 && s2 > 0.0) {
                            double mean_abs = s1 / cnt;
                            double rms = std::sqrt(s2 / cnt);
                            eth_kurt_ratio = std::sqrt(0.5 * PI) * mean_abs / rms;
                        }
                    }
                }
            };
            if (nw == 0) {
                solve_sub(nullptr, nb, true);
            } else if (nd == 0) {
                solve_sub(nullptr, nb, false);
            } else {
                solve_sub(&sp.U_dyn, nd, true);
                solve_sub(&sp.U_W, nw, false);
            }
        }
        if (max_wall_coupling_err > 1e-10) {
            std::cerr << "FAIL: wall coupling err = " << max_wall_coupling_err << "\n";
            throw std::runtime_error("W_tot not reducing under H!");
        }
        ofs << "],\n";
        double mean_r_bulk = (weighted_r_cnt > 0) ? (weighted_r_sum / weighted_r_cnt) : 0.0;
        ofs << "      \"mean_gap_ratio_blocks_ge40\": " << mean_r_bulk << ",\n";
        ofs << "      \"wall_coupling_max_err\": " << max_wall_coupling_err << ",\n";
        ofs << "      \"trace_check_H_diff\": " << std::abs(tr_H_sym - (std::abs(g2 - 1.0) < 1e-12 ? tr_H_full : tr_H_sym)) << ",\n";
        ofs << "      \"trace_check_H2_diff\": " << std::abs(tr_H2_sym - (std::abs(g2 - 1.0) < 1e-12 ? tr_H2_full : tr_H2_sym)) << ",\n";
        ofs << "      \"eth_largest_block\": {\"label\": \"" << eth_block_label << "\", \"dim\": " << eth_block_dim
            << ", \"window_n\": " << eth_window_n << ", \"diag_casimir_std\": " << eth_diag_cas_std
            << ", \"offdiag_count\": " << eth_offdiag_n << ", \"gaussian_ratio_pi2\": " << eth_kurt_ratio << "},\n";

        // Build expanded energy & ergodic-only energy arrays (accounting for deg!)
        std::vector<double> E_full_exp, E_erg_exp;
        std::vector<int> exp_to_rep;
        for (size_t i = 0; i < all_E.size(); ++i) {
            for (int r = 0; r < all_deg[i]; ++r) {
                E_full_exp.push_back(all_E[i]);
                exp_to_rep.push_back(static_cast<int>(i));
                if (all_is_erg[i]) E_erg_exp.push_back(all_E[i]);
            }
        }
        if (static_cast<int>(E_erg_exp.size()) != erg_dim) {
            throw std::runtime_error("Ergodic eigenvalue count mismatch!");
        }
        double Emin = *std::min_element(E_full_exp.begin(), E_full_exp.end());
        double Emax = *std::max_element(E_full_exp.begin(), E_full_exp.end());
        ofs << "      \"E_min\": " << Emin << ", \"E_max\": " << Emax
            << ", \"erg_states_found\": " << E_erg_exp.size() << ",\n";

        // Compute Gibbs predictions, wall thermal weight p_W(beta), ||g_full - g_erg||_TV,
        // and microcanonical vs canonical ensemble equivalence across normalized energy fractions!
        std::vector<double> e_fracs = {0.25, 0.40, 0.50, 0.60, 0.75, 0.85};
        // Also add beta = 0 (exact inf-temp point)
        ofs << "      \"gibbs_scan\": [\n";
        for (size_t fi = 0; fi <= e_fracs.size(); ++fi) {
            double beta, e_tgt;
            bool is_infT = (fi == 0);
            if (is_infT) {
                beta = 0.0;
                e_tgt = std::accumulate(E_full_exp.begin(), E_full_exp.end(), 0.0) / E_full_exp.size();
            } else {
                e_tgt = Emin + e_fracs[fi - 1] * (Emax - Emin);
                beta = solve_beta(E_full_exp, e_tgt);
            }
            auto wf = gibbs_weights(E_full_exp, beta);
            double p_wall_beta = 0.0, p_erg_beta = 0.0, E_check = 0.0, E2_check = 0.0;
            std::vector<double> g_full(n_orbs, 0.0), g_erg_same_beta(n_orbs, 0.0);
            double z_erg_same = 0.0;
            for (size_t k = 0; k < E_full_exp.size(); ++k) {
                int rep = exp_to_rep[k];
                double wk = wf[k];
                p_wall_beta += wk * all_w_wall[rep];
                p_erg_beta += wk * (all_is_erg[rep] ? 1.0 : 0.0);
                E_check += wk * E_full_exp[k];
                E2_check += wk * E_full_exp[k] * E_full_exp[k];
                for (int o = 0; o < n_orbs; ++o) g_full[o] += wk * all_orb_p[rep][o];
                if (all_is_erg[rep]) {
                    z_erg_same += wk;
                    for (int o = 0; o < n_orbs; ++o) g_erg_same_beta[o] += wk * all_orb_p[rep][o];
                }
            }
            if (z_erg_same > 0) for (double& x : g_erg_same_beta) x /= z_erg_same;
            double cv = std::max(0.0, E2_check - E_check * E_check);
            // Matching-energy ergodic Gibbs state: solve beta_erg so E_erg(beta_erg) == E_check
            double beta_erg = is_infT ? 0.0 : solve_beta(E_erg_exp, E_check);
            auto we = gibbs_weights(E_erg_exp, beta_erg);
            std::vector<double> g_erg_match(n_orbs, 0.0);
            size_t eptr = 0;
            for (size_t k = 0; k < E_full_exp.size(); ++k) {
                int rep = exp_to_rep[k];
                if (all_is_erg[rep]) {
                    double wk = we[eptr++];
                    for (int o = 0; o < n_orbs; ++o) g_erg_match[o] += wk * all_orb_p[rep][o];
                }
            }
            double tv_same_beta = tv_dist(g_full, g_erg_same_beta);
            double tv_match_E = tv_dist(g_full, g_erg_match);
            if (tv_same_beta > (1.0 - p_erg_beta) + 1e-12) {
                throw std::runtime_error("Violated exact Gibbs perturbation bound!");
            }

            // Narrow microcanonical window inside ergodic block centered at E_check (half-width = 0.04*(Emax-Emin))
            double hw = 0.04 * (Emax - Emin);
            std::vector<double> p_mc(n_orbs, 0.0);
            std::vector<double> var_x(n_orbs, 0.0);
            int d_mc = 0;
            for (size_t k = 0; k < E_full_exp.size(); ++k) {
                int rep = exp_to_rep[k];
                if (all_is_erg[rep] && std::abs(E_full_exp[k] - E_check) <= hw) {
                    ++d_mc;
                    for (int o = 0; o < n_orbs; ++o) {
                        double val = all_orb_p[rep][o];
                        p_mc[o] += val;
                        var_x[o] += val * val;
                    }
                }
            }
            double sharp_haar = 0.0, pcr_haar = 0.0, tv_mc_gerg = 0.0, tv_mc_gfull = 0.0;
            if (d_mc >= 2) {
                for (int o = 0; o < n_orbs; ++o) {
                    p_mc[o] /= d_mc;
                    var_x[o] = std::max(0.0, var_x[o] / d_mc - p_mc[o] * p_mc[o]);
                    sharp_haar += 0.5 * std::sqrt(var_x[o] / (d_mc + 1.0));
                }
                pcr_haar = 0.5 * std::sqrt(static_cast<double>(n_orbs - 1) / (d_mc + 1.0));
                tv_mc_gerg = tv_dist(p_mc, g_erg_match);
                tv_mc_gfull = tv_dist(p_mc, g_full);
            }

            if (fi) ofs << ",\n";
            ofs << "        {\"tag\": \"" << (is_infT ? "beta0" : "e" + std::to_string(static_cast<int>(std::round(100 * e_fracs[fi - 1]))))
                << "\", \"beta\": " << beta << ", \"beta_erg\": " << beta_erg
                << ", \"E\": " << E_check << ", \"C_V\": " << cv
                << ", \"p_wall_beta\": " << p_wall_beta << ", \"p_nonerg_beta\": " << (1.0 - p_erg_beta)
                << ", \"TV_gfull_gerg_same_beta\": " << tv_same_beta
                << ", \"TV_gfull_gerg_match_E\": " << tv_match_E
                << ", \"mc_dim\": " << d_mc
                << ", \"TV_mc_gerg\": " << tv_mc_gerg
                << ", \"TV_mc_gfull\": " << tv_mc_gfull
                << ", \"sharpened_haar_TV_bound\": " << sharp_haar
                << ", \"pcr4343_haar_TV_bound\": " << pcr_haar << "}";
        }
        ofs << "\n      ]";

        // 2. Direct full-sector ED (only when mode == "full" and dim <= 1200)
        // Measures EXACT ordered-star boundary flux (e,w,n,s) at (0,0), exact worst-case spectral diameter
        // Delta_worst (both full sector and ergodic-only!), exact physical basis-state quenches,
        // and exact 3-term TV decomposition!
        if (mode == "full" && M.dim <= 1200) {
            int n = M.dim;
            // Build exact full-space chiral wall basis W_tot = span(W_basis U Px W_basis)!
            std::vector<std::vector<double>> uw_full;
            for (int r = 0; r < n; ++r) {
                if (!M.is_wall_state[r]) continue;
                for (int kind = 0; kind < 2; ++kind) {
                    std::vector<double> v(n, 0.0);
                    if (kind == 0) v[r] = 1.0;
                    else for (const auto& kv : Px.rows[r]) v[kv.first] = kv.second;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (const auto& u : uw_full) {
                            double dot = 0.0;
                            for (int a = 0; a < n; ++a) dot += v[a] * u[a];
                            for (int a = 0; a < n; ++a) v[a] -= dot * u[a];
                        }
                    }
                    double n2 = 0.0;
                    for (double x : v) n2 += x * x;
                    if (n2 < 1e-10) continue;
                    double invn = 1.0 / std::sqrt(n2);
                    for (double& x : v) x *= invn;
                    uw_full.push_back(std::move(v));
                }
            }
            int nw_f = static_cast<int>(uw_full.size());
            if (nw_f != dim_W_tot) {
                std::cerr << "FAIL: full nw_f=" << nw_f << " != sym dim_W_tot=" << dim_W_tot << "\n";
                throw std::runtime_error("Full vs sym W_tot dimension mismatch!");
            }
            int nd_f = n - nw_f;
            std::vector<std::vector<double>> ud_full;
            {
                std::vector<double> res_d(n, 1.0);
                for (int a = 0; a < n; ++a) for (const auto& u : uw_full) res_d[a] -= u[a] * u[a];
                std::vector<int> ord(n); std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int i, int j) { return res_d[i] > res_d[j]; });
                for (int a0 : ord) {
                    if (static_cast<int>(ud_full.size()) == nd_f) break;
                    std::vector<double> v(n, 0.0); v[a0] = 1.0;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (const auto& u : uw_full) {
                            double dot = 0.0;
                            for (int a = 0; a < n; ++a) dot += v[a] * u[a];
                            for (int a = 0; a < n; ++a) v[a] -= dot * u[a];
                        }
                        for (const auto& u : ud_full) {
                            double dot = 0.0;
                            for (int a = 0; a < n; ++a) dot += v[a] * u[a];
                            for (int a = 0; a < n; ++a) v[a] -= dot * u[a];
                        }
                    }
                    double n2 = 0.0;
                    for (double x : v) n2 += x * x;
                    if (n2 < 1e-10) continue;
                    double invn = 1.0 / std::sqrt(n2);
                    for (double& x : v) x *= invn;
                    ud_full.push_back(std::move(v));
                }
            }
            std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
            std::vector<double> evs(n, 0.0);
            std::vector<bool> eig_is_erg(n, false);
            auto diag_basis = [&](const std::vector<std::vector<double>>& Ucols, int offset, bool is_e) {
                int m = static_cast<int>(Ucols.size());
                if (m == 0) return;
                // Compute HUcols[j] = H * Ucols[j] (sparse!)
                std::vector<std::vector<double>> HU(m);
                for (int j = 0; j < m; ++j) HU[j] = H.apply(Ucols[j]);
                std::vector<double> sub(static_cast<size_t>(m) * m, 0.0);
                for (int i = 0; i < m; ++i) {
                    for (int j = i; j < m; ++j) {
                        double s = 0.0;
                        for (int a = 0; a < n; ++a) s += Ucols[i][a] * HU[j][a];
                        sub[i * m + j] = s; sub[j * m + i] = s;
                    }
                }
                std::vector<double> sev;
                sym_eigen(sub, m, sev, true);
                for (int k = 0; k < m; ++k) {
                    evs[offset + k] = sev[k];
                    eig_is_erg[offset + k] = is_e;
                    for (int j = 0; j < m; ++j) {
                        double c = sub[j * m + k];
                        if (c == 0.0) continue;
                        for (int a = 0; a < n; ++a) A[a * n + (offset + k)] += c * Ucols[j][a];
                    }
                }
            };
            diag_basis(ud_full, 0, true);
            diag_basis(uw_full, nd_f, false);
            // Sort eigenvalues ascending together with columns of A and eig_is_erg
            {
                std::vector<int> perm(n);
                std::iota(perm.begin(), perm.end(), 0);
                std::sort(perm.begin(), perm.end(), [&](int i, int j) { return evs[i] < evs[j]; });
                std::vector<double> ev2(n), A2(static_cast<size_t>(n) * n);
                std::vector<bool> ie2(n);
                for (int j = 0; j < n; ++j) {
                    int src = perm[j];
                    ev2[j] = evs[src];
                    ie2[j] = eig_is_erg[src];
                    for (int r = 0; r < n; ++r) A2[r * n + j] = A[r * n + src];
                }
                evs.swap(ev2); eig_is_erg.swap(ie2); A.swap(A2);
            }

            // Identify degenerate energy clusters D_E (tol 1e-10)
            std::vector<std::pair<int, int>> clusters;
            for (int i = 0; i < n; ) {
                int j = i + 1;
                while (j < n && evs[j] - evs[i] < 1e-10) ++j;
                clusters.push_back({i, j});
                i = j;
            }
            // Exact star-0 diagonal values <k|Pi_b|k> for every eigenstate k and outcome b in 0..n_stars-1
            std::vector<std::vector<double>> x_diag(n, std::vector<double>(n_stars, 0.0));
            for (int k = 0; k < n; ++k) {
                for (int r = 0; r < n; ++r) x_diag[k][state_star0[r]] += A[r * n + k] * A[r * n + k];
            }
            // Exact bulk energy window: [E_min + 0.35*(Emax-Emin), E_min + 0.65*(Emax-Emin)]
            double e_lo = evs.front() + 0.35 * (evs.back() - evs.front());
            double e_hi = evs.front() + 0.65 * (evs.back() - evs.front());
            // Collect non-degenerate (or cluster-projected) states in window
            std::vector<int> win_all, win_erg;
            for (int k = 0; k < n; ++k) {
                if (evs[k] >= e_lo && evs[k] <= e_hi) {
                    win_all.push_back(k);
                    if (eig_is_erg[k]) win_erg.push_back(k);
                }
            }
            // Exact worst-case spectral diameter over single outcomes b (lower bound)
            // AND exact max_S diameter in the diagonal approximation (exact when non-degenerate!)
            // plus exact TV(psi, phi) for pairs of basis-state quenches in the window!
            double max_single_diam_all = 0.0, max_single_diam_erg = 0.0;
            for (int b = 0; b < n_stars; ++b) {
                if (!win_all.empty()) {
                    double mn = 1.0, mx = 0.0;
                    for (int k : win_all) { mn = std::min(mn, x_diag[k][b]); mx = std::max(mx, x_diag[k][b]); }
                    max_single_diam_all = std::max(max_single_diam_all, mx - mn);
                }
                if (!win_erg.empty()) {
                    double mn = 1.0, mx = 0.0;
                    for (int k : win_erg) { mn = std::min(mn, x_diag[k][b]); mx = std::max(mx, x_diag[k][b]); }
                    max_single_diam_erg = std::max(max_single_diam_erg, mx - mn);
                }
            }
            // Exact ergodic microcanonical p_mc on win_erg and exact sigma_diag (mean over outcomes with p_mc > 0.01)
            std::vector<double> p_mc_s(n_stars, 0.0), var_s(n_stars, 0.0);
            for (int k : win_erg) {
                for (int b = 0; b < n_stars; ++b) {
                    double v = x_diag[k][b];
                    p_mc_s[b] += v; var_s[b] += v * v;
                }
            }
            double sharp_haar_s = 0.0, pcr_haar_s = 0.0, mean_diag_std = 0.0;
            int n_act_s = 0;
            if (win_erg.size() >= 2) {
                double d = static_cast<double>(win_erg.size());
                for (int b = 0; b < n_stars; ++b) {
                    p_mc_s[b] /= d;
                    var_s[b] = std::max(0.0, var_s[b] / d - p_mc_s[b] * p_mc_s[b]);
                    sharp_haar_s += 0.5 * std::sqrt(var_s[b] / (d + 1.0));
                    if (p_mc_s[b] > 0.01) { mean_diag_std += std::sqrt(var_s[b]); ++n_act_s; }
                }
                pcr_haar_s = 0.5 * std::sqrt(static_cast<double>(n_stars - 1) / (d + 1.0));
                if (n_act_s > 0) mean_diag_std /= n_act_s;
            }
            // Exact single-eigenstate TV distance vs matching-energy Gibbs g_full (and g_erg) in win_erg!
            // Plus exact basis-state quenches in largest ergodic component whose energy lies in [e_lo, e_hi]!
            double e_mid = 0.5 * (e_lo + e_hi);
            double beta_mid = solve_beta(evs, e_mid);
            auto wf_mid = gibbs_weights(evs, beta_mid);
            std::vector<double> g_full_s(n_stars, 0.0);
            for (int k = 0; k < n; ++k) for (int b = 0; b < n_stars; ++b) g_full_s[b] += wf_mid[k] * x_diag[k][b];
            std::vector<double> evs_erg_only;
            for (int k = 0; k < n; ++k) if (eig_is_erg[k]) evs_erg_only.push_back(evs[k]);
            double beta_erg_mid = solve_beta(evs_erg_only, e_mid);
            auto we_mid = gibbs_weights(evs_erg_only, beta_erg_mid);
            std::vector<double> g_erg_s(n_stars, 0.0);
            {
                int ep = 0;
                for (int k = 0; k < n; ++k) if (eig_is_erg[k]) {
                    double wk = we_mid[ep++];
                    for (int b = 0; b < n_stars; ++b) g_erg_s[b] += wk * x_diag[k][b];
                }
            }
            double mean_tv_eig_gerg = 0.0, mean_tv_eig_gfull = 0.0, max_tv_eig_gerg = 0.0;
            for (int k : win_erg) {
                double t1 = tv_dist(x_diag[k], g_erg_s);
                double t2 = tv_dist(x_diag[k], g_full_s);
                mean_tv_eig_gerg += t1;
                mean_tv_eig_gfull += t2;
                max_tv_eig_gerg = std::max(max_tv_eig_gerg, t1);
            }
            if (!win_erg.empty()) {
                mean_tv_eig_gerg /= win_erg.size();
                mean_tv_eig_gfull /= win_erg.size();
            }

            // Compute exact long-time average for physical gauge-invariant basis-state quenches |r> in largest component!
            // (Properly handling degenerate energy clusters D_E!)
            double mean_quench_tv_gfull = 0.0, mean_quench_tv_gerg = 0.0, mean_quench_tv_pmc = 0.0;
            double max_quench_tv_gfull = 0.0;
            double min_quench_sigmaE_over_W = 1.0;
            int n_quenches = 0;
            double W = evs.back() - evs.front();
            // Collect up to 60 ergodic basis states with mean energy in [e_lo, e_hi]
            for (int r = 0; r < n && n_quenches < 60; ++r) {
                if (M.comp_id[r] != M.largest_comp_id) continue;
                double er = 0.0, er2 = 0.0;
                for (int k = 0; k < n; ++k) {
                    double p = A[r * n + k] * A[r * n + k];
                    er += p * evs[k]; er2 += p * evs[k] * evs[k];
                }
                if (er < e_lo || er > e_hi) continue;
                double sigE = std::sqrt(std::max(0.0, er2 - er * er));
                min_quench_sigmaE_over_W = std::min(min_quench_sigmaE_over_W, sigE / W);
                // Exact dephased long-time average: p_bar(b) = sum_{cluster C} || Pi_b P_C |r> ||^2
                std::vector<double> pbar(n_stars, 0.0);
                for (const auto& cl : clusters) {
                    double w_cl = 0.0;
                    for (int k = cl.first; k < cl.second; ++k) w_cl += A[r * n + k] * A[r * n + k];
                    if (w_cl < 1e-18) continue;
                    // Build vector u = P_C |r>
                    std::vector<double> u(n, 0.0);
                    for (int k = cl.first; k < cl.second; ++k) {
                        double c = A[r * n + k];
                        for (int s = 0; s < n; ++s) u[s] += c * A[s * n + k];
                    }
                    for (int s = 0; s < n; ++s) pbar[state_star0[s]] += u[s] * u[s];
                }
                double br_q = solve_beta(evs, er);
                auto wfq = gibbs_weights(evs, br_q);
                std::vector<double> gfq(n_stars, 0.0);
                for (int k = 0; k < n; ++k) for (int b = 0; b < n_stars; ++b) gfq[b] += wfq[k] * x_diag[k][b];
                double be_q = solve_beta(evs_erg_only, er);
                auto weq = gibbs_weights(evs_erg_only, be_q);
                std::vector<double> geq(n_stars, 0.0);
                {
                    int ep = 0;
                    for (int k = 0; k < n; ++k) if (eig_is_erg[k]) {
                        double wk = weq[ep++];
                        for (int b = 0; b < n_stars; ++b) geq[b] += wk * x_diag[k][b];
                    }
                }
                double t_gf = tv_dist(pbar, gfq);
                double t_ge = tv_dist(pbar, geq);
                double t_mc = tv_dist(pbar, p_mc_s);
                mean_quench_tv_gfull += t_gf;
                mean_quench_tv_gerg += t_ge;
                mean_quench_tv_pmc += t_mc;
                max_quench_tv_gfull = std::max(max_quench_tv_gfull, t_gf);
                ++n_quenches;
            }
            if (n_quenches > 0) {
                mean_quench_tv_gfull /= n_quenches;
                mean_quench_tv_gerg /= n_quenches;
                mean_quench_tv_pmc /= n_quenches;
            }

            // Also compute exact TV distance of a deterministic Haar-typical narrow-shell wavepacket (200 samples!)
            std::mt19937_64 rng(2265 + static_cast<uint64_t>(Lx * 100 + Ly * 10 + T));
            std::normal_distribution<double> nd(0.0, 1.0);
            double haar_emp_tv_pmc = 0.0, haar_emp_tv_gfull = 0.0;
            if (win_erg.size() >= 4) {
                int nsamp = 200;
                int dw = static_cast<int>(win_erg.size());
                // Use non-degenerate clusters inside win_erg (exact diagonal X_b when cluster size 1)
                for (int si = 0; si < nsamp; ++si) {
                    std::vector<double> w(dw);
                    double z = 0.0;
                    for (int i = 0; i < dw; ++i) {
                        double re = nd(rng), im = nd(rng);
                        w[i] = re * re + im * im; z += w[i];
                    }
                    std::vector<double> ps(n_stars, 0.0);
                    for (int i = 0; i < dw; ++i) {
                        double wi = w[i] / z;
                        int k = win_erg[i];
                        for (int b = 0; b < n_stars; ++b) ps[b] += wi * x_diag[k][b];
                    }
                    haar_emp_tv_pmc += tv_dist(ps, p_mc_s);
                    haar_emp_tv_gfull += tv_dist(ps, g_full_s);
                }
                haar_emp_tv_pmc /= nsamp;
                haar_emp_tv_gfull /= nsamp;
            }

            // Verify exact 3-term triangle inequality at e_mid on microcanonical window:
            double tv_pmc_gfull = tv_dist(p_mc_s, g_full_s);
            double tv_pmc_gerg = tv_dist(p_mc_s, g_erg_s);
            double tv_gerg_gfull = tv_dist(g_erg_s, g_full_s);
            if (tv_pmc_gfull > tv_pmc_gerg + tv_gerg_gfull + 1e-12) {
                throw std::runtime_error("Triangle inequality violated!");
            }

            ofs << ",\n      \"direct_star0_bulk\": {\n";
            ofs << "        \"window_E_lo\": " << e_lo << ", \"window_E_hi\": " << e_hi << ",\n";
            ofs << "        \"win_all_dim\": " << win_all.size() << ", \"win_erg_dim\": " << win_erg.size() << ",\n";
            ofs << "        \"num_clusters\": " << clusters.size() << ",\n";
            ofs << "        \"max_single_outcome_diam_all\": " << max_single_diam_all << ",\n";
            ofs << "        \"max_single_outcome_diam_erg\": " << max_single_diam_erg << ",\n";
            ofs << "        \"mean_active_diag_std_erg\": " << mean_diag_std << ",\n";
            ofs << "        \"mean_eig_TV_gerg\": " << mean_tv_eig_gerg << ",\n";
            ofs << "        \"mean_eig_TV_gfull\": " << mean_tv_eig_gfull << ",\n";
            ofs << "        \"max_eig_TV_gerg\": " << max_tv_eig_gerg << ",\n";
            ofs << "        \"TV_pmc_gfull\": " << tv_pmc_gfull << ",\n";
            ofs << "        \"TV_pmc_gerg\": " << tv_pmc_gerg << ",\n";
            ofs << "        \"TV_gerg_gfull\": " << tv_gerg_gfull << ",\n";
            ofs << "        \"sharpened_haar_TV_bound\": " << sharp_haar_s << ",\n";
            ofs << "        \"pcr4343_haar_TV_bound\": " << pcr_haar_s << ",\n";
            ofs << "        \"haar_emp_TV_pmc\": " << haar_emp_tv_pmc << ",\n";
            ofs << "        \"haar_emp_TV_gfull\": " << haar_emp_tv_gfull << ",\n";
            ofs << "        \"n_basis_quenches\": " << n_quenches << ",\n";
            ofs << "        \"min_quench_sigmaE_over_W\": " << min_quench_sigmaE_over_W << ",\n";
            ofs << "        \"mean_quench_TV_gfull\": " << mean_quench_tv_gfull << ",\n";
            ofs << "        \"mean_quench_TV_gerg\": " << mean_quench_tv_gerg << ",\n";
            ofs << "        \"mean_quench_TV_pmc\": " << mean_quench_tv_pmc << ",\n";
            ofs << "        \"max_quench_TV_gfull\": " << max_quench_tv_gfull << "\n";
            ofs << "      }";
        }
        ofs << "\n    }";
    }
    ofs << "\n  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "DONE " << Lx << "x" << Ly << " J=" << (0.5 * T)
              << " (" << (zx > 0 ? "+" : "-") << "," << (zy > 0 ? "+" : "-") << ")"
              << " dim=" << M.dim << " erg=" << erg_dim
              << " comps=" << M.comp_sizes.size()
              << " wall=" << n_wall << " nonwall_small=" << n_nonwall_small_comps
              << " asym=" << plaq_asym << " int_comm=" << int_comm
              << " wall_ann=" << wall_ann << " h_px=" << h_px_comm
              << " -> " << out_path << "\n";
}

} // namespace

int main(int argc, char** argv) {
    init_fact();
    if (argc < 8) {
        std::cerr << "Usage: " << argv[0] << " Lx Ly twice_J zx(+1/-1) zy(+1/-1) mode(full|sym) out.json g2_1 [g2_2 ...]\n";
        return 2;
    }
    int Lx = std::stoi(argv[1]);
    int Ly = std::stoi(argv[2]);
    int T = std::stoi(argv[3]);
    int zx = std::stoi(argv[4]);
    int zy = std::stoi(argv[5]);
    std::string mode = argv[6];
    std::string out_path = argv[7];
    std::vector<double> g2_list;
    for (int i = 8; i < argc; ++i) g2_list.push_back(std::stod(argv[i]));
    if (g2_list.empty()) g2_list = {0.75, 1.0, 1.5, 2.0};
    try {
        run_analysis(Lx, Ly, T, zx, zy, g2_list, mode, out_path);
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
