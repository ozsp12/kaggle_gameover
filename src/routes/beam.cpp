// Prime Paths, R5. The beam reorders windows while preserving endpoints.
// Only the ranking heuristic uses potentials. Every accepted cost includes
// exactly the official position-dependent prime toll.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
const int N=197769,W=66;
using U=uint64_t;
struct Pt{double x,y;};
Pt coord[N];
int path_[N+1],t[N],ids[W];
bool composite[N];
double pi_[N];
inline double dist(int u, int v) {
    double dx = coord[u].x - coord[v].x;
    double dy = coord[u].y - coord[v].y;
    return sqrt(dx*dx + dy*dy);
}
inline double cost(int i, int u, int v) {
    return dist(u, v) * (i%10 == 9 && composite[u] ? 1.1 : 1.);
}

double score() {
    double sum = 0;
    memset(t, 0, sizeof(t));
    if (path_[0] != 0 || path_[N] != 0) throw runtime_error("Not a closed tour");
    for (int i = 0; i < N; ++i) {
        int u = path_[i];
        if (u < 0 || u >= N || ++t[u] != 1) throw runtime_error("Invalid tour");
    }
    for (int i = 0; i < N; ++i) sum += cost(i, path_[i], path_[i+1]);
    return sum;
}

void init(const char *cities, const char *tour, const char *potentials) {
    string header;
    ifstream in(cities);
    getline(in, header);
    for (int i = 0; i < N; ++i) {
        int id;
        char a, b;
        if (!(in >> id >> a >> coord[i].x >> b >> coord[i].y)
            || id != i || a != ',' || b != ',') throw runtime_error("Invalid cities.csv");
    }
    composite[0] = composite[1] = true;
    for (int i = 2; i*i < N; ++i)
        if (!composite[i])
            for (int j = i*i; j < N; j += i) composite[j] = true;

    ifstream potential(potentials);
    for (double &x : pi_) {
        if (!(potential >> x)) throw runtime_error("Invalid potentials");
        x /= 10000.;
    }
    ifstream fp(tour);
    if (!(fp >> header) || header != "Path") throw runtime_error("Invalid header");
    for (int &x : path_) if (!(fp >> x)) throw runtime_error("Short tour");
    if (fp >> header) throw runtime_error("Long tour");
}

struct State { U mask; int head, idx; double cost, rank; };
struct Prev { int head, prev; };
static constexpr int K = 1 << 17;
int visits[K], indices[K], iter = 0;
double modif[W][W], ph[W][W], second_[W];
int nn[W][W];
U nm[W][W];
int won = 0;
double delta = 0;
vector<State> candidates, beam;

void solve(int st, int m, int width, int branch, double pi_mult,
           double scale, double baseline_weight) {
    // The right and left fixed endpoints have local IDs m and m+1.
    for (int i = 0; i < m; ++i) ids[i] = path_[st+i+1];
    ids[m] = path_[st+m+1];
    ids[m+1] = path_[st];
    for (int i = 0; i < m+2; ++i) {
        int k = 0;
        for (int j = 0; j < m+2; ++j) {
            double d = dist(ids[i], ids[j]);
            double pen = (pi_[ids[i]] + pi_[ids[j]]) * pi_mult;
            modif[i][j] = d + pen;
            ph[i][j] = d * (composite[ids[i]] ? 1.1 : 1.) + pen;
            if (i != j && j <= m) nn[i][k++] = j;
        }
        sort(nn[i], nn[i]+k, [&](int j, int h) { return modif[i][j] < modif[i][h]; });
        for (int j = 0; j < k; ++j) nm[i][j] = 1ull << nn[i][j];
    }
    // Every full path has the same potential sum because endpoints are fixed.
    auto weights = [&](int j) -> double(*)[W] { return (st+j)%10 == 9 ? ph : modif; };
    double initial = weights(m)[m-1][m];
    for (int i = m-1; i >= 0; --i) initial += weights(i)[i ? i-1 : m+1][i];
    double value = initial;
    int opt = -1;
    vector<Prev> route;
    route.reserve(width*(m+1));
    route.push_back({m+1, -1});
    beam.clear();
    beam.push_back({(1ull << m)-1, m+1, 0, 0., 0.});

    for (int pos = 0; pos < m; ++pos) {
        auto w = weights(pos);
        ++iter;
        candidates.clear();
        for (const auto &s : beam) {
            U mask = s.mask, full = mask | (1ull << m);
            int key = s.head;
            // Rank partial sequences with a two-incident-edge estimate.
            double bound = 0.;
            if (pos < m-1) {
                int j = 0;
                while (!(full & nm[m][j])) ++j;
                bound = modif[m][nn[m][j]];
                for (U z = mask; z; z &= z-1) {
                    int k = __builtin_ctzll(z);
                    int h = 0;
                    while (!(full & nm[k][h])) ++h;
                    int r = h+1;
                    while (!(full & nm[k][r])) ++r;
                    double f = modif[k][nn[k][r]];
                    bound += modif[k][nn[k][h]] + f;
                    second_[k] = f;
                }
                bound *= .5;
            }
            U rest = mask;
            int seen = 0;
            for (int h = 0; rest; ++h) {
                int k = nn[key][h];
                if (!(mask & nm[key][h])) continue;
                rest ^= nm[key][h];
                double d = s.cost + w[key][k];
                if (pos == m-1) {
                    d += weights(m)[k][m];
                    if (d < value - 1e-8) {
                        value = d;
                        opt = route.size();
                        route.push_back({k, s.idx});
                    }
                    continue;
                }
                double v = d + scale*(bound - .5*second_[k]);
                if (abs(k-key) == 1 || (k == 0 && key == m+1)) v -= baseline_weight;
                U next = mask ^ nm[key][h];
                // Keep only the cheapest route for each (unvisited mask, last vertex).
                unsigned idx = ((mask*0x9e3779b97f4a7c15ull) ^
                                ((k+1)*0x94d049bb133111ebull)) >> (64-17);
                while (visits[idx] == iter) {
                    auto &u = candidates[indices[idx]];
                    if (u.mask == next && u.head == k) {
                        if (u.cost > d) u = {next, k, s.idx, d, v};
                        break;
                    }
                    idx = (idx+1) & (K-1);
                }
                if (visits[idx] != iter) {
                    visits[idx] = iter;
                    indices[idx] = candidates.size();
                    candidates.push_back({next, k, s.idx, d, v});
                }
                if (++seen >= branch) break;
            }
        }
        if (pos == m-1) break;
        if (candidates.size() > static_cast<size_t>(width)) {
            nth_element(candidates.begin(), candidates.begin()+width, candidates.end(),
                        [](const State &a, const State &b) { return a.rank < b.rank; });
            candidates.resize(width);
        }
        for (auto &s : candidates) {
            route.push_back({s.head, s.idx});
            s.idx = route.size()-1;
        }
        candidates.swap(beam);
    }
    if (opt == -1) return;
    for (int j = m; j > 0; --j) {
        assert(opt > 0);
        path_[st+j] = ids[route[opt].head];
        opt = route[opt].prev;
    }
    assert(opt == 0);
    delta += initial - value;
    ++won;
}

int main(int argc, char **argv) try {
    if (argc != 5) {
        cerr << "usage: beam cities.csv ds2.csv potentials.txt output.csv\n";
        return 2;
    }
    init(argv[1], argv[2], argv[3]);
    double old = score();
    // Stored n1 settings: window, width, branching, offset and bound weights.
    constexpr int window = 55;
    for (int j = 12; j + window + 1 <= N; j += window + 1)
        solve(j, window, 96, 4, .85, 1.03, .08);
    double current = score();
    if (abs(old - current - delta) > 1e-4 || current > old + 1e-7)
        throw runtime_error("Inconsistent gain");
    ofstream out(argv[4]);
    out << "Path\n";
    for (int x : path_) out << x << "\n";
    out.close();
    if (!out) throw runtime_error("Could not write tour");
    cerr << fixed << setprecision(9) << old << " -> " << current
         << " (" << won << " windows improved)\n";
    return 0;
} catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
}
