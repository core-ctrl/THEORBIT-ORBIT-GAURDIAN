// ORBITS-B1-02: Persistent Segment Tree with Fractional Cascading (C++20)
// Solves 2D Orthogonal Range Reporting: given N points, report all points in [x1, x2] x [y1, y2]
// Query Time: O(log N + K), where K is output size. Space: O(N log N).

#include <iostream>
#include <vector>
#include <algorithm>
#include <memory>
#include <cassert>

struct Point {
    int x, y, id;
    bool operator<(const Point& o) const {
        return x < o.x;
    }
};

struct Node {
    std::vector<int> y_vals;
    std::vector<int> point_ids;
    // Fractional cascading bridge pointers
    std::vector<int> to_left;
    std::vector<int> to_right;
    int left_child = -1;
    int right_child = -1;
};

class RangeTree2D {
    int n;
    std::vector<Point> pts;
    std::vector<Node> tree;
    int root = -1;

    int build(int l, int r) {
        int node_idx = tree.size();
        tree.emplace_back();

        if (l == r) {
            tree[node_idx].y_vals = {pts[l].y};
            tree[node_idx].point_ids = {pts[l].id};
            return node_idx;
        }

        int mid = l + (r - l) / 2;
        int lc = build(l, mid);
        int rc = build(mid + 1, r);

        tree[node_idx].left_child = lc;
        tree[node_idx].right_child = rc;

        // Merge y_vals from left and right children
        const auto& L = tree[lc].y_vals;
        const auto& R = tree[rc].y_vals;
        auto& Y = tree[node_idx].y_vals;
        auto& IDs = tree[node_idx].point_ids;

        size_t i = 0, j = 0;
        while (i < L.size() && j < R.size()) {
            if (L[i] <= R[j]) {
                Y.push_back(L[i]);
                IDs.push_back(tree[lc].point_ids[i]);
                i++;
            } else {
                Y.push_back(R[j]);
                IDs.push_back(tree[rc].point_ids[j]);
                j++;
            }
        }
        while (i < L.size()) {
            Y.push_back(L[i]);
            IDs.push_back(tree[lc].point_ids[i]);
            i++;
        }
        while (j < R.size()) {
            Y.push_back(R[j]);
            IDs.push_back(tree[rc].point_ids[j]);
            j++;
        }

        // Fractional cascading pointers to children:
        // to_left[k] = smallest index in L such that L[to_left[k]] >= Y[k]
        tree[node_idx].to_left.resize(Y.size() + 1);
        tree[node_idx].to_right.resize(Y.size() + 1);

        size_t pL = 0, pR = 0;
        for (size_t k = 0; k < Y.size(); ++k) {
            while (pL < L.size() && L[pL] < Y[k]) pL++;
            tree[node_idx].to_left[k] = pL;

            while (pR < R.size() && R[pR] < Y[k]) pR++;
            tree[node_idx].to_right[k] = pR;
        }
        tree[node_idx].to_left[Y.size()] = L.size();
        tree[node_idx].to_right[Y.size()] = R.size();

        return node_idx;
    }

    void query_range(int u, int l, int r, int qx1, int qx2, int qy1, int qy2, int y_start_idx, std::vector<int>& out) {
        if (u == -1 || y_start_idx >= tree[u].y_vals.size()) return;
        if (pts[r].x < qx1 || pts[l].x > qx2) return;

        // Fully contained in X range: scan cascading y values
        if (pts[l].x >= qx1 && pts[r].x <= qx2) {
            for (size_t idx = y_start_idx; idx < tree[u].y_vals.size() && tree[u].y_vals[idx] <= qy2; ++idx) {
                out.push_back(tree[u].point_ids[idx]);
            }
            return;
        }

        int mid = l + (r - l) / 2;
        int next_left_idx = tree[u].to_left[y_start_idx];
        int next_right_idx = tree[u].to_right[y_start_idx];

        query_range(tree[u].left_child, l, mid, qx1, qx2, qy1, qy2, next_left_idx, out);
        query_range(tree[u].right_child, mid + 1, r, qx1, qx2, qy1, qy2, next_right_idx, out);
    }

public:
    explicit RangeTree2D(std::vector<Point> input) : pts(std::move(input)) {
        n = pts.size();
        if (n == 0) return;
        std::sort(pts.begin(), pts.end());
        root = build(0, n - 1);
    }

    std::vector<int> query(int x1, int x2, int y1, int y2) {
        std::vector<int> result;
        if (n == 0 || x1 > x2 || y1 > y2) return result;

        // Binary search once at root in O(log N)
        auto it = std::lower_bound(tree[root].y_vals.begin(), tree[root].y_vals.end(), y1);
        int root_y_idx = std::distance(tree[root].y_vals.begin(), it);

        query_range(root, 0, n - 1, x1, x2, y1, y2, root_y_idx, result);
        return result;
    }
};

int main() {
    std::vector<Point> points = {
        {2, 3, 1}, {5, 4, 2}, {9, 6, 3}, {4, 7, 4}, {8, 1, 5}, {7, 2, 6}
    };

    RangeTree2D rt(points);
    // Query [4, 9] x [2, 6] -> Expected points: id 2(5,4), id 3(9,6), id 6(7,2)
    auto reported = rt.query(4, 9, 2, 6);
    std::sort(reported.begin(), reported.end());

    std::cout << "Reported Points Count: " << reported.size() << "\n";
    for (int id : reported) {
        std::cout << "  Point ID: " << id << "\n";
    }
    assert(reported.size() == 3);
    assert(reported[0] == 2 && reported[1] == 3 && reported[2] == 6);
    std::cout << "All 2D Range Tests Passed (O(log N + K)).\n";
    return 0;
}
