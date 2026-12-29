// Runs the speed sign networks (network.py) on one processor core: 3x3 and 1x1 convolutions with ReLU, and a final
// fully connected layer. No other library, and nothing on the DSP or GPU. Images are rows x columns x channels.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
enum Kind : int32_t { CONV = 0, DEPTHWISE = 1, DENSE = 2 };

// out[o] += from[i] * weights[i * n + o], over all inputs i and outputs o. Four inputs at a time, so that `out` is loaded and
// stored less often; the compiler turns the inner loops into vector instructions. Inputs are often 0 after a ReLU.
inline void add_all(float *__restrict out, const float *__restrict weights, const float *__restrict from, int in, int n) {
  int i = 0;
  for (; i + 4 <= in; i += 4) {
    const float a = from[i], b = from[i + 1], c = from[i + 2], d = from[i + 3];
    if (a == 0.f && b == 0.f && c == 0.f && d == 0.f) continue;
    const float *__restrict w = weights + static_cast<size_t>(i) * n;
    for (int o = 0; o < n; o++) out[o] += w[o] * a + w[n + o] * b + w[2 * n + o] * c + w[3 * n + o] * d;
  }
  for (; i < in; i++) {
    const float *__restrict w = weights + static_cast<size_t>(i) * n;
    for (int o = 0; o < n; o++) out[o] += w[o] * from[i];
  }
}
}  // namespace

extern "C" {

int small_net_abi() { return 1; }

// layers: count x (kind, inputs, outputs, kernel, stride, relu). weights, layer after layer: outputs biases, then
// kernel x kernel x inputs x outputs (CONV), kernel x kernel x channels (DEPTHWISE) or inputs x outputs (DENSE).
// Padding keeps the size, or halves it rounding up at stride 2. Returns the number of values written, negative when refused.
int small_net_run(const int32_t *layers, int count, const float *weights, int64_t weight_count, const uint8_t *image,
                  int rows, int columns, float *out, int out_size) {
  if (!layers || !weights || !image || !out || count <= 0 || rows <= 0 || columns <= 0) return -1;
  int channels = 3;
  std::vector<float> now(static_cast<size_t>(rows) * columns * channels), next;
  for (size_t i = 0; i < now.size(); i++) now[i] = image[i] * (1.f / 255.f);
  const float *w = weights, *const end = weights + weight_count;
  for (int l = 0; l < count; l++) {
    const int32_t *q = layers + l * 6;
    const int kind = q[0], in = q[1], n = q[2], k = q[3], stride = q[4];
    if (in <= 0 || n <= 0 || n > 4096 || (kind == DEPTHWISE && in != n)) return -2;
    const int64_t needed = n + (kind == CONV ? int64_t(k) * k * in * n : kind == DEPTHWISE ? int64_t(k) * k * n : int64_t(in) * n);
    if (end - w < needed) return -3;
    const float *bias = w, *taps = w + n;
    w += needed;
    if (kind == DENSE) {
      if (static_cast<size_t>(in) != now.size()) return -4;
      next.assign(bias, bias + n);
      add_all(next.data(), taps, now.data(), in, n);
      rows = columns = 1;
    } else {
      if ((kind != CONV && kind != DEPTHWISE) || in != channels || (k != 1 && k != 3) || (stride != 1 && stride != 2)) return -5;
      const int half = k / 2, new_rows = (rows + stride - 1) / stride, new_columns = (columns + stride - 1) / stride;
      next.resize(static_cast<size_t>(new_rows) * new_columns * n);
      for (int y = 0; y < new_rows; y++) {
        for (int x = 0; x < new_columns; x++) {
          float *cell = &next[(static_cast<size_t>(y) * new_columns + x) * n];
          std::memcpy(cell, bias, n * sizeof(float));
          for (int ky = 0; ky < k; ky++) {
            const int sy = y * stride + ky - half;
            if (sy < 0 || sy >= rows) continue;
            for (int kx = 0; kx < k; kx++) {
              const int sx = x * stride + kx - half;
              if (sx < 0 || sx >= columns) continue;
              const float *from = &now[(static_cast<size_t>(sy) * columns + sx) * in];
              if (kind == DEPTHWISE) {
                const float *__restrict tap = taps + (ky * k + kx) * static_cast<size_t>(n);
                for (int i = 0; i < n; i++) cell[i] += from[i] * tap[i];
              } else {
                add_all(cell, taps + (ky * k + kx) * static_cast<size_t>(in) * n, from, in, n);
              }
            }
          }
        }
      }
      rows = new_rows;
      columns = new_columns;
    }
    if (q[5]) for (float &v : next) v = std::max(v, 0.f);
    channels = n;
    now.swap(next);
  }
  if (w != end || now.size() > static_cast<size_t>(out_size)) return -6;
  std::copy(now.begin(), now.end(), out);
  return static_cast<int>(now.size());
}

}  // extern "C"
