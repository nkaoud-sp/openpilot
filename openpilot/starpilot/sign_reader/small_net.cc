// Runs the speed sign networks (network.py) on one processor core: 3x3 and 1x1 convolutions with ReLU, and a final
// fully connected layer. No other library, and nothing on the DSP or GPU. Images are rows x columns x channels.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
enum Kind : int32_t { CONV = 0, DEPTHWISE = 1, DENSE = 2 };

// Four floats at a time, on any processor: compilers turn these into NEON or SSE.
typedef float f4 __attribute__((vector_size(16)));
inline f4 load(const float *p) { f4 v; std::memcpy(&v, p, sizeof(v)); return v; }
inline void store(float *p, f4 v) { std::memcpy(p, &v, sizeof(v)); }

// Adds inputs x weights to `cells` (1 to 4) places of a layer at once, for 4 x BLOCKS of its outputs. The sums stay in registers
// and each weight is loaded once for all the places: the little cores spend more time on loading than on multiplying.
template <int CELLS, int BLOCKS>
inline void multiply_block(const float *__restrict from, int in, const float *__restrict weights, int n, float *__restrict out) {
  f4 sum[CELLS][BLOCKS];
  for (int c = 0; c < CELLS; c++) for (int b = 0; b < BLOCKS; b++) sum[c][b] = load(out + c * n + b * 4);
  int i = 0;
  for (; i + 4 <= in; i += 4) {
    f4 x[CELLS];
    for (int c = 0; c < CELLS; c++) x[c] = load(from + static_cast<size_t>(c) * in + i);
#define INPUT(L) { \
      const float *w = weights + static_cast<size_t>(i + L) * n; \
      f4 v[BLOCKS]; \
      for (int b = 0; b < BLOCKS; b++) v[b] = load(w + b * 4); \
      for (int c = 0; c < CELLS; c++) for (int b = 0; b < BLOCKS; b++) sum[c][b] += v[b] * x[c][L]; }
    INPUT(0) INPUT(1) INPUT(2) INPUT(3)
#undef INPUT
  }
  for (; i < in; i++) {
    const float *w = weights + static_cast<size_t>(i) * n;
    for (int c = 0; c < CELLS; c++) for (int b = 0; b < BLOCKS; b++) sum[c][b] += load(w + b * 4) * from[static_cast<size_t>(c) * in + i];
  }
  for (int c = 0; c < CELLS; c++) for (int b = 0; b < BLOCKS; b++) store(out + c * n + b * 4, sum[c][b]);
}

template <int CELLS>
void multiply_cells(const float *from, int in, const float *weights, int n, float *out) {
  int o = 0;
  for (; o + 8 <= n; o += 8) multiply_block<CELLS, 2>(from, in, weights + o, n, out + o);
  for (; o + 4 <= n; o += 4) multiply_block<CELLS, 1>(from, in, weights + o, n, out + o);
  for (; o < n; o++) {
    for (int c = 0; c < CELLS; c++) {
      float sum = out[c * n + o];
      for (int i = 0; i < in; i++) sum += from[static_cast<size_t>(c) * in + i] * weights[static_cast<size_t>(i) * n + o];
      out[c * n + o] = sum;
    }
  }
}

// out[c][o] += from[c][i] * weights[i][o]
void multiply(const float *from, int cells, int in, const float *weights, int n, float *out) {
  int c = 0;
  for (; c + 4 <= cells; c += 4) multiply_cells<4>(from + static_cast<size_t>(c) * in, in, weights, n, out + static_cast<size_t>(c) * n);
  for (; c < cells; c++) multiply_cells<1>(from + static_cast<size_t>(c) * in, in, weights, n, out + static_cast<size_t>(c) * n);
}

// One row of a 3x3 convolution within each channel. `rows` are the three input rows with a column of zeros on either side.
void depthwise_row(const float *const rows[3], int columns, int stride, const float *__restrict taps, int n, float *__restrict out) {
  int o = 0;
  for (; o + 4 <= n; o += 4) {
    f4 t[9];
    for (int k = 0; k < 9; k++) t[k] = load(taps + static_cast<size_t>(k) * n + o);
    int x = 0;
    for (; x + 4 <= columns; x += 4) {
      f4 sum[4];
      for (int c = 0; c < 4; c++) sum[c] = load(out + static_cast<size_t>(x + c) * n + o);
      for (int k = 0; k < 9; k++) {
        const float *from = rows[k / 3] + static_cast<size_t>(x * stride + k % 3) * n + o;
        for (int c = 0; c < 4; c++) sum[c] += t[k] * load(from + static_cast<size_t>(c * stride) * n);
      }
      for (int c = 0; c < 4; c++) store(out + static_cast<size_t>(x + c) * n + o, sum[c]);
    }
    for (; x < columns; x++) {
      f4 sum = load(out + static_cast<size_t>(x) * n + o);
      for (int k = 0; k < 9; k++) sum += t[k] * load(rows[k / 3] + static_cast<size_t>(x * stride + k % 3) * n + o);
      store(out + static_cast<size_t>(x) * n + o, sum);
    }
  }
  for (; o < n; o++) {
    for (int x = 0; x < columns; x++) {
      float sum = out[static_cast<size_t>(x) * n + o];
      for (int k = 0; k < 9; k++) sum += taps[static_cast<size_t>(k) * n + o] * rows[k / 3][static_cast<size_t>(x * stride + k % 3) * n + o];
      out[static_cast<size_t>(x) * n + o] = sum;
    }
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
  std::vector<float> now(static_cast<size_t>(rows) * columns * channels), next, padded, patches;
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
      multiply(now.data(), 1, in, taps, n, next.data());
      rows = columns = 1;
    } else {
      if ((kind != CONV && kind != DEPTHWISE) || in != channels || (k != 1 && k != 3) || (stride != 1 && stride != 2) ||
          (kind == DEPTHWISE && k != 3)) return -5;
      const int new_rows = (rows + stride - 1) / stride, new_columns = (columns + stride - 1) / stride;
      const size_t row_size = static_cast<size_t>(columns) * in;
      next.resize(static_cast<size_t>(new_rows) * new_columns * n);
      for (size_t cell = 0; cell < next.size(); cell += n) std::memcpy(&next[cell], bias, n * sizeof(float));
      if (k == 3) {  // The three rows around, each with zeros on either side, and zeros above and below the picture.
        padded.assign(3 * (row_size + 2 * in), 0.f);
        patches.resize(static_cast<size_t>(new_columns) * 9 * in);
      }
      for (int y = 0; y < new_rows; y++) {
        float *out_row = &next[static_cast<size_t>(y) * new_columns * n];
        if (k == 1 && stride == 1) {
          multiply(&now[y * row_size], columns, in, taps, n, out_row);
          continue;
        }
        if (k == 1) {
          for (int x = 0; x < new_columns; x++) multiply(&now[y * stride * row_size + static_cast<size_t>(x) * stride * in], 1, in, taps, n, out_row + static_cast<size_t>(x) * n);
          continue;
        }
        const float *around[3];
        for (int r = 0; r < 3; r++) {
          float *row = &padded[r * (row_size + 2 * in)];
          const int sy = y * stride + r - 1;
          if (sy >= 0 && sy < rows) std::memcpy(row + in, &now[sy * row_size], row_size * sizeof(float));
          else std::fill(row, row + row_size + 2 * in, 0.f);
          around[r] = row;
        }
        if (kind == DEPTHWISE) {
          depthwise_row(around, new_columns, stride, taps, n, out_row);
        } else {
          for (int x = 0; x < new_columns; x++)
            for (int r = 0; r < 3; r++)
              std::memcpy(&patches[(static_cast<size_t>(x) * 3 + r) * 3 * in], around[r] + static_cast<size_t>(x) * stride * in, 3 * in * sizeof(float));
          multiply(patches.data(), new_columns, 9 * in, taps, n, out_row);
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
