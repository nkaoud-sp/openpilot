// Persistent, DSP-only runner for the car tracker's detector. Like dsp_runner.cc, but the model may have any size and
// several outputs, named on the command line: tracker_runner MODEL OUTPUT...
// stdin starts with the 256 x 3 float32 normalization table (uint8 value, then channel), then holds consecutive NHWC
// uint8 inputs. stdout starts with one line of element counts (input, then outputs in argument order) and "u8",
// followed by float32 output frames.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/prctl.h>
#include <unistd.h>
#include <vector>

#include "DlContainer/IDlContainer.hpp"
#include "DlSystem/DlError.hpp"
#include "DlSystem/IUserBufferFactory.hpp"
#include "SNPE/SNPE.hpp"
#include "SNPE/SNPEBuilder.hpp"
#include "SNPE/SNPEFactory.hpp"

namespace ds = zdl::DlSystem;

#ifdef TEST_ON_CPU  // Never defined for the shipped binary: lets the same program be checked without a DSP.
constexpr auto RUNTIME = ds::Runtime_t::CPU;
#else
constexpr auto RUNTIME = ds::Runtime_t::DSP;
#endif

struct Buffer {
  std::vector<float> data;
  std::unique_ptr<ds::IUserBuffer> handle;

  Buffer(zdl::SNPE::SNPE &net, const char *name, ds::UserBufferMap &map) {
    const auto attributes = net.getInputOutputBufferAttributes(name);
    if (!attributes) throw std::runtime_error(name);
    const auto dims = (*attributes)->getDims();
    std::vector<size_t> strides(dims.rank());
    size_t elements = 1;
    for (size_t i = dims.rank(); i > 0; --i) {
      if (!dims[i - 1] || elements > (8U << 20) / dims[i - 1]) throw std::runtime_error("invalid tensor dimensions");
      strides[i - 1] = elements * sizeof(float);
      elements *= dims[i - 1];
    }
    data.resize(elements);
    ds::UserBufferEncodingFloat encoding;
    handle = zdl::SNPE::SNPEFactory::getUserBufferFactory().createUserBuffer(data.data(), elements * sizeof(float), strides, &encoding);
    if (!handle) throw std::runtime_error(name);
    map.add(name, handle.get());
  }
};

int main(int argc, char **argv) try {
  const auto parent = getppid();
  if (prctl(PR_SET_PDEATHSIG, SIGTERM) || parent == 1 || getppid() != parent) return 1;
  if (argc < 3) throw std::runtime_error("usage: tracker_runner model.dlc output...");
  std::ios::sync_with_stdio(false);
  std::vector<float> table(256 * 3);
  if (!std::cin.read(reinterpret_cast<char *>(table.data()), table.size() * sizeof(float)) ||
      !std::all_of(table.begin(), table.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("invalid normalization table");
  auto runtime = RUNTIME;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!zdl::SNPE::SNPEFactory::isRuntimeAvailable(runtime)) {
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("DSP unavailable");
    usleep(50000);
  }
  std::ifstream source(argv[1], std::ios::binary);
  const std::vector<uint8_t> model_bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
  auto model = zdl::DlContainer::IDlContainer::open(model_bytes);
  if (!model) throw std::runtime_error("could not open DLC");
  ds::StringList requested;
  for (int i = 2; i < argc; ++i) requested.append(argv[i]);
  auto net = zdl::SNPE::SNPEBuilder(model.get()).setRuntimeProcessor(runtime).setCPUFallbackMode(false)
    .setPerformanceProfile(ds::PerformanceProfile_t::SUSTAINED_HIGH_PERFORMANCE)
    .setUseUserSuppliedBuffers(true).setOutputTensors(requested).build();
  if (!net) throw std::runtime_error(ds::getLastErrorString());
  auto names = net->getInputTensorNames();
  if (!names || (*names).size() != 1) throw std::runtime_error("expected one image input");
  ds::UserBufferMap inputs, outputs;
  Buffer input(*net, (*names).at(0), inputs);
  std::vector<std::unique_ptr<Buffer>> result;
  for (int i = 2; i < argc; ++i) result.push_back(std::make_unique<Buffer>(*net, argv[i], outputs));
  std::cout << input.data.size();
  for (const auto &r : result) std::cout << ' ' << r->data.size();
  std::cout << " u8" << std::endl;
  std::vector<uint8_t> pixels(input.data.size());
  while (std::cin.read(reinterpret_cast<char *>(pixels.data()), pixels.size())) {
    float *data = input.data.data();
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
      data[i] = table[pixels[i] * 3];
      data[i + 1] = table[pixels[i + 1] * 3 + 1];
      data[i + 2] = table[pixels[i + 2] * 3 + 2];
    }
    if (!net->execute(inputs, outputs)) throw std::runtime_error(ds::getLastErrorString());
    for (const auto &r : result) {
      if (r->handle->getOutputSize() != r->data.size() * sizeof(float) ||
          !std::all_of(r->data.begin(), r->data.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid DSP output");
      std::cout.write(reinterpret_cast<const char *>(r->data.data()), r->data.size() * sizeof(float));
    }
    std::cout.flush();
    if (!std::cout) return 1;
  }
  return std::cin.eof() && std::cin.gcount() == 0 ? 0 : 1;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
