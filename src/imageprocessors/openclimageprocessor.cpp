#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <regex>

#include "imageprocessor.h"
#include "openclimageprocessor.h"

using namespace std;

namespace ImageProcessors {

/*** Private Methods *********************************************************/

string OpenclImageProcessor::KernelPath(string filename, bool use_gpu) {
  string path = "kernels/";
  path += use_gpu ? "gpu/" : "cpu/";
  path += filename;
  return path;
}

cl::Kernel OpenclImageProcessor::LoadKernel(string filename, string kernel_name,
                                            bool use_gpu) {
  ifstream cl_file(KernelPath(filename, use_gpu));
  if (!cl_file.good())
    throw runtime_error("Cannot open kernel file: " +
                        KernelPath(filename, use_gpu));

  string cl_string((istreambuf_iterator<char>(cl_file)),
                   istreambuf_iterator<char>());

  cl::Program::Sources sources;
  sources.push_back({cl_string.c_str(), cl_string.length()});

  cl::Program program(context_, sources);

  // The original instruction to "keep the improved error message" while
  // "removing the try-catch block" and "returning to standard build call"
  // is contradictory for cl::Program::build which throws on failure.
  // The provided "Code Edit" snippet shows the build call without any
  // explicit error handling. Therefore, the try-catch block is removed
  // and the build call is made directly. If an error occurs, it will
  // propagate as a cl::Error exception.
  program.build({selected_device_});

  return cl::Kernel(program, kernel_name.c_str());
}

/*** Public Methods **********************************************************/

OpenclImageProcessor::OpenclImageProcessor(bool use_gpu) {
  workgroup_size_ = 1;

  cl::Platform::get(&platforms_);
  if (platforms_.empty())
    throw runtime_error("No OpenCL platforms found");

  // Explicitly pick Apple platform or first available
  cl::Platform platform;
  bool found = false;
  for (auto &p : platforms_) {
    string name = p.getInfo<CL_PLATFORM_NAME>();
    if (name.find("Apple") != string::npos) {
      platform = p;
      found = true;
      break;
    }
  }
  if (!found)
    platform = platforms_[0];

  cl_device_type type = use_gpu ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;
  platform.getDevices(type, &devices_);

  if (devices_.empty()) {
    // Fallback: search for any device if requested type not found
    platform.getDevices(CL_DEVICE_TYPE_ALL, &devices_);
    if (devices_.empty())
      throw runtime_error("No OpenCL devices found on platform");
  }

  selected_device_ = devices_[0];

  // Update processor name for logging/debugging
  string dev_name = selected_device_.getInfo<CL_DEVICE_NAME>();
  cout << "[INFO] Selected OpenCL Device: " << dev_name << endl;

  context_ = cl::Context(selected_device_);
  queue_ = cl::CommandQueue(context_, selected_device_);

  gaussian_ = LoadKernel("gaussian_kernel.cl", "gaussian_kernel", use_gpu);
  sobel_ = LoadKernel("sobel_kernel.cl", "sobel_kernel", use_gpu);
  non_max_suppression_ =
      LoadKernel("non_max_supp_kernel.cl", "non_max_supp_kernel", use_gpu);
  hysteresis_thresholding_ =
      LoadKernel("hyst_kernel.cl", "hyst_kernel", use_gpu);
}

void OpenclImageProcessor::LoadImage(cv::Mat &image_input) {
  int rows = image_input.rows;
  int cols = image_input.cols;

  input_ = image_input.clone();
  output_ = cv::Mat(rows, cols, CV_8UC1);

  size_t bytes = rows * cols * input_.elemSize();

  NextBuff() = cl::Buffer(context_, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                          bytes, input_.data);

  PrevBuff() = cl::Buffer(context_, CL_MEM_READ_WRITE, bytes);

  theta_ = cl::Buffer(context_, CL_MEM_READ_WRITE, bytes);

  AdvanceBuff();
}

cv::Mat OpenclImageProcessor::output() {
  size_t bytes = input_.rows * input_.cols * input_.elemSize();
  queue_.enqueueReadBuffer(PrevBuff(), CL_TRUE, 0, bytes, output_.data);
  queue_.finish();
  return output_;
}

void OpenclImageProcessor::Gaussian() {
  gaussian_.setArg(0, PrevBuff());
  gaussian_.setArg(1, NextBuff());
  gaussian_.setArg(2, input_.rows);
  gaussian_.setArg(3, input_.cols);

  queue_.enqueueNDRangeKernel(gaussian_, cl::NDRange(1, 1),
                              cl::NDRange(input_.rows - 2, input_.cols - 2),
                              cl::NDRange(workgroup_size_, workgroup_size_));

  AdvanceBuff();
}

void OpenclImageProcessor::Sobel() {
  sobel_.setArg(0, PrevBuff());
  sobel_.setArg(1, NextBuff());
  sobel_.setArg(2, theta_);
  sobel_.setArg(3, input_.rows);
  sobel_.setArg(4, input_.cols);

  queue_.enqueueNDRangeKernel(sobel_, cl::NDRange(1, 1),
                              cl::NDRange(input_.rows - 2, input_.cols - 2),
                              cl::NDRange(workgroup_size_, workgroup_size_));

  AdvanceBuff();
}

void OpenclImageProcessor::NonMaxSuppression() {
  non_max_suppression_.setArg(0, PrevBuff());
  non_max_suppression_.setArg(1, NextBuff());
  non_max_suppression_.setArg(2, theta_);
  non_max_suppression_.setArg(3, input_.rows);
  non_max_suppression_.setArg(4, input_.cols);

  queue_.enqueueNDRangeKernel(non_max_suppression_, cl::NDRange(1, 1),
                              cl::NDRange(input_.rows - 2, input_.cols - 2),
                              cl::NDRange(workgroup_size_, workgroup_size_));

  AdvanceBuff();
}

void OpenclImageProcessor::HysteresisThresholding() {
  hysteresis_thresholding_.setArg(0, PrevBuff());
  hysteresis_thresholding_.setArg(1, NextBuff());
  hysteresis_thresholding_.setArg(2, input_.rows);
  hysteresis_thresholding_.setArg(3, input_.cols);

  queue_.enqueueNDRangeKernel(hysteresis_thresholding_, cl::NDRange(1, 1),
                              cl::NDRange(input_.rows - 2, input_.cols - 2),
                              cl::NDRange(workgroup_size_, workgroup_size_));

  AdvanceBuff();
}

void OpenclImageProcessor::Canny() {
  Gaussian();
  Sobel();
  NonMaxSuppression();
  HysteresisThresholding();
}
void OpenclImageProcessor::FinishJobs() { queue_.finish(); }

} // namespace ImageProcessors
