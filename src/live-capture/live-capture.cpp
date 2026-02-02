// This application runs the desired canny algorithm on webcam data,
// displaying it back to the user in near real time.
#include <cstring>
#include <iostream>
#include <opencv2/highgui.hpp>

#include "autotimer.h"
#include "imageprocessor.h"
#include "openclimageprocessor.h"
#include "serialimageprocessor.h"

using namespace std;
using namespace ImageProcessors;
using Benchmarking::AutoTimer;

// Called when timer finishes, output the amount of time it took.
void onTimerFinish(double time) {
  cout << "Took " << time << " milliseconds.\n";
}

int main(int argc, char *argv[]) {
  cv::VideoCapture webcam(0);
  cv::Mat in_frame, gray_frame;

  bool use_gpu = true;
  bool use_parallel = true;

  unique_ptr<ImageProcessor> processor(nullptr);

  // Parse command-line arguments
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "cpu") == 0) {
      use_gpu = false;
      use_parallel = false; // IMPORTANT: disable OpenCL entirely
    } else if (strcmp(argv[i], "serial") == 0) {
      use_parallel = false;
    }
  }

  // Select processor
  if (!use_parallel) {
    processor.reset(new SerialImageProcessor());
    cout << "[INFO] Using SERIAL CPU processor\n";
  } else {
    processor.reset(new OpenclImageProcessor(use_gpu));
    cout << "[INFO] Using OPENCL processor (GPU)\n";
  }

  // Main loop
  while (true) {
    if (!webcam.read(in_frame) || in_frame.empty())
      continue;

    cv::cvtColor(in_frame, gray_frame, cv::COLOR_BGR2GRAY);

    processor->LoadImage(gray_frame);

    processor->FinishJobs();
    {
      AutoTimer timer(onTimerFinish);
      processor->Canny();
      processor->FinishJobs();
    }

    cv::imshow("canny", processor->output());
    if (cv::waitKey(30) >= 0)
      break;
  }

  return 0;
}
