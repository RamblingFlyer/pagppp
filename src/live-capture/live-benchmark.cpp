#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "autotimer.h"
#include "cvimageprocessor.h"
#include "imageprocessor.h"
#include "openclimageprocessor.h"
#include "serialimageprocessor.h"

using namespace std;
using namespace ImageProcessors;
using Benchmarking::AutoTimer;

struct LiveResults {
  double average;
  double standard_deviation;
  vector<double> stage_times;
  int width;
  int height;
};

void outputResults(string title, LiveResults &results) {
  auto outputDouble = [](string heading, double value) {
    cout << left << setw(15) << heading << value << endl;
  };

  auto outputString = [](string heading, string value) {
    cout << left << setw(15) << heading << value << endl;
  };

  double megapixels = (results.width * results.height) / 1000000.0;

  cout << endl;
  outputString("Title:", title);
  outputString("Source:", "Live Webcam");
  outputString("Resolution:",
               to_string(results.width) + "x" + to_string(results.height));
  outputDouble("Megapixels:", megapixels);
  outputDouble("Average:", results.average);
  outputDouble("StDev:", results.standard_deviation);
  outputDouble("Kpx/ms:",
               (results.width * results.height) / (1000 * results.average));

  vector<string> stage_names = {"Gaussian", "Sobel", "NonMax", "Hysteresis"};

  for (int i = 0; i < results.stage_times.size(); i++) {
    string label =
        (i < stage_names.size()) ? stage_names[i] : "Stage " + to_string(i);
    outputDouble(label + ":", results.stage_times[i]);
  }
  cout << endl;
}

int main(int argc, char *argv[]) {
  cv::VideoCapture webcam(0);
  if (!webcam.isOpened()) {
    cerr << "Error: Could not open webcam." << endl;
    return -1;
  }

  cv::Mat in_frame, gray_frame;
  bool use_gpu = true;
  bool use_parallel = true;
  string processor_name = "OpenCL (GPU)";

  // Parse command-line arguments
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "cpu") == 0) {
      use_gpu = false;
      use_parallel = false;
      processor_name = "Serial CPU";
    } else if (strcmp(argv[i], "serial") == 0) {
      use_parallel = false;
      processor_name = "Serial CPU";
    } else if (strcmp(argv[i], "cv") == 0) {
      processor_name = "OpenCV";
    }
  }

  unique_ptr<ImageProcessor> processor(nullptr);
  if (processor_name == "OpenCV") {
    processor.reset(new CvImageProcessor());
  } else if (!use_parallel) {
    processor.reset(new SerialImageProcessor());
  } else {
    processor.reset(new OpenclImageProcessor(use_gpu));
  }

  cout << "[INFO] Benchmarking Live Video using " << processor_name
       << " processor..." << endl;
  cout << "[INFO] Please wait for 100 frames to be processed." << endl;

  int num_frames = 100;
  vector<double> total_durations;
  vector<double> stage_durations(4, 0.0);

  int frame_count = 0;
  while (frame_count < num_frames) {
    if (!webcam.read(in_frame) || in_frame.empty())
      continue;

    cv::cvtColor(in_frame, gray_frame, cv::COLOR_BGR2GRAY);
    processor->LoadImage(gray_frame);
    processor->FinishJobs();

    // Measure individual stages
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, total = 0;

    {
      AutoTimer timer;
      processor->Gaussian();
      processor->FinishJobs();
      s0 = timer.Duration();
    }
    {
      AutoTimer timer;
      processor->Sobel();
      processor->FinishJobs();
      s1 = timer.Duration();
    }
    {
      AutoTimer timer;
      processor->NonMaxSuppression();
      processor->FinishJobs();
      s2 = timer.Duration();
    }
    {
      AutoTimer timer;
      processor->HysteresisThresholding();
      processor->FinishJobs();
      s3 = timer.Duration();
    }

    total = s0 + s1 + s2 + s3;

    // If stages aren't supported (total is near zero), measure the whole Canny
    // call
    if (total < 0.001) {
      processor->LoadImage(gray_frame); // Reload to be safe
      processor->FinishJobs();
      AutoTimer timer;
      processor->Canny();
      processor->FinishJobs();
      total = timer.Duration();
    }

    stage_durations[0] += s0;
    stage_durations[1] += s1;
    stage_durations[2] += s2;
    stage_durations[3] += s3;

    total_durations.push_back(total);

    frame_count++;
    if (frame_count % 10 == 0) {
      cout << "Processed " << frame_count << "/" << num_frames << " frames..."
           << endl;
    }

    // Show live preview (optional, but requested by implication of
    // "live-capture") We use the last processed frame for output
    cv::imshow("Live Benchmark (Preview)", processor->output());
    if (cv::waitKey(1) >= 0)
      break;
  }

  if (frame_count > 0) {
    LiveResults results;
    results.width = gray_frame.cols;
    results.height = gray_frame.rows;

    double sum = 0;
    for (double d : total_durations)
      sum += d;
    results.average = sum / frame_count;

    double sq_sum = 0;
    for (double d : total_durations)
      sq_sum += d * d;
    results.standard_deviation =
        sqrt(sq_sum / frame_count - results.average * results.average);

    for (double d : stage_durations) {
      results.stage_times.push_back(d / frame_count);
    }

    outputResults(processor_name, results);
  }

  return 0;
}
