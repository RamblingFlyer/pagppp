cmake_minimum_required(VERSION 3.5)

project(canny-opencl)

find_package(OpenCV REQUIRED)

if (APPLE)
    find_library(OPENCL_LIBRARIES OpenCL)
endif()

subdirs(src/imageprocessors)
subdirs(src/live-capture)
subdirs(src/benchmarking)

# copy the kernels and images to the binary directory
file(COPY "${PROJECT_SOURCE_DIR}/src/kernels" DESTINATION "${PROJECT_SOURCE_DIR}/bin")
file(COPY "${PROJECT_SOURCE_DIR}/src/kernels" DESTINATION "${PROJECT_SOURCE_DIR}")
file(COPY "${PROJECT_SOURCE_DIR}/images" DESTINATION "${PROJECT_SOURCE_DIR}/bin")

# executables should go in /bin
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
include_directories ("${PROJECT_SOURCE_DIR}/src/include/")
include_directories (${OpenCV_INCLUDE_DIRS})
