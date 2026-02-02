SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11") 

# Live capture
add_executable (live-capture live-capture.cpp)
target_link_libraries (live-capture imageprocessors autotimer ${OpenCV_LIBS})

# Live benchmark
add_executable (live-benchmark live-benchmark.cpp)
target_link_libraries (live-benchmark imageprocessors autotimer ${OpenCV_LIBS})
