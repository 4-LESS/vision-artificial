cmake_minimum_required(VERSION 3.18)
project(robot_vision_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_library(robot_vision_core STATIC
    src/config_loader.cpp
    src/yolo_onnx_detector.cpp
    src/depth_anything_onnx.cpp
    src/aruco_calibrator.cpp
    src/async_depth_worker.cpp
    src/remote_depth_estimator.cpp
    src/vision_pipeline.cpp
)

target_include_directories(robot_vision_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

if(DEFINED ONNXRUNTIME_INCLUDE_DIR)
    target_include_directories(robot_vision_core PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
endif()

target_link_libraries(robot_vision_core PUBLIC ${OpenCV_LIBS})

if(DEFINED ONNXRUNTIME_LIB)
    target_link_libraries(robot_vision_core PUBLIC ${ONNXRUNTIME_LIB})
endif()
